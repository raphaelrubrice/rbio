"""SFT warm-start phase for rbio_dual.

Fine-tunes the model on the Claude teacher traces (generate_sft_traces.py output)
BEFORE GRPO, so it starts already emitting the <think>..</think><answer>..</answer>
format. Completion-only loss (prompt tokens masked) with manual tokenization, so
it does not depend on trl's SFT masking (trl 0.16.1 SFTConfig has neither
completion_only_loss nor assistant_only_loss).

The SFT prompt is rebuilt to byte-match the GRPO prompt (apply_chat_template with
add_generation_prompt=True, enable_thinking=True), so the warm-start targets the
exact distribution GRPO will continue training.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset
from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq


def _balance_by_label(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Upsample the minority `label` class with replacement to match the majority.

    Mirrors the balancing in rbio_dual.create_mlp_labeled_dataset_generator
    (lines 183-199) and generate_sft_traces.prepare_samples, but keyed on the
    kept-trace `label` column. Returns a shuffled, class-balanced frame.
    """
    labels = df["label"].to_numpy()
    yes_idx = np.where(labels == 1)[0]
    no_idx = np.where(labels == 0)[0]
    if len(yes_idx) == 0 or len(no_idx) == 0:
        # Only one class present among kept traces: nothing to balance against.
        print(f"  [sft] WARNING: only one label class present "
              f"(yes={len(yes_idx)}, no={len(no_idx)}); skipping balance.")
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    rng = np.random.RandomState(seed)
    majority = max(len(yes_idx), len(no_idx))
    yes_bal = rng.choice(yes_idx, size=majority, replace=len(yes_idx) < majority)
    no_bal = rng.choice(no_idx, size=majority, replace=len(no_idx) < majority)
    order = np.concatenate([yes_bal, no_bal])
    rng.shuffle(order)
    print(f"  [sft] balanced traces: {len(yes_idx)}->{majority} yes, "
          f"{len(no_idx)}->{majority} no ({len(order)} total)")
    return df.iloc[order].reset_index(drop=True)


def _load_trace_frames(csv_paths):
    frames = [pd.read_csv(p) for p in csv_paths if Path(p).exists()]
    if not frames:
        raise FileNotFoundError(f"No SFT trace CSVs found among: {list(csv_paths)}")
    return frames


def load_sft_pairs(csv_paths) -> set:
    """Return the set of (gene_perturbed, gene_monitored) pairs (uppercased) present
    in the given trace CSVs, the pairs the model is SFT'd on, to exclude from GRPO."""
    pairs = set()
    for df in _load_trace_frames(csv_paths):
        pairs.update(zip(df["gene_perturbed"].str.upper(),
                         df["gene_monitored"].str.upper()))
    return pairs


def build_sft_dataset(tokenizer, csv_paths, max_seq_len: int = 2048,
                      balance: bool = True, seed: int = 42) -> Dataset:
    """Build a completion-only-loss dataset from the teacher trace CSVs.

    Each row's GRPO-identical prompt is rebuilt and only the completion (+ EOS)
    is supervised (prompt tokens masked with -100). When `balance=True` each CSV
    is class-balanced by `label` before use (validity filtering skews the kept
    traces, e.g. the smoke run kept only "yes" primal traces).
    """
    frames = _load_trace_frames(csv_paths)
    if balance:
        frames = [_balance_by_label(f, seed) for f in frames]
    df = pd.concat(frames, ignore_index=True)

    eos_id = tokenizer.eos_token_id
    input_ids_list, labels_list = [], []
    n_dropped = 0
    for _, row in df.iterrows():
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "system", "content": row["system_content"]},
             {"role": "user", "content": row["user_content"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        # Tokenize prompt and completion separately, then concat ids, avoids the
        # boundary re-tokenization drift that "prompt+completion" as one string
        # can introduce, keeping the mask boundary exact.
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        comp_ids = tokenizer(row["completion"], add_special_tokens=False)["input_ids"]
        comp_ids = comp_ids + [eos_id]  # supervise the stop token (<|im_end|>)

        ids = prompt_ids + comp_ids
        if len(ids) > max_seq_len:
            n_dropped += 1
            continue
        labels = [-100] * len(prompt_ids) + comp_ids
        input_ids_list.append(ids)
        labels_list.append(labels)

    print(f"  [sft] dataset: {len(input_ids_list)} examples from {len(df)} traces "
          f"(dropped {n_dropped} over max_seq_len={max_seq_len})")
    if not input_ids_list:
        raise ValueError("SFT dataset is empty after tokenization/length filtering.")
    return Dataset.from_dict({"input_ids": input_ids_list, "labels": labels_list})


def run_sft(model, tokenizer, dataset, output_dir, *, epochs: int = 2,
            lr: float = 1e-5, batch_size: int = 8, seed: int = 42):
    """Fine-tune `model` in place on the trace dataset (completion-only loss).

    Restores tokenizer.padding_side='left' and model.config.use_cache=False on
    exit (both required by the subsequent GRPO / Flash-Attn path). Liger is left
    OFF here on purpose: GRPO patches the model with Liger later and a double
    patch can error; the SFT phase is short and does not need it.
    """
    prev_padding = tokenizer.padding_side
    tokenizer.padding_side = "right"  # right-pad for causal-LM training
    collator = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100)

    targs = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=1,
        learning_rate=lr,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        bf16=True,
        fp16=False,
        use_liger_kernel=False,
        logging_steps=10,
        save_strategy="no",
        report_to=[],
        seed=seed,
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
    )

    model.config.use_cache = False
    trainer = Trainer(model=model, args=targs, train_dataset=dataset,
                      data_collator=collator)
    print(f"  [sft] training {epochs} epoch(s), lr={lr}, bs={batch_size} "
          f"on {len(dataset)} examples...")
    trainer.train()

    tokenizer.padding_side = prev_padding  # GRPO generates with left padding
    model.config.use_cache = False
    del trainer
    return model
