#!/usr/bin/env python

if __name__ == "__main__":
    import argparse
    import os
    import gc
    from pathlib import Path
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["DISABLE_MLFLOW_INTEGRATION"] = "true"
    os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
    os.environ["TRANSFORMERS_IMAGE_TRANSFORMS"] = "0"

    import json

    FILE_DIR = Path(__file__).resolve().parent

    # -----------------------------------------------------------------------
    # Run configuration: single source of truth.
    #
    # Every run-config value lives in DEFAULTS (built-in default) and PARAM_SPECS
    # (argparse metadata). A value can be set three ways, in increasing priority:
    #   built-in default  <  --config JSON file  <  explicit CLI flag.
    # `save_every` and `dual_warmup_steps` default to None as a sentinel meaning
    # "derive from n_steps"; that derivation happens after resolution.
    # -----------------------------------------------------------------------
    DEFAULTS = {
        # logging / paths
        "log":                        __file__,
        "mlp_model_path":             str(FILE_DIR / "data" / "mlp_model.pt"),
        "embedding_file":             str(FILE_DIR / "data" / "esm_embedding_dictionary_filled.pkl"),
        "dataset_paths":              [str(FILE_DIR / "data" / "k562-train-v0.3.0.csv")],
        # model / training
        "model_name":                 "Qwen/Qwen3-0.6B",
        "n_steps":                    200,
        "batch_size":                 8,
        "num_generations":            8,
        "save_every":                 None,    # derive -> n_steps
        "save_ckpt":                  False,   # save GRPO checkpoint-N dirs (off by default)
        "eval_samples":               500,
        "seeds":                      [62],
        "full_fine_tuning":           True,
        "infer_batch_size":           32,
        # generation budgets / sampling
        "max_new_tokens_primal":      384,
        "max_new_tokens_dual":        416,
        "temperature":                0.6,
        "top_p":                      0.95,
        "top_k":                      20,
        # reward shaping
        "think_target_tokens_primal": 90,
        "think_target_tokens_dual":   150,
        "length_w":                   1.0,
        "length_m":                   "decoupled",
        "class_weight_yes":           3.0,
        "dual_warmup_steps":          None,    # derive -> n_steps // 10
        # train/test split
        "test_size":                  0.2,
        "split_seed":                 42,
        # SFT warm-start
        "use_sft":                    False,
        "sft_traces_dir":             str(FILE_DIR / "sft_traces"),
        "sft_epochs":                 5,
        "sft_lr":                     1e-5,
        "sft_batch_size":             8,
        "sft_max_seq_len":            1024,
        # answer parser
        "parser":                     "xfinder",
        "xfinder_model":              "IAAR-Shanghai/xFinder-qwen1505",
        "xfinder_batch_size":         64,
    }

    # argparse metadata per key (type / nargs / choices / help). Defaults come
    # from DEFAULTS, so they are intentionally omitted here.
    PARAM_SPECS = {
        "log":                        dict(type=str, help="Path whose parent/results dir receives all outputs."),
        "mlp_model_path":             dict(type=str, help="Path to the MLP classifier checkpoint (mlp_model.pt)."),
        "embedding_file":             dict(type=str, help="Path to the ESM embedding dictionary pickle."),
        "dataset_paths":              dict(type=str, nargs="+", help="One or more training CSV paths (concatenated)."),
        "model_name":                 dict(type=str, help="HuggingFace base model to fine-tune."),
        "n_steps":                    dict(type=int, help="GRPO training steps per run."),
        "batch_size":                 dict(type=int, help="Per-device prompt batch size."),
        "num_generations":            dict(type=int, help="GRPO generations per prompt."),
        "save_every":                 dict(type=int, help="Checkpoint interval in steps (default: n_steps)."),
        "save_ckpt":                  dict(action=argparse.BooleanOptionalAction,
                                           help="Save GRPO training checkpoints (checkpoint-N dirs). Default off; enable with --save_ckpt."),
        "eval_samples":               dict(type=int, help="Held-out rows used for primal/dual eval."),
        "seeds":                      dict(type=int, nargs="+", help="Random seeds; one run per seed per condition."),
        "full_fine_tuning":           dict(action=argparse.BooleanOptionalAction,
                                           help="Full fine-tuning (--no-full_fine_tuning uses QLoRA)."),
        "infer_batch_size":           dict(type=int, help="Batch size for bridge + held-out eval generation."),
        "max_new_tokens_primal":      dict(type=int, help="Max new tokens for primal completions."),
        "max_new_tokens_dual":        dict(type=int, help="Max new tokens for dual completions."),
        "temperature":                dict(type=float, help="Sampling temperature for all generation."),
        "top_p":                      dict(type=float, help="Nucleus sampling top_p for all generation."),
        "top_k":                      dict(type=int, help="Top-k for all generation."),
        "think_target_tokens_primal": dict(type=int, help="Target <think> length for the primal length bonus."),
        "think_target_tokens_dual":   dict(type=int, help="Target <think> length for the dual length bonus."),
        "length_w":                   dict(type=float, help="Length bonus weight."),
        "length_m":                   dict(type=str, choices=["decoupled", "coupled"],
                                           help="Length bonus mode: 'decoupled' bell-shape, or 'coupled' with answer reward. See rewards.length_bonus_func."),
        "class_weight_yes":           dict(type=float, help="Minority-class ('yes') amplifier on the primal answer reward."),
        "dual_warmup_steps":          dict(type=int, help="Steps before the dual reward activates (default: n_steps // 10)."),
        "test_size":                  dict(type=float, help="Held-out test fraction for the train/test split."),
        "split_seed":                 dict(type=int, help="Random state for the fixed train/test split."),
        "use_sft":                    dict(action=argparse.BooleanOptionalAction,
                                           help="SFT warm-start on teacher traces before GRPO (per seed, per condition)."),
        "sft_traces_dir":             dict(type=str, help="Directory holding primal_traces.csv / dual_traces.csv."),
        "sft_epochs":                 dict(type=int, help="SFT epochs."),
        "sft_lr":                     dict(type=float, help="SFT learning rate."),
        "sft_batch_size":             dict(type=int, help="SFT per-device batch size."),
        "sft_max_seq_len":            dict(type=int, help="Drop SFT traces whose prompt+completion exceeds this length."),
        "parser":                     dict(type=str, choices=["regex", "xfinder"],
                                           help="Answer-extraction strategy for eval and rewards."),
        "xfinder_model":              dict(type=str, help="HuggingFace model for the xFinder parser."),
        "xfinder_batch_size":         dict(type=int, help="Batch size for xFinder extraction."),
    }

    parser = argparse.ArgumentParser(
        description="Train and evaluate the rbio_dual framework. Every run-config "
                    "value can be set via a CLI flag and/or a --config JSON file "
                    "(CLI flags override JSON, which overrides built-in defaults).")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to a JSON file of run-config values. Keys must "
                             "match the long-form flag names. CLI flags take "
                             "precedence over keys in this file.")
    for _name, _spec in PARAM_SPECS.items():
        # default=SUPPRESS => only explicitly-passed flags land in the namespace,
        # which is how we detect "CLI provided" for the precedence merge.
        parser.add_argument(f"--{_name}", default=argparse.SUPPRESS, **_spec)

    _parsed = vars(parser.parse_args())
    _config_path = _parsed.pop("config", None)

    config_from_file = {}
    if _config_path is not None:
        with open(_config_path) as _f:
            config_from_file = json.load(_f)
        _unknown = set(config_from_file) - set(DEFAULTS)
        if _unknown:
            parser.error(f"Unknown key(s) in {_config_path}: {sorted(_unknown)}. "
                         f"Valid keys: {sorted(DEFAULTS)}")

    # Precedence: built-in defaults < config JSON < explicit CLI flags.
    resolved = {**DEFAULTS, **config_from_file, **_parsed}

    # Derive the two n_steps-dependent values when left unset.
    if resolved["save_every"] is None:
        resolved["save_every"] = resolved["n_steps"]
    if resolved["dual_warmup_steps"] is None:
        resolved["dual_warmup_steps"] = resolved["n_steps"] // 10

    args = argparse.Namespace(**resolved)

    print("="*70)
    print(f"Arguments: {args}")
    print("="*70)

    RESULTS_PATH = Path(args.log).resolve().parent / "results"

    os.makedirs(str(RESULTS_PATH), exist_ok=True)
    os.environ["OUTPUT_DIR"] = str(RESULTS_PATH)

    # Persist the fully-resolved run config up front, so every results dir is
    # self-describing and the run is reproducible even if training later fails.
    with open(RESULTS_PATH / "run_config.json", "w") as _f:
        json.dump(resolved, _f, indent=2)
    print(f"Saved run_config.json to {RESULTS_PATH / 'run_config.json'}")

    import sys
    sys.path.insert(0, str(FILE_DIR / 'training'))

    import warnings
    warnings.filterwarnings("ignore", message=".*Caching is incompatible with gradient checkpointing.*")

    import time
    _SCRIPT_START   = time.perf_counter()
    _SECTION_TIMES: list[tuple[str, float]] = []   # ordered list of (name, seconds)

    def _section_end(name: str, start: float) -> None:
        """Record and print elapsed seconds for a completed top-level section."""
        elapsed = time.perf_counter() - start
        _SECTION_TIMES.append((name, elapsed))
        print(f"\n[TIMING] {name}: {elapsed:.1f}s\n", flush=True)

    _t = time.time()
    def _p(name):
        global _t; now = time.time(); print(f"  [{now - _t:.1f}s] {name}", flush=True); _t = now

    _start_imports = time.perf_counter()
    print("Importing libraries...", flush=True)
    import re; _p("re")
    from typing import List, Optional; _p("typing")
    import numpy as np; _p("numpy")
    import pandas as pd; _p("pandas")
    import torch; _p("torch")
    from tqdm.auto import tqdm; _p("tqdm")
    from sklearn.model_selection import train_test_split; _p("sklearn")
    print(f"  torch {torch.__version__}  |  CUDA: {torch.cuda.is_available()}", flush=True)

    print("Importing HuggingFace stack...", flush=True)
    from datasets import Dataset; _p("datasets")
    from trl import GRPOTrainer; _p("trl.GRPOTrainer")

    print("Importing training package...", flush=True)
    from rewards import *; _p("rewards")
    from utils import (
        set_random_seeds,
        load_mlp_classifier,
        setup_model_and_tokenizer,
        create_training_config,
        mlp_classifier_inference,
        MLPClassifier,
    ); _p("utils")
    from prompts import SYSTEM_PROMPT, THINK_BRIEF_PRIMARY, THINK_BRIEF_DUAL; _p("prompts")
    from data import load_and_prepare_dataset, create_mlp_labeled_dataset_generator; _p("data")
    from generation import (GenConfig, evaluate_primal_on_holdout,
                            generate_phase_a_predictions); _p("generation")
    from dual_utils import (load_kg_data, add_dual, build_dual_prompt,
                            create_mlp_labeled_dual_dataset_generator,
                            build_phase_b_records, evaluate_dual_on_holdout); _p("dual_utils")
    from sft import build_sft_dataset, run_sft, load_sft_pairs; _p("sft")
    from parsing import build_parser; _p("parsing")
    print("Imports done.", flush=True)
    _section_end("Imports", _start_imports)

    # Training configuration (all values resolved from CLI / --config / defaults)
    MODEL_NAME       = args.model_name
    N_STEPS          = args.n_steps
    BATCH_SIZE       = args.batch_size
    NUM_GENERATIONS  = args.num_generations
    SAVE_EVERY       = args.save_every
    SAVE_CKPT        = args.save_ckpt
    EVAL_SAMPLES     = args.eval_samples
    SEEDS            = args.seeds
    N_RUNS           = len(SEEDS)
    MAX_NEW_TOKENS_PRIMAL = args.max_new_tokens_primal   # primal completions are short
    MAX_NEW_TOKENS_DUAL   = args.max_new_tokens_dual     # dual prompts are long; need headroom for <think>+<answer>
    INFER_BATCH_SIZE      = args.infer_batch_size        # bridge + held-out evals run in batches of this size
    FULL_FINE_TUNING      = args.full_fine_tuning        # set False (--no-full_fine_tuning) to use QLoRA (4-bit base + LoRA r=64)

    # Sampling params shared by every generation site (eval, bridge, reward dual rollout).
    TEMPERATURE = args.temperature
    TOP_P       = args.top_p
    TOP_K       = args.top_k

    # Length-penalty targets for <think> content. Implements the gated brevity
    # reward from GRPO-LEAD (arXiv:2504.09696) + Laser-D (arXiv:2505.15612). Modified
    # to be a bell shaped reward to prevent short answer gaming. Defaults calibrated
    # on Sonnet 4.6 reasoning-trace median think lengths.
    THINK_TARGET_TOKENS_PRIMAL = args.think_target_tokens_primal
    THINK_TARGET_TOKENS_DUAL   = args.think_target_tokens_dual
    LENGTH_WEIGHT              = args.length_w
    LENGTH_MODE                = args.length_m

    CLASS_WEIGHT_YES  = args.class_weight_yes   # minority-class amplifier on primal answer when lbl == 1
    DUAL_WARMUP_STEPS = args.dual_warmup_steps  # dual reward activates after format has stabilized

    MLP_MODEL_PATH = args.mlp_model_path
    EMBEDDING_FILE = args.embedding_file
    DATASET_PATHS  = args.dataset_paths

    # SFT warm-start config (active only when --use_sft). Pairs used in SFT are
    # excluded from the GRPO training pool of the matching condition.
    USE_SFT         = bool(args.use_sft)
    SFT_TRACES_DIR  = Path(args.sft_traces_dir)
    SFT_EPOCHS      = args.sft_epochs
    SFT_LR          = args.sft_lr
    SFT_BATCH_SIZE  = args.sft_batch_size
    SFT_MAX_SEQ_LEN = args.sft_max_seq_len

    # Answer-extraction strategy, shared by eval, the Phase-A bridge, and rewards.
    answer_parser = build_parser(args.parser, model=args.xfinder_model,
                                 batch_size=args.xfinder_batch_size)

    # Generation/sampling budget threaded into the package eval + bridge helpers.
    GEN = GenConfig(
        temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K,
        max_new_tokens_primal=MAX_NEW_TOKENS_PRIMAL,
        max_new_tokens_dual=MAX_NEW_TOKENS_DUAL,
        infer_batch_size=INFER_BATCH_SIZE,
    )

    print("=== rbio_dual experiment ===")
    print(f"  model      : {MODEL_NAME}")
    print(f"  steps      : {N_STEPS}")
    print(f"  batch×gen  : {BATCH_SIZE} × {NUM_GENERATIONS}")
    print(f"  ft mode    : {'FULL' if FULL_FINE_TUNING else 'QLoRA'}")
    print(f"  seeds      : {SEEDS}")
    print(f"  use_sft    : {USE_SFT}" + (f"  (traces: {SFT_TRACES_DIR}, "
          f"{SFT_EPOCHS} ep, lr {SFT_LR})" if USE_SFT else ""))
    print(f"  results    : {RESULTS_PATH}")
    print("============================")


    # ---------------------------------------------------------------------------
    # Reward functions
    # ---------------------------------------------------------------------------

    _PRIMAL_DEBUG_PRINTED = [False]
    _DUAL_DEBUG_PRINTED   = [False]

    # Reward decomposition over training. Each reward call (~ one training step)
    # appends the batch mean AND std of every reward component for the active
    # condition. Saved to reward_components.json and plotted, to show which
    # term drives learning (and its spread) and whether the parser changes that.
    _REWARD_DECOMP        = {"No Dual": [], "Dual": []}   # cond -> list[ per-step dict ]
    _REWARD_DECOMP_ACTIVE = [None]                        # set before each trainer.train()

    def _mean_std(xs):
        """(mean, std) of a batch component list; (nan, nan) when absent/empty."""
        if xs is None or len(xs) == 0:
            return float("nan"), float("nan")
        a = np.asarray(xs, dtype=float)
        return float(a.mean()), float(a.std())

    def compute_simple_reward(completions, label, classes, class_confidences,
                            keywords, **kwargs) -> List[float]:
        """Primal reward. Class balance is handled by upsampling the minority class
        in the training dataset.

        Used by no-dual training AND dual training.
        """
        scores = []
        _fmt_l, _men_l, _ans_l, _lb_l = [], [], [], []   # component accumulators
        answers = answer_parser.primal_batch(completions, kwargs["user_prompt"])
        for completion, answer, lbl, class_list, confidences, keyword_list in zip(
            completions, answers, label, classes, class_confidences, keywords
        ):
            format_reward  = composite_formatting_reward(completion)
            mention_reward = keywords_mentioned_in_think(completion, keyword_list)
            raw_answer     = reward_answer_against_label(answer, class_list, confidences)
            
            if LENGTH_WEIGHT > 0:
                length_bonus   = length_bonus_func(
                    raw_answer, completion, THINK_TARGET_TOKENS_PRIMAL, LENGTH_MODE
                )
            else:
                length_bonus = 0.0
            # Un-normalized: GRPO advantage normalization handles scale.
            scores.append(format_reward
                        + 2.0 * raw_answer
                        + mention_reward
                        + LENGTH_WEIGHT * length_bonus)
            _fmt_l.append(format_reward); _men_l.append(mention_reward)
            _ans_l.append(raw_answer);    _lb_l.append(length_bonus)

        _cond = _REWARD_DECOMP_ACTIVE[0]
        if _cond is not None:
            row = {"step": len(_REWARD_DECOMP[_cond])}
            for _name, _lst in (("format", _fmt_l), ("mention", _men_l),
                                ("answer", _ans_l), ("length_bonus", _lb_l),
                                ("total", scores)):
                _m, _s = _mean_std(_lst)
                row[_name] = _m; row[f"{_name}_std"] = _s
            # Diagnostics (observability only): raw primal think length + yes-rate.
            _ptk_m, _ptk_s = _mean_std([count_tokens_in_think(c) for c in completions])
            row["primal_think_tokens"] = _ptk_m; row["primal_think_tokens_std"] = _ptk_s
            _np_parsed = sum(1 for a in answers if a is not None)
            row["primal_frac_yes"] = (sum(1 for a in answers if a is True) / _np_parsed
                                      if _np_parsed else float("nan"))
            _REWARD_DECOMP[_cond].append(row)

        if not _PRIMAL_DEBUG_PRINTED[0]:
            _PRIMAL_DEBUG_PRINTED[0] = True
            fmt0 = composite_formatting_reward(completions[0])
            men0 = keywords_mentioned_in_think(completions[0], keywords[0])
            ans0 = reward_answer_against_label(answers[0], classes[0], class_confidences[0])
            think_toks0 = count_tokens_in_think(completions[0])
            lb0 = length_bonus_func(ans0, completions[0], THINK_TARGET_TOKENS_PRIMAL, LENGTH_MODE)
            print("\n[PRIMAL DEBUG] First batch sample:")
            print(f"  completion:   {completions[0]}")
            print(f"  format:       {fmt0:.3f}")
            print(f"  mention:      {men0:.3f}")
            print(f"  answer:       {ans0:.3f}")
            print(f"  think_tokens: {think_toks0}  (target {THINK_TARGET_TOKENS_PRIMAL})")
            print(f"  length_bonus: {lb0:.3f}")
            ceiling0 = 2.0 + 2.0 + LENGTH_WEIGHT
            print(f"  raw_reward:   {scores[0]:.3f}  (what GRPO sees)")
            print(f"  normalized:   {scores[0] / ceiling0:.3f}  (raw / {ceiling0:.2f}, plotting only)")
        return scores


    def compute_dual_only_reward(completions, gene_monitored, **kwargs) -> List[float]:
        """Phase B reward: only scores the actual dual completion produced by the
        trainer's own generate. No second generate, no class reweighting (the
        tiered extract_dual_answer is already class-balanced), no keywords (primal
        concept, not relevant to identification).
        """
        scores = []
        for completion, gene_m in zip(completions, gene_monitored):
            gene_m_u = gene_m.upper()
            fmt          = composite_formatting_reward(completion)
            mention      = gene_in_think(completion, gene_m_u)
            answer       = extract_dual_answer(completion, gene_m_u)  # in {0, 0.2, 0.5, 1.0}
            
            if LENGTH_WEIGHT > 0:
                length_bonus = length_bonus_func(
                    answer, completion, THINK_TARGET_TOKENS_DUAL, LENGTH_MODE
                )
            else:
                length_bonus = 0.0
            # Un-normalized: GRPO advantage normalization handles scale.
            scores.append(fmt + mention + 2.0 * answer
                        + LENGTH_WEIGHT * length_bonus)

        if not _DUAL_DEBUG_PRINTED[0]:
            _DUAL_DEBUG_PRINTED[0] = True
            gene_m0 = gene_monitored[0].upper()
            fmt0 = composite_formatting_reward(completions[0])
            men0 = gene_in_think(completions[0], gene_m0)
            ans0 = extract_dual_answer(completions[0], gene_m0)
            think_toks0 = count_tokens_in_think(completions[0])
            lb0 = length_bonus_func(ans0, completions[0], THINK_TARGET_TOKENS_DUAL, LENGTH_MODE)
            print("\n[DUAL DEBUG] First batch sample:")
            print(f"  completion:     {completions[0]}")
            print(f"  gene_monitored: {gene_m0}")
            print(f"  format:         {fmt0:.3f}")
            print(f"  mention:        {men0:.3f}")
            print(f"  dual_answer:    {ans0:.3f}")
            print(f"  think_tokens:   {think_toks0}  (target {THINK_TARGET_TOKENS_DUAL})")
            print(f"  length_bonus:   {lb0:.3f}  (× dual_answer when gated)")
            ceiling0 = 4.0 + LENGTH_WEIGHT
            print(f"  raw_reward:     {scores[0]:.3f}  (what GRPO sees)")
            print(f"  normalized:     {scores[0] / ceiling0:.3f}  (raw / {ceiling0:.2f}, plotting only)")
        return scores


    def compute_combined_reward(model, tokenizer):
        """Factory: returns a reward fn that scores primal completions AND a second
        (dual) generation in the same GRPO step. Mirrors the DuPO / CellDuality
        pattern: gradient flows only through the primal rollout; the dual rollout
        is generated under torch.no_grad() and serves as a self-supervised reward
        signal. Returned reward is primal + dual per example (un-normalized;
        GRPO advantage normalization handles scale).
        """
        _step_count     = [0]
        _warmup_printed = [False]
        _active_printed = [False]

        def dual_answer_scores(dual_texts, genes, candidates_list, questions):
            """Dual answer term. regex: tiered extract_dual_answer; xfinder: hard
            correctness of the xFinder-extracted pick (consistent with the primal
            term delegating extraction to the parser)."""
            if answer_parser.name == "xfinder":
                picks = answer_parser.dual_batch(dual_texts, candidates_list, questions)
                return [1.0 if (pk is not None and pk == g.upper()) else 0.0
                        for pk, g in zip(picks, genes)]
            return [extract_dual_answer(t, g) for t, g in zip(dual_texts, genes)]

        def compute_combined(
            completions,
            label,
            classes,
            class_confidences,
            keywords,
            gene_perturbed,
            gene_monitored,
            perturbed_gene_summary,
            gene_monitored_rn_summaries,
            potential_genes,
            **kwargs,
        ) -> List[float]:
            _dual_active = _step_count[0] >= DUAL_WARMUP_STEPS
            user_prompts = kwargs["user_prompt"]
            primal_answers = answer_parser.primal_batch(completions, user_prompts)

            # ---- 1. Primal scores (compute_simple_reward formula + CLASS_WEIGHT_YES) ----
            primal_scores = []
            _pfmt_l, _pmen_l, _pans_l, _plb_l = [], [], [], []   # primal component accumulators
            for completion, answer, lbl, class_list, confidences, keyword_list in zip(
                completions, primal_answers, label, classes, class_confidences, keywords
            ):
                fmt    = composite_formatting_reward(completion)
                men    = keywords_mentioned_in_think(completion, keyword_list)
                raw_a  = reward_answer_against_label(answer, class_list, confidences)
                w      = CLASS_WEIGHT_YES if lbl == 1 else 1.0
                if LENGTH_WEIGHT > 0:
                    lb = length_bonus_func(raw_a, completion, THINK_TARGET_TOKENS_PRIMAL, LENGTH_MODE)
                else:
                    lb = 0.0
                primal_scores.append(fmt + 2.0 * raw_a * w + men + LENGTH_WEIGHT * lb)
                _pfmt_l.append(fmt); _pmen_l.append(men); _pans_l.append(raw_a); _plb_l.append(lb)

            def _record_decomp(dual_lists=None, total=None, extra=None):
                """Append one per-step decomposition row (mean + std per aspect) for
                the active condition. dual_lists=None during warmup -> dual NaN.
                `total` is the actual per-example reward GRPO sees (primal_scores in
                warmup, primal+dual when active) -> recorded as the learning curve.
                `extra` is an optional dict of pre-computed diagnostic scalars merged
                verbatim into the row (observability only, not part of the reward)."""
                cond = _REWARD_DECOMP_ACTIVE[0]
                if cond is None:
                    return
                row = {"step": len(_REWARD_DECOMP[cond])}
                for _name, _lst in (("format", _pfmt_l), ("mention", _pmen_l),
                                    ("answer", _pans_l), ("length_bonus", _plb_l),
                                    ("primal_total", primal_scores),
                                    ("total", total)):
                    _m, _s = _mean_std(_lst)
                    row[_name] = _m; row[f"{_name}_std"] = _s
                _dnames = ("dual_format", "dual_mention", "dual_answer",
                           "dual_length", "dual_total")
                for _i, _name in enumerate(_dnames):
                    _m, _s = _mean_std(dual_lists[_i] if dual_lists is not None else None)
                    row[_name] = _m; row[f"{_name}_std"] = _s
                if extra:
                    row.update(extra)
                _REWARD_DECOMP[cond].append(row)

            # Diagnostic primal extras (observability only): computed every step so the
            # warmup rows carry them too. Available before the warmup branch.
            _primal_extra = {}
            _ptk_m, _ptk_s = _mean_std([count_tokens_in_think(c) for c in completions])
            _primal_extra["primal_think_tokens"] = _ptk_m
            _primal_extra["primal_think_tokens_std"] = _ptk_s
            _np_parsed = sum(1 for a in primal_answers if a is not None)
            _primal_extra["primal_frac_yes"] = (
                sum(1 for a in primal_answers if a is True) / _np_parsed
                if _np_parsed else float("nan"))

            # ---- 2. If still in warmup: skip dual generation entirely ----
            if not _dual_active:
                if not _warmup_printed[0]:
                    _warmup_printed[0] = True
                    lbl0 = label[0]
                    fmt0 = composite_formatting_reward(completions[0])
                    men0 = keywords_mentioned_in_think(completions[0], keywords[0])
                    ans0 = reward_answer_against_label(primal_answers[0], classes[0], class_confidences[0])
                    think_toks0 = count_tokens_in_think(completions[0])
                    lb0  = length_bonus_func(ans0, completions[0], THINK_TARGET_TOKENS_PRIMAL, LENGTH_MODE)
                    w0   = CLASS_WEIGHT_YES if lbl0 == 1 else 1.0

                    # One-shot dual generation for sample [0] only, behavioral
                    # inspection during warmup; does NOT contribute to reward.
                    answer_str0 = "yes" if primal_answers[0] is True else "no"
                    dual_user0 = build_dual_prompt(
                        gene_perturbed[0], answer_str0,
                        perturbed_gene_summary[0],
                        gene_monitored_rn_summaries[0],
                        potential_genes[0],
                    )
                    dual_prompt0 = tokenizer.apply_chat_template(
                        [{"role": "system", "content": SYSTEM_PROMPT + THINK_BRIEF_DUAL},
                        {"role": "user",   "content": dual_user0}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=True,
                    )
                    was_training = model.training
                    model.eval()
                    _tool_call_ids = tokenizer("<tool_call>", add_special_tokens=False)["input_ids"]
                    with torch.no_grad():
                        tokenizer.padding_side = "left"
                        _enc_dbg = tokenizer(
                            [dual_prompt0], return_tensors="pt",
                            padding=True, truncation=True,
                        ).to(model.device)
                        _out_dbg = model.generate(
                            **_enc_dbg,
                            max_new_tokens=MAX_NEW_TOKENS_DUAL,
                            do_sample=True,
                            temperature=TEMPERATURE,
                            top_p=TOP_P,
                            top_k=TOP_K,
                            eos_token_id=model.generation_config.eos_token_id,
                            pad_token_id=model.generation_config.pad_token_id,
                            bad_words_ids=[_tool_call_ids],
                        )
                    if was_training:
                        model.train()
                    dual_text0 = tokenizer.batch_decode(
                        _out_dbg[:, _enc_dbg["input_ids"].shape[1]:],
                        skip_special_tokens=True,
                    )[0]
                    dual_text0 = re.sub(r'<tool_call>.*', '', dual_text0, flags=re.DOTALL).strip()

                    gene_m0 = gene_monitored[0].upper()
                    d_fmt0 = composite_formatting_reward(dual_text0)
                    d_men0 = gene_in_think(dual_text0, gene_m0)
                    d_ans0 = dual_answer_scores([dual_text0], [gene_monitored[0]],
                                                [potential_genes[0].split("|")], [dual_user0])[0]
                    d_toks0 = count_tokens_in_think(dual_text0)
                    d_lb0  = length_bonus_func(d_ans0, dual_text0, THINK_TARGET_TOKENS_DUAL, LENGTH_MODE)

                    print(f"\n[COMBINED DEBUG] step {_step_count[0]}/{DUAL_WARMUP_STEPS} "
                        f"(warmup, primal-only reward; dual shown for inspection)")
                    print(f"  primal completion: {completions[0]}")
                    print(f"  dual   completion: {dual_text0}")
                    print(f"  gene_monitored:    {gene_m0}   label: {lbl0}   class_w: ×{w0}")
                    print("  -- primal --")
                    print(f"    format:         {fmt0:.3f}")
                    print(f"    mention:        {men0:.3f}")
                    print(f"    answer:         {ans0:.3f}   weighted: {2.0 * ans0 * w0:.3f}  (2.0 × answer × class_w)")
                    print(f"    think_tokens:   {think_toks0}  (target {THINK_TARGET_TOKENS_PRIMAL})")
                    print(f"    length_bonus:   {lb0:.3f}")
                    print(f"    primal_raw:     {primal_scores[0]:.3f}")
                    print("  -- dual (inspection only, not in reward) --")
                    print(f"    format:         {d_fmt0:.3f}")
                    print(f"    mention:        {d_men0:.3f}")
                    print(f"    dual_answer:    {d_ans0:.3f}   weighted: {2.0 * d_ans0:.3f}  (2.0 × answer)")
                    print(f"    think_tokens:   {d_toks0}  (target {THINK_TARGET_TOKENS_DUAL})")
                    print(f"    length_bonus:   {d_lb0:.3f}  (× dual_answer when gated)")
                    _exp_w = 0.5 * 1.0 + 0.5 * CLASS_WEIGHT_YES
                    ceiling0 = 2.0 + 2.0 * _exp_w + LENGTH_WEIGHT
                    print(f"  primal_raw:       {primal_scores[0]:.3f}  (what GRPO sees during warmup)")
                    print(f"  normalized:       {primal_scores[0] / ceiling0:.3f}  "
                        f"(raw / {ceiling0:.2f}, E[class_w]={_exp_w:.2f}, plotting only)")
                _record_decomp(dual_lists=None, total=primal_scores,   # warmup: dual not in reward yet
                               extra=_primal_extra)
                _step_count[0] += 1
                return primal_scores

            # ---- 3. Build dual prompts conditioned on each primal's yes/no answer ----
            dual_chat_prompts, dual_users = [], []
            for primal_ans, gp, ps, rns, pg in zip(
                primal_answers, gene_perturbed,
                perturbed_gene_summary, gene_monitored_rn_summaries, potential_genes,
            ):
                answer_str = "yes" if primal_ans is True else "no"
                dual_user = build_dual_prompt(gp, answer_str, ps, rns, pg)
                dual_users.append(dual_user)
                dual_chat_prompts.append(
                    tokenizer.apply_chat_template(
                        [{"role": "system", "content": SYSTEM_PROMPT + THINK_BRIEF_DUAL},
                        {"role": "user",   "content": dual_user}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=True,
                    )
                )

            # ---- 4. Generate dual completions (eval mode, no_grad, left padding) ----
            was_training = model.training
            model.eval()
            _tool_call_ids = tokenizer("<tool_call>", add_special_tokens=False)["input_ids"]
            with torch.no_grad():
                tokenizer.padding_side = "left"
                enc2 = tokenizer(
                    dual_chat_prompts, return_tensors="pt",
                    padding=True, truncation=True,
                ).to(model.device)
                out2 = model.generate(
                    **enc2,
                    max_new_tokens=MAX_NEW_TOKENS_DUAL,
                    do_sample=True,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    top_k=TOP_K,
                    eos_token_id=model.generation_config.eos_token_id,
                    pad_token_id=model.generation_config.pad_token_id,
                    bad_words_ids=[_tool_call_ids],
                )
            if was_training:
                model.train()

            dual_texts = tokenizer.batch_decode(
                out2[:, enc2["input_ids"].shape[1]:], skip_special_tokens=True
            )
            dual_texts = [re.sub(r'<tool_call>.*', '', t, flags=re.DOTALL).strip()
                        for t in dual_texts]

            # ---- 5. Dual scores: format + mention + parser-based answer + length ----
            candidates_list = [pg.split("|") for pg in potential_genes]
            dual_answers = dual_answer_scores(dual_texts, gene_monitored,
                                              candidates_list, dual_users)
            dual_scores = []
            _dfmt_l, _dmen_l, _dans_l, _dlb_l = [], [], [], []   # dual component accumulators
            for dual_completion, gene_m, d_ans in zip(dual_texts, gene_monitored, dual_answers):
                gene_m_u = gene_m.upper()
                d_fmt = composite_formatting_reward(dual_completion)
                d_men = gene_in_think(dual_completion, gene_m_u)
                if LENGTH_WEIGHT > 0:
                    d_lb  = length_bonus_func(d_ans, dual_completion, THINK_TARGET_TOKENS_DUAL, LENGTH_MODE)
                else:
                    d_lb = 0.0
                dual_scores.append(d_fmt + d_men + 2.0 * d_ans + LENGTH_WEIGHT * d_lb)
                _dfmt_l.append(d_fmt); _dmen_l.append(d_men); _dans_l.append(d_ans); _dlb_l.append(d_lb)

            # ---- 6. Combined per-example reward (un-normalized sum) ----
            scores = [p + d for p, d in zip(primal_scores, dual_scores)]
            # Dual diagnostics (observability only): raw dual think length + the
            # dual_answer tier composition (regex tiers {1.0, 0.5, 0.2, 0.0}; xfinder
            # is binary so only t10/t00 populate).
            _dtk_m, _dtk_s = _mean_std([count_tokens_in_think(t) for t in dual_texts])
            _dual_extra = {"dual_think_tokens": _dtk_m, "dual_think_tokens_std": _dtk_s,
                           "dual_ans_t10": 0.0, "dual_ans_t05": 0.0,
                           "dual_ans_t02": 0.0, "dual_ans_t00": 0.0}
            if dual_answers:
                for _v in dual_answers:
                    if _v >= 0.99:   _dual_extra["dual_ans_t10"] += 1
                    elif _v >= 0.5:  _dual_extra["dual_ans_t05"] += 1
                    elif _v >= 0.2:  _dual_extra["dual_ans_t02"] += 1
                    else:            _dual_extra["dual_ans_t00"] += 1
                for _k in ("dual_ans_t10", "dual_ans_t05", "dual_ans_t02", "dual_ans_t00"):
                    _dual_extra[_k] /= len(dual_answers)
            _record_decomp(dual_lists=(_dfmt_l, _dmen_l, _dans_l, _dlb_l, dual_scores),
                           total=scores, extra={**_primal_extra, **_dual_extra})

            # ---- 7. One-shot first-batch debug print ----
            if not _active_printed[0]:
                _active_printed[0] = True
                lbl0 = label[0]
                gene_m0 = gene_monitored[0].upper()
                # Primal side
                fmt0 = composite_formatting_reward(completions[0])
                men0 = keywords_mentioned_in_think(completions[0], keywords[0])
                ans0 = reward_answer_against_label(primal_answers[0], classes[0], class_confidences[0])
                think_toks0 = count_tokens_in_think(completions[0])
                lb0  = length_bonus_func(ans0, completions[0], THINK_TARGET_TOKENS_PRIMAL, LENGTH_MODE)
                w0   = CLASS_WEIGHT_YES if lbl0 == 1 else 1.0
                # Dual side
                d_fmt0 = composite_formatting_reward(dual_texts[0])
                d_men0 = gene_in_think(dual_texts[0], gene_m0)
                d_ans0 = dual_answers[0]
                d_toks0 = count_tokens_in_think(dual_texts[0])
                d_lb0  = length_bonus_func(d_ans0, dual_texts[0], THINK_TARGET_TOKENS_DUAL, LENGTH_MODE)
                print("\n[COMBINED DEBUG] First batch sample (dual active):")
                print(f"  primal completion: {completions[0]}")
                print(f"  dual   completion: {dual_texts[0]}")
                print(f"  gene_monitored:    {gene_m0}   label: {lbl0}   class_w: ×{w0}")
                print("  -- primal --")
                print(f"    format:         {fmt0:.3f}")
                print(f"    mention:        {men0:.3f}")
                print(f"    answer:         {ans0:.3f}   weighted: {2.0 * ans0 * w0:.3f}  (2.0 × answer × class_w)")
                print(f"    think_tokens:   {think_toks0}  (target {THINK_TARGET_TOKENS_PRIMAL})")
                print(f"    length_bonus:   {lb0:.3f}")
                print(f"    primal_raw:     {primal_scores[0]:.3f}")
                print("  -- dual --")
                print(f"    format:         {d_fmt0:.3f}")
                print(f"    mention:        {d_men0:.3f}")
                print(f"    dual_answer:    {d_ans0:.3f}   weighted: {2.0 * d_ans0:.3f}  (2.0 × answer)")
                print(f"    think_tokens:   {d_toks0}  (target {THINK_TARGET_TOKENS_DUAL})")
                print(f"    length_bonus:   {d_lb0:.3f}  (× dual_answer when gated)")
                print(f"    dual_raw:       {dual_scores[0]:.3f}")
                _exp_w = 0.5 * 1.0 + 0.5 * CLASS_WEIGHT_YES
                ceiling0 = (2.0 + 2.0 * _exp_w + LENGTH_WEIGHT) + (4.0 + LENGTH_WEIGHT)
                print(f"  COMBINED:         {scores[0]:.3f}  (primal_raw + dual_raw, what GRPO sees)")
                print(f"  normalized:       {scores[0] / ceiling0:.3f}  "
                    f"(raw / {ceiling0:.2f}, E[class_w]={_exp_w:.2f}, plotting only)")

            _step_count[0] += 1
            return scores

        return compute_combined


    # ---------------------------------------------------------------------------
    # Data prep, shared across all runs
    # ---------------------------------------------------------------------------

    _start_data_prep = time.perf_counter()
    print("Loading dataset...")
    dataset_df = load_and_prepare_dataset(DATASET_PATHS)

    print("Loading MLP classifier...")
    load_mlp_classifier(MLP_MODEL_PATH, EMBEDDING_FILE, MLPClassifier)

    # Fixed train/test split shared across all runs
    train_df, test_df = train_test_split(dataset_df, test_size=args.test_size,
                                         random_state=args.split_seed)
    train_df = train_df.reset_index(drop=True)
    test_df  = test_df.reset_index(drop=True)
    print(f"Train: {len(train_df)} rows  |  Test: {len(test_df)} rows")

    # KG + dual columns built ONCE for both loops (no-dual needs test_df_dual for
    # dual held-out eval; dual needs train_df_dual for Phase A predictions/Phase B).
    print("Loading KG data for dual task (loaded once for all runs)...")
    gs, kg = load_kg_data()

    print("Enriching train and test splits with dual-task columns...")
    train_df_dual = add_dual(train_df, gs, kg)
    test_df_dual  = add_dual(test_df,  gs, kg)
    print("Done.")

    # ---- SFT pair exclusion -------------------------------------------------
    # When SFT is on, every (gene_perturbed, gene_monitored) pair the model is
    # SFT'd on is removed from that condition's GRPO training pool (re-training on
    # it would be redundant). SFT pairs are drawn from the same random_state=42
    # train split, so they are train-only by construction; we still assert they
    # never touch the test split to guard against split drift.
    def _drop_pairs(df, pairs):
        if not pairs:
            return df
        key = zip(df["gene_perturbed"].str.upper(), df["gene_monitored"].str.upper())
        keep = [k not in pairs for k in key]
        return df[keep].reset_index(drop=True)

    train_pool_nodual = train_df_dual
    train_pool_dual   = train_df_dual
    if USE_SFT:
        PRIMAL_CSV = SFT_TRACES_DIR / "primal_traces.csv"
        DUAL_CSV   = SFT_TRACES_DIR / "dual_traces.csv"
        sft_pairs_primal = load_sft_pairs([PRIMAL_CSV])              # no-dual condition
        sft_pairs_dual   = load_sft_pairs([PRIMAL_CSV, DUAL_CSV])    # dual condition

        n_test_leaked = len(test_df_dual) - len(_drop_pairs(test_df_dual, sft_pairs_dual))
        assert n_test_leaked == 0, (
            f"{n_test_leaked} SFT pair(s) leaked into the test split, "
            f"check the train/test split seed.")

        train_pool_nodual = _drop_pairs(train_df_dual, sft_pairs_primal)
        train_pool_dual   = _drop_pairs(train_df_dual, sft_pairs_dual)
        print(f"SFT pair exclusion: no-dual pool {len(train_df_dual)}->"
              f"{len(train_pool_nodual)} ({len(sft_pairs_primal)} pairs), "
              f"dual pool {len(train_df_dual)}->{len(train_pool_dual)} "
              f"({len(sft_pairs_dual)} pairs)")

    # Held-out eval sets built once and shared across both conditions, so
    # Dual / No-Dual evaluations are guaranteed to score on the same rows.
    test_eval_df      = test_df.head(EVAL_SAMPLES).reset_index(drop=True)
    test_eval_df_dual = test_df_dual.head(EVAL_SAMPLES).reset_index(drop=True)
    print(f"Held-out eval set: {len(test_eval_df)} primal rows, "
        f"{len(test_eval_df_dual)} dual rows (shared across all runs)")
    _section_end("Data prep", _start_data_prep)


    # ===========================================================================
    # NO-DUAL RUNS: primal training only, but eval BOTH primal and dual held-out
    # ===========================================================================

    _start_no_dual = time.perf_counter()
    results_no_dual = []

    for seed in SEEDS:
        print(f"\n{'='*60}\nNO-DUAL run  |  seed={seed}\n{'='*60}")
        set_random_seeds(seed)
        _PRIMAL_DEBUG_PRINTED[0] = False

        model, tokenizer = setup_model_and_tokenizer(MODEL_NAME, full_fine_tuning=FULL_FINE_TUNING)
        set_reward_tokenizer(tokenizer)

        if USE_SFT:
            print("  SFT warm-start (primal traces)...")
            sft_ds = build_sft_dataset(
                tokenizer, [SFT_TRACES_DIR / "primal_traces.csv"],
                max_seq_len=SFT_MAX_SEQ_LEN, balance=True, seed=seed)
            run_sft(model, tokenizer, sft_ds,
                    output_dir=str(RESULTS_PATH / "sft" / f"no_dual_seed{seed}"),
                    epochs=SFT_EPOCHS, lr=SFT_LR, batch_size=SFT_BATCH_SIZE, seed=seed)

        n_consumed   = min(N_STEPS * BATCH_SIZE, len(train_pool_nodual))
        train_subset = train_pool_nodual.sample(n=n_consumed,
                                            random_state=seed).reset_index(drop=True)
        print(f"  train_subset: {n_consumed} unique rows (seed={seed})")

        print("  Building primal training dataset...")
        dataset = Dataset.from_generator(
            create_mlp_labeled_dataset_generator,
            gen_kwargs={"dataset_df": train_subset, "tokenizer": tokenizer,
                        "upsample_minority": True},
        )
        print(f"  Dataset: {len(dataset)} examples")

        config = create_training_config(
            output_dir=str(RESULTS_PATH / "checkpoints" / f"no_dual_seed{seed}"),
            batch_size=BATCH_SIZE,
            num_generations=NUM_GENERATIONS,
            max_steps=N_STEPS,
            save_every=SAVE_EVERY,
            save_ckpt=SAVE_CKPT,
            seed=seed,
        )
        trainer = GRPOTrainer(
            model=model,
            reward_funcs=compute_simple_reward,
            args=config,
            train_dataset=dataset,
            processing_class=tokenizer,
        )
        print("  Training (primal)...")
        _REWARD_DECOMP_ACTIVE[0] = "No Dual"
        trainer.train()
        _REWARD_DECOMP_ACTIVE[0] = None
        print("  Training complete.")

        print("  Evaluating on holdout (primal)...")
        primal_metrics = evaluate_primal_on_holdout(model, tokenizer, test_eval_df, answer_parser, GEN)
        print(f"  Primal - Acc {primal_metrics['accuracy']:.3f}  "
            f"P {primal_metrics['precision']:.3f}  R {primal_metrics['recall']:.3f}  "
            f"F1 {primal_metrics['f1']:.3f}  parse_rate {primal_metrics['parse_rate']:.3f}")

        print("  Evaluating on holdout (dual)...")
        dual_metrics = evaluate_dual_on_holdout(model, tokenizer, test_eval_df_dual, answer_parser, GEN)
        print(f"  Dual  - Acc {dual_metrics['accuracy']:.3f}  "
            f"parse_rate {dual_metrics['parse_rate']:.3f}")

        results_no_dual.append({
            "seed":           seed,
            "log_history":    trainer.state.log_history,
            "primal_metrics": primal_metrics,
            "dual_metrics":   dual_metrics,
        })

        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  Seed {seed} done.")

    print("\nAll no-dual runs complete.")
    _section_end("No-dual loop", _start_no_dual)


    # ===========================================================================
    # DUAL RUNS: primal + dual trained jointly, eval BOTH primal and dual held-out
    # ===========================================================================

    _start_dual = time.perf_counter()
    results_dual = []

    for seed in SEEDS:
        print(f"\n{'='*60}\nDUAL run  |  seed={seed}\n{'='*60}")
        set_random_seeds(seed)
        _PRIMAL_DEBUG_PRINTED[0] = False
        _DUAL_DEBUG_PRINTED[0]   = False

        model, tokenizer = setup_model_and_tokenizer(MODEL_NAME, full_fine_tuning=FULL_FINE_TUNING)
        set_reward_tokenizer(tokenizer)

        seed_dir = RESULTS_PATH / "checkpoints" / f"dual_seed{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        if USE_SFT:
            print("  SFT warm-start (primal + dual traces)...")
            sft_ds = build_sft_dataset(
                tokenizer,
                [SFT_TRACES_DIR / "primal_traces.csv", SFT_TRACES_DIR / "dual_traces.csv"],
                max_seq_len=SFT_MAX_SEQ_LEN, balance=True, seed=seed)
            run_sft(model, tokenizer, sft_ds,
                    output_dir=str(seed_dir / "sft"),
                    epochs=SFT_EPOCHS, lr=SFT_LR, batch_size=SFT_BATCH_SIZE, seed=seed)

        n_consumed   = min(N_STEPS * BATCH_SIZE, len(train_pool_dual))
        train_subset = train_pool_dual.sample(n=n_consumed,
                                            random_state=seed).reset_index(drop=True)
        print(f"  train_subset: {n_consumed} unique rows (seed={seed})")

        # ---- Single-pass dual training: primal + dual rewards computed jointly ----
        print("  Building combined (primal+dual) training dataset...")
        dataset = Dataset.from_generator(
            create_mlp_labeled_dual_dataset_generator,
            gen_kwargs={"dataset_df": train_subset, "tokenizer": tokenizer,
                        "upsample_minority": True},
        )
        print(f"  Dataset: {len(dataset)} examples")

        config = create_training_config(
            output_dir=str(seed_dir),
            batch_size=BATCH_SIZE,
            num_generations=NUM_GENERATIONS,
            max_steps=N_STEPS,
            save_every=SAVE_EVERY,
            save_ckpt=SAVE_CKPT,
            seed=seed,
        )
        trainer = GRPOTrainer(
            model=model,
            reward_funcs=compute_combined_reward(model, tokenizer),
            args=config,
            train_dataset=dataset,
            processing_class=tokenizer,
        )
        print("  Training (primal + dual, single pass)...")
        _REWARD_DECOMP_ACTIVE[0] = "Dual"
        trainer.train()
        _REWARD_DECOMP_ACTIVE[0] = None
        print("  Training complete.")
        log_history = trainer.state.log_history

        # ---- Held-out evaluations ----
        print("  Evaluating on holdout (primal)...")
        primal_metrics = evaluate_primal_on_holdout(model, tokenizer, test_eval_df, answer_parser, GEN)
        print(f"  Primal - Acc {primal_metrics['accuracy']:.3f}  "
            f"P {primal_metrics['precision']:.3f}  R {primal_metrics['recall']:.3f}  "
            f"F1 {primal_metrics['f1']:.3f}  parse_rate {primal_metrics['parse_rate']:.3f}")

        print("  Evaluating on holdout (dual)...")
        dual_metrics = evaluate_dual_on_holdout(model, tokenizer, test_eval_df_dual, answer_parser, GEN)
        print(f"  Dual  - Acc {dual_metrics['accuracy']:.3f}  "
            f"parse_rate {dual_metrics['parse_rate']:.3f}")

        results_dual.append({
            "seed":           seed,
            "log_history":    log_history,
            "primal_metrics": primal_metrics,
            "dual_metrics":   dual_metrics,
        })

        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  Seed {seed} done.")

    print("\nAll dual runs complete.")
    _section_end("Dual loop", _start_dual)


    # ===========================================================================
    # Persist machine-readable metrics for cross-config aggregation
    # ===========================================================================
    # Written before plotting so the metrics survive even if plotting fails. Values
    # are averaged across SEEDS. Consumed by plot_exp_length.py for the length sweep.
    def _mean_metrics(results, sub):           # sub in {"primal_metrics", "dual_metrics"}
        keys = results[0][sub].keys()
        return {k: float(np.mean([r[sub][k] for r in results])) for k in keys}

    metrics_payload = {
        "parser":   args.parser,
        "length_w": LENGTH_WEIGHT,
        "length_m": LENGTH_MODE,
        "seeds":    SEEDS,
        "no_dual":  {"primal": _mean_metrics(results_no_dual, "primal_metrics"),
                     "dual":   _mean_metrics(results_no_dual, "dual_metrics")},
        "dual":     {"primal": _mean_metrics(results_dual,    "primal_metrics"),
                     "dual":   _mean_metrics(results_dual,    "dual_metrics")},
    }
    with open(RESULTS_PATH / "metrics.json", "w") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"Saved metrics.json to {RESULTS_PATH / 'metrics.json'}")

    # Reward decomposition over training (one row per step per condition).
    with open(RESULTS_PATH / "reward_components.json", "w") as f:
        json.dump({"parser": args.parser, **_REWARD_DECOMP}, f, indent=2)
    print(f"Saved reward_components.json to {RESULTS_PATH / 'reward_components.json'}")


    # ===========================================================================
    # Plotting
    # ===========================================================================

    _start_plotting = time.perf_counter()
    import seaborn as sns
    import matplotlib.pyplot as plt

    _REWARD_KEY_CANDIDATES = ["reward", "rewards", "mean_reward", "train/reward"]


    def logs_to_df(results, condition, log_key="log_history"):
        rows = []
        reward_key = None
        for r in results:
            log_hist = r.get(log_key)
            if not log_hist:
                continue
            for entry in log_hist:
                if reward_key is None:
                    for k in _REWARD_KEY_CANDIDATES:
                        if k in entry:
                            reward_key = k
                            print(f"[logs_to_df] reward key detected: '{k}'")
                            break
                if reward_key and reward_key in entry and "step" in entry:
                    rows.append({
                        "step":      entry["step"],
                        "reward":    entry[reward_key],
                        "seed":      r["seed"],
                        "condition": condition,
                    })
        return pd.DataFrame(rows)


    # Reward curves: No Dual = primal-only; Dual (combined) = primal+dual scored jointly
    df_primal_rewards = pd.concat([
        logs_to_df(results_no_dual, "No Dual",         log_key="log_history"),
        logs_to_df(results_dual,    "Dual (combined)", log_key="log_history"),
    ], ignore_index=True)


    # Post-hoc normalization for plotting only; the rewards GRPO consumes are
    # un-normalized. Ceilings are per-example maxima broken out as
    # (format + mention) + (weighted answer) + (length_bonus) [+ dual]. "Dual
    # (combined)" uses the *expected* class weight under the 50/50 upsampled label
    # distribution rather than the worst-case label==1 weight, so a perfectly
    # trained run plateaus near 1.0 in both conditions.
    _EXPECTED_CLASS_W = 0.5 * 1.0 + 0.5 * CLASS_WEIGHT_YES                                 # balanced upsampling -> E[w]
    _PRIMAL_CEILING   = 2.0 + 2.0 + LENGTH_WEIGHT                                          # full-credit primal (no class weight)
    _DUAL_CEILING     = 4.0 + LENGTH_WEIGHT                                                # full-credit dual
    _COMBINED_CEILING = 2.0 + 2.0 * _EXPECTED_CLASS_W + LENGTH_WEIGHT + _DUAL_CEILING      # expected-w primal+dual
    print(f"[plot-norm] primal ceiling = {_PRIMAL_CEILING:.2f},  "
        f"combined ceiling = {_COMBINED_CEILING:.2f}  (E[class_w]={_EXPECTED_CLASS_W:.2f})")

    if not df_primal_rewards.empty:
        df_primal_rewards["reward_raw"] = df_primal_rewards["reward"]
        _denom = df_primal_rewards["condition"].map({
            "No Dual":         _PRIMAL_CEILING,
            "Dual (combined)": _COMBINED_CEILING,
        })
        df_primal_rewards["reward"] = df_primal_rewards["reward_raw"] / _denom


    # Held-out metric dataframes
    _PRIMAL_METRICS = ["accuracy", "precision", "recall", "f1"]
    _PRIMAL_LABELS  = {"accuracy": "Accuracy", "precision": "Precision",
                    "recall": "Recall", "f1": "F1"}

    df_primal_metrics = pd.DataFrame(
        [{"condition": cond, "seed": r["seed"], "metric": m,
        "value": r["primal_metrics"][m]}
        for cond, results in [("No Dual", results_no_dual), ("Dual", results_dual)]
        for r in results for m in _PRIMAL_METRICS]
    )
    df_primal_metrics["Metric"] = df_primal_metrics["metric"].map(_PRIMAL_LABELS)

    df_dual_metrics = pd.DataFrame(
        [{"condition": cond, "seed": r["seed"],
        "value": r["dual_metrics"]["accuracy"]}
        for cond, results in [("No Dual", results_no_dual), ("Dual", results_dual)]
        for r in results]
    )

    df_parse_rate = pd.DataFrame(
        [{"task": "Primal", "condition": cond, "seed": r["seed"],
        "value": r["primal_metrics"]["parse_rate"]}
        for cond, results in [("No Dual", results_no_dual), ("Dual", results_dual)]
        for r in results]
        +
        [{"task": "Dual",   "condition": cond, "seed": r["seed"],
        "value": r["dual_metrics"]["parse_rate"]}
        for cond, results in [("No Dual", results_no_dual), ("Dual", results_dual)]
        for r in results]
    )

    print("\nPrimal metrics summary:")
    print(df_primal_metrics.groupby(["condition", "metric"])["value"].describe().round(3))
    print("\nDual accuracy summary:")
    print(df_dual_metrics.groupby("condition")["value"].describe().round(3))
    print("\nParse-rate summary:")
    print(df_parse_rate.groupby(["task", "condition"])["value"].describe().round(3))

    print("\nGenerating plots...")
    sns.set_theme(style="whitegrid", palette="Set2")

    # Fixed palette so "No Dual" and "Dual"-flavored conditions get the same colors
    # across all five plots (Set2[0] for No Dual, Set2[1] for any Dual variant).
    _SET2 = sns.color_palette("Set2")
    CONDITION_PALETTE = {
        "No Dual":         _SET2[0],
        "Dual":            _SET2[1],
        "Dual (combined)": _SET2[1],
    }

    # --- Plot 1: reward curves (No Dual primal-only vs Dual combined primal+dual) ---
    fig, ax = plt.subplots(figsize=(8, 4))
    if not df_primal_rewards.empty:
        sns.lineplot(data=df_primal_rewards, x="step", y="reward",
                    hue="condition", palette=CONDITION_PALETTE,
                    errorbar="sd", ax=ax)
    ax.set_title("Training Reward (primal + dual combined for Dual condition)")
    ax.set_xlabel("Training Step"); ax.set_ylabel("Mean Reward (normalized)")
    fig.suptitle(f"Training Reward (mean $\\pm$ 1 SD, n={N_RUNS} seeds; normalized post-hoc)")
    fig.tight_layout()
    fig.savefig(RESULTS_PATH / "plot_reward_curves.pdf", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: plot_reward_curves.pdf")

    # --- Plot 2: primal held-out classification metrics, Dual vs No Dual ---
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=df_primal_metrics, x="Metric", y="value",
                hue="condition", palette=CONDITION_PALETTE,
                errorbar="sd", capsize=0.10, ax=ax)
    ax.set_title(f"Primal Held-out Metrics ({N_RUNS} seeds, mean $\\pm$ 1 SD)")
    ax.set_ylabel("Score"); ax.set_ylim(0, 1); ax.legend(title="Condition")
    fig.tight_layout()
    fig.savefig(RESULTS_PATH / "plot_metrics_primal.pdf", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: plot_metrics_primal.pdf")

    # --- Plot 3: dual held-out accuracy, Dual vs No Dual ---
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.barplot(data=df_dual_metrics, x="condition", y="value",
                hue="condition", palette=CONDITION_PALETTE,
                errorbar="sd", capsize=0.10, ax=ax, legend=False)
    ax.set_title(f"Dual Held-out Accuracy ({N_RUNS} seeds, mean $\\pm$ 1 SD)")
    ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(RESULTS_PATH / "plot_metrics_dual.pdf", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: plot_metrics_dual.pdf")

    # --- Plot 4: parse_rate across tasks and conditions ---
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=df_parse_rate, x="task", y="value",
                hue="condition", palette=CONDITION_PALETTE,
                errorbar="sd", capsize=0.10, ax=ax)
    ax.set_title(f"Parse Rate ({N_RUNS} seeds, mean $\\pm$ 1 SD)")
    ax.set_ylabel("Fraction parseable"); ax.set_ylim(0, 1)
    ax.legend(title="Condition")
    fig.tight_layout()
    fig.savefig(RESULTS_PATH / "plot_parse_rate.pdf", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: plot_parse_rate.pdf")

    # --- Plot 5: reward distribution, final 20% of training steps ---
    fig, ax = plt.subplots(figsize=(6, 4))
    if not df_primal_rewards.empty:
        mx = df_primal_rewards["step"].max()
        sns.boxplot(data=df_primal_rewards[df_primal_rewards["step"] >= mx * 0.8],
                    x="condition", y="reward",
                    hue="condition", palette=CONDITION_PALETTE,
                    ax=ax, legend=False)
    ax.set_title("Final 20% reward (normalized)")
    ax.set_ylabel("Reward (normalized)")
    fig.tight_layout()
    fig.savefig(RESULTS_PATH / "plot_reward_distribution.pdf",
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: plot_reward_distribution.pdf")

    # --- Plot 6: reward decomposition over training (mean +/- std) ---
    # Independent, readable PDFs under RESULTS_PATH/reward_decomposition/:
    #   shared_<comp>.pdf     - No Dual | Dual side-by-side, for the 4 shared comps
    #   <branch>_<comp>.pdf   - one plot per remaining branch-specific component
    #   overview_<branch>.pdf - total reward curve + all that branch's components
    DECOMP_DIR = RESULTS_PATH / "reward_decomposition"
    DECOMP_DIR.mkdir(parents=True, exist_ok=True)
    _BRANCH_COLOR = {"No Dual": _SET2[0], "Dual": _SET2[1]}
    _BRANCH_SLUG  = {"No Dual": "nodual", "Dual": "dual"}
    _decomp_df = {c: (pd.DataFrame(_REWARD_DECOMP.get(c, [])) if _REWARD_DECOMP.get(c)
                      else pd.DataFrame()) for c in ("No Dual", "Dual")}

    def _draw(ax, cond, aspect, color, label, lw=1.5, zorder=2):
        """Plot one component's mean +/- std curve for a branch; True if drawn."""
        df = _decomp_df.get(cond)
        if df is None or df.empty or aspect not in df.columns:
            return False
        m = df[aspect].to_numpy(dtype=float)
        if np.all(np.isnan(m)):
            return False
        x = df["step"].to_numpy()
        s = (df[f"{aspect}_std"].to_numpy(dtype=float)
             if f"{aspect}_std" in df.columns else np.zeros_like(m))
        ax.plot(x, m, color=color, label=label, lw=lw, zorder=zorder)
        ax.fill_between(x, m - s, m + s, color=color, alpha=0.18, zorder=zorder - 1)
        return True

    # Diagnostic (non-reward) columns: kept out of the reward-component overview
    # so the order-~1 reward axis is not flattened by the order-~100 think-token
    # series. They have their own dedicated diagnostics plots below.
    _DIAG_COLS = {"primal_think_tokens", "dual_think_tokens", "primal_frac_yes",
                  "dual_ans_t10", "dual_ans_t05", "dual_ans_t02", "dual_ans_t00"}

    def _comp_cols(cond):
        df = _decomp_df.get(cond)
        if df is None or df.empty:
            return []
        return [c for c in df.columns
                if c != "step" and not c.endswith("_std") and c not in _DIAG_COLS]

    _SHARED = ["format", "mention", "answer", "length_bonus"]
    # Stable display order for the per-branch remaining + overview plots.
    _REST_ORDER = ["total", "primal_total", "dual_total",
                   "dual_format", "dual_mention", "dual_answer", "dual_length"]

    # 1) Shared components: one PDF each, No Dual | Dual side-by-side panels.
    for comp in _SHARED:
        fig, (axL, axR) = plt.subplots(1, 2, sharey=True, figsize=(11, 4))
        for ax, cond in ((axL, "No Dual"), (axR, "Dual")):
            drew = _draw(ax, cond, comp, _BRANCH_COLOR[cond], cond)
            ax.set_title(f"{cond}" + ("" if drew else " (n/a)"))
            ax.set_xlabel("Training step")
        axL.set_ylabel("mean $\\pm$ std")
        fig.suptitle(f"Reward component: {comp} (shared)")
        fig.tight_layout()
        fig.savefig(DECOMP_DIR / f"shared_{comp}.pdf", dpi=150, bbox_inches="tight")
        plt.close()
    print(f"Saved: {len(_SHARED)} shared_*.pdf to {DECOMP_DIR}")

    # 2) Remaining branch-specific components: one individual PDF per (branch, comp).
    _n_rest = 0
    for cond in ("No Dual", "Dual"):
        remaining = [c for c in _REST_ORDER if c in _comp_cols(cond)]
        for comp in remaining:
            fig, ax = plt.subplots(figsize=(7, 4))
            drew = _draw(ax, cond, comp, _BRANCH_COLOR[cond], comp)
            if not drew:
                plt.close(); continue
            ax.set_title(f"{cond} - {comp} (mean $\\pm$ std)")
            ax.set_xlabel("Training step"); ax.set_ylabel("Component value")
            fig.tight_layout()
            fig.savefig(DECOMP_DIR / f"{_BRANCH_SLUG[cond]}_{comp}.pdf",
                        dpi=150, bbox_inches="tight")
            plt.close(); _n_rest += 1
    print(f"Saved: {_n_rest} per-branch component PDFs to {DECOMP_DIR}")

    # 3) Overview per branch: total reward curve (emphasized) + all components.
    for cond in ("No Dual", "Dual"):
        cols = _comp_cols(cond)
        if not cols:
            continue
        others = [c for c in cols if c != "total"]
        fig, ax = plt.subplots(figsize=(9, 5))
        palette = sns.color_palette("husl", max(len(others), 1))
        for color, comp in zip(palette, others):
            _draw(ax, cond, comp, color, comp, lw=1.3)
        # Actual reward learning curve on top, emphasized.
        _draw(ax, cond, "total", "black", "total (reward)", lw=2.6, zorder=5)
        ax.set_title(f"{cond}: reward learning curve + components (mean $\\pm$ std)")
        ax.set_xlabel("Training step"); ax.set_ylabel("Value")
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(DECOMP_DIR / f"overview_{_BRANCH_SLUG[cond]}.pdf",
                    dpi=150, bbox_inches="tight")
        plt.close()
    print(f"Saved: overview_nodual.pdf, overview_dual.pdf to {DECOMP_DIR}")

    # --- Diagnostics: think-length, dual_answer tiers, primal-yes vs dual_answer ---
    # Observability-only views motivated by the dual-length investigation
    # (.insights/dual_length_and_parsing_bug.md): test negative transfer onto think
    # length, decompose the declining dual_answer, and check its coupling to the
    # primal yes/no balance ("always no" collapse).
    DIAG_DIR = RESULTS_PATH / "diagnostics"
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    _dual_df   = _decomp_df.get("Dual", pd.DataFrame())
    _nodual_df = _decomp_df.get("No Dual", pd.DataFrame())

    def _series(df, col):
        """(steps, mean, std) for a column, dropping NaN means; None if absent/empty."""
        if df is None or df.empty or col not in df.columns:
            return None
        m = df[col].to_numpy(dtype=float)
        mask = ~np.isnan(m)
        if not mask.any():
            return None
        x = df["step"].to_numpy()[mask]
        s = (df[f"{col}_std"].to_numpy(dtype=float)[mask]
             if f"{col}_std" in df.columns else np.zeros(int(mask.sum())))
        return x, m[mask], s

    # 1) Think-token length over training vs targets (negative-transfer test).
    fig, ax = plt.subplots(figsize=(8, 4.5))
    _drew_any = False
    for _df, _col, _color, _label in (
        (_dual_df,   "dual_think_tokens",   _SET2[1], "Dual run - dual think"),
        (_dual_df,   "primal_think_tokens", _SET2[2], "Dual run - primal think"),
        (_nodual_df, "primal_think_tokens", _SET2[0], "No-Dual - primal think"),
    ):
        _ser = _series(_df, _col)
        if _ser is None:
            continue
        _x, _m, _s = _ser
        ax.plot(_x, _m, color=_color, label=_label, lw=1.8)
        ax.fill_between(_x, _m - _s, _m + _s, color=_color, alpha=0.15)
        _drew_any = True
    ax.axhline(THINK_TARGET_TOKENS_PRIMAL, ls="--", color="grey", lw=1,
               label=f"primal target ({THINK_TARGET_TOKENS_PRIMAL})")
    ax.axhline(THINK_TARGET_TOKENS_DUAL, ls=":", color="black", lw=1,
               label=f"dual target ({THINK_TARGET_TOKENS_DUAL})")
    ax.set_title("Think-token length over training (mean $\\pm$ std)")
    ax.set_xlabel("Training step"); ax.set_ylabel("Think tokens")
    if _drew_any:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DIAG_DIR / "diag_think_tokens.pdf", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: diagnostics/diag_think_tokens.pdf")

    # 2) dual_answer tier composition over training (decline decomposition).
    _tier_cols = ["dual_ans_t10", "dual_ans_t05", "dual_ans_t02", "dual_ans_t00"]
    if (not _dual_df.empty and all(c in _dual_df.columns for c in _tier_cols)
            and not _dual_df[_tier_cols].isna().all().all()):
        _d = _dual_df.dropna(subset=_tier_cols)
        if not _d.empty:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            _x = _d["step"].to_numpy()
            _bands = [_d[c].to_numpy(dtype=float) for c in _tier_cols]
            ax.stackplot(_x, *_bands,
                         labels=["1.0 (in <answer>)", "0.5 (after </think>)",
                                 "0.2 (mentioned)", "0.0 (absent)"],
                         colors=[_SET2[1], _SET2[2], _SET2[5], "lightgrey"], alpha=0.85)
            ax.set_title("dual_answer tier composition over training")
            ax.set_xlabel("Training step"); ax.set_ylabel("Fraction of batch")
            ax.set_ylim(0, 1); ax.margins(x=0)
            ax.legend(fontsize=8, loc="upper right")
            fig.tight_layout()
            fig.savefig(DIAG_DIR / "diag_dual_answer_tiers.pdf", dpi=150, bbox_inches="tight")
            plt.close()
            print("Saved: diagnostics/diag_dual_answer_tiers.pdf")

    # 3) Primal yes-fraction vs dual_answer mean (mode-collapse coupling).
    _sy_d = _series(_dual_df, "primal_frac_yes")
    _sa   = _series(_dual_df, "dual_answer")
    if _sy_d is not None and _sa is not None:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        _x, _m, _ = _sy_d
        ax.plot(_x, _m, color=_SET2[1], lw=1.8, label="Dual run - primal frac 'yes'")
        _sy_n = _series(_nodual_df, "primal_frac_yes")
        if _sy_n is not None:
            _xn, _mn, _ = _sy_n
            ax.plot(_xn, _mn, color=_SET2[0], lw=1.5, ls="--", label="No-Dual - primal frac 'yes'")
        ax.axhline(0.5, ls=":", color="grey", lw=1)
        ax.set_xlabel("Training step"); ax.set_ylabel("Primal fraction 'yes'")
        ax.set_ylim(0, 1)
        ax2 = ax.twinx()
        _xa, _ma, _sa_s = _sa
        ax2.plot(_xa, _ma, color="black", lw=2.2, label="Dual run - dual_answer (mean)")
        ax2.fill_between(_xa, _ma - _sa_s, _ma + _sa_s, color="black", alpha=0.10)
        ax2.set_ylabel("dual_answer (mean)")
        _h1, _l1 = ax.get_legend_handles_labels()
        _h2, _l2 = ax2.get_legend_handles_labels()
        ax.legend(_h1 + _h2, _l1 + _l2, fontsize=8, loc="best")
        ax.set_title("Primal yes-rate vs dual_answer (collapse coupling)")
        fig.tight_layout()
        fig.savefig(DIAG_DIR / "diag_primal_yes_vs_dual_answer.pdf", dpi=150, bbox_inches="tight")
        plt.close()
        print("Saved: diagnostics/diag_primal_yes_vs_dual_answer.pdf")

    print(f"\nAll plots exported to {RESULTS_PATH}")
    print("  plot_reward_curves.pdf       - combined reward curve (Dual = primal+dual, No Dual = primal only)")
    print("  plot_metrics_primal.pdf      - primal P/R/F1/Acc, Dual vs No Dual")
    print("  plot_metrics_dual.pdf        - dual identification accuracy, Dual vs No Dual")
    print("  plot_parse_rate.pdf          - parse_rate per task × condition")
    print("  plot_reward_distribution.pdf - reward distribution in final 20% of steps")
    print("  reward_decomposition/        - per-component reward curves (mean +/- std):")
    print("      shared_<comp>.pdf        - No Dual | Dual side-by-side (format/mention/answer/length_bonus)")
    print("      <branch>_<comp>.pdf      - individual branch-specific components")
    print("      overview_<branch>.pdf    - total reward curve + all components per branch")
    print("  diagnostics/                 - dual-investigation diagnostics:")
    print("      diag_think_tokens.pdf            - think length vs targets (negative-transfer test)")
    print("      diag_dual_answer_tiers.pdf       - dual_answer tier composition over training")
    print("      diag_primal_yes_vs_dual_answer.pdf - primal yes-rate vs dual_answer (collapse coupling)")
    _section_end("Plotting", _start_plotting)


    # ---------------------------------------------------------------------------
    # Timing recap
    # ---------------------------------------------------------------------------
    _total = time.perf_counter() - _SCRIPT_START
    print("\n" + "=" * 60)
    print("Timing Summary")
    print("=" * 60)
    _name_w = max(len(n) for n, _ in _SECTION_TIMES)
    for name, secs in _SECTION_TIMES:
        pct = 100.0 * secs / _total if _total else 0.0
        print(f"  {name:<{_name_w}}  : {secs:>8.1f}s ({pct:5.1f}%)")
    print("-" * 60)
    print(f"  {'TOTAL':<{_name_w}}  : {_total:>8.1f}s ({_total/60:.1f} min)")
    print("=" * 60)

    # Persist section timings for cross-config (e.g. parser ablation) comparison.
    timing_payload = {
        "parser":   args.parser,
        "sections": {name: secs for name, secs in _SECTION_TIMES},
        "total":    _total,
    }
    with open(RESULTS_PATH / "timing.json", "w") as f:
        json.dump(timing_payload, f, indent=2)
    print(f"Saved timing.json to {RESULTS_PATH / 'timing.json'}")
