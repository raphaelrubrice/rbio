"""Model-answer parsing for rbio: the regex extractors plus a pluggable parser
strategy (regex or xFinder) used by training, eval, and the parsing diagnostic.

Two answers are ever extracted from a completion:
  - primal: a yes/no  -> parse_binary / Parser.primal_batch
  - dual:   a gene pick from a candidate list -> parse_candidate / Parser.dual_batch
"""

import re
import time
from typing import List, Optional


# ---------------------------------------------------------------------------
# Regex extractors
# ---------------------------------------------------------------------------

def parse_binary(completion: str) -> Optional[bool]:
    """yes -> True, no -> False, unparseable/ambiguous -> None."""
    answer_match = re.search(r"<answer>(.*?)</answer>", completion, re.DOTALL | re.IGNORECASE)
    if answer_match:
        answer_text = answer_match.group(1).strip().lower()
        if "yes" in answer_text:
            return True
        if "no" in answer_text:
            return False
    text = completion.lower()
    if "yes" in text and "no" not in text:
        return True
    if "no" in text and "yes" not in text:
        return False
    return None


def _in_answer_tag(text_upper: str) -> Optional[str]:
    m = re.search(r"<ANSWER>(.*?)</ANSWER>", text_upper, re.DOTALL)
    return m.group(1) if m else None


def _after_last_think(text_upper: str) -> Optional[str]:
    idx = text_upper.rfind("</THINK>")
    return text_upper[idx + len("</THINK>"):] if idx != -1 else None


def parse_candidate(completion: str, candidates: List[str]) -> Optional[str]:
    """Which candidate gene was picked (upper-cased), or None if absent/ambiguous.

    Search priority: <answer> block, then after the last </think>, then the whole
    text. At each tier: 1 hit wins; >1 is ambiguous (None); 0 falls through.
    """
    cands_u = [c.upper() for c in candidates]
    text_u = completion.upper()
    for window in (_in_answer_tag(text_u), _after_last_think(text_u), text_u):
        if window is None:
            continue
        hits = [c for c in cands_u if c in window]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            return None
    return None


# ---------------------------------------------------------------------------
# Parser strategies
# ---------------------------------------------------------------------------

class RegexParser:
    name = "regex"

    def primal_batch(self, completions: List[str],
                     questions: Optional[List[str]] = None) -> List[Optional[bool]]:
        return [parse_binary(c) for c in completions]

    def dual_batch(self, completions: List[str], candidates_list: List[List[str]],
                   questions: Optional[List[str]] = None) -> List[Optional[str]]:
        return [parse_candidate(c, cands) for c, cands in zip(completions, candidates_list)]


# Official xFinder-qwen1505 prompt (src/xfinder/modules/answer_extractor.py).
_XF_INSTRUCTION = """I will provide you with a question, output sentences along with an answer range. The output sentences are the response of the question provided. The answer range could either describe the type of answer expected or list all possible valid answers. Using the information provided, you must accurately and precisely determine and extract the intended key answer from the output sentences. Please don't have your subjective thoughts about the question.
First, you need to determine whether the content of the output sentences is relevant to the given question. If the entire output sentences are unrelated to the question (meaning the output sentences are not addressing the question), then output [No valid answer].
Otherwise, ignore the parts of the output sentences that have no relevance to the question and then extract the key answer that matches the answer range.
Below are some special cases you need to be aware of:
    (1) If the output sentences present multiple different answers, carefully determine if the later provided answer is a correction or modification of a previous one. If so, extract this corrected or modified answer as the final response. Conversely, if the output sentences fluctuate between multiple answers without a clear final answer, you should output [No valid answer].
    (2) If the answer range is a list and the key answer in the output sentences is not explicitly listed among the candidate options in the answer range, also output [No valid answer].

"""
_XF_SYSTEM = ("You are a help assistant tasked with extracting the precise key answer from "
              "given output sentences.")
_XF_TEMPLATE = "<|System|>:{system}\n<|User|>:{input}\n<|Bot|>:"
_XF_STOP = ["<|endoftext|>", "<|im_end|>", "<eoa>", "<||>", "<end_of_turn>", "<|eot_id|>"]


class XFinderParser:
    """Loads xFinder once and extracts answers in left-padded, length-sorted
    batches so a per-completion LLM call does not idle the GPU."""

    name = "xfinder"

    def __init__(self, model: str, device: str = "auto",
                 batch_size: int = 64, max_new_tokens: int = 12):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False,
                                                       trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        attn = "sdpa"
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
            attn = "flash_attention_2"
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model, torch_dtype="auto",
                device_map="auto" if device == "auto" else None,
                attn_implementation=attn, trust_remote_code=True)
        except (ValueError, ImportError):
            self.model = AutoModelForCausalLM.from_pretrained(
                model, torch_dtype="auto",
                device_map="auto" if device == "auto" else None,
                trust_remote_code=True)
        if device != "auto":
            self.model = self.model.to(device)
        self.model.eval()
        self.load_seconds = time.perf_counter() - t0
        print(f"xFinder loaded in {self.load_seconds:.1f}s (device={self.model.device}, "
              f"batch={self.batch_size})")

    def _prompt(self, question: str, completion: str, answer_range: List[str]) -> str:
        query = (f'Question: """{question}"""\n\n'
                 f'Output sentences: """{completion}"""\n\n'
                 f'Answer range: {answer_range}\n\n'
                 f'Key extracted answer: ')
        return _XF_TEMPLATE.format(system=_XF_INSTRUCTION + _XF_SYSTEM, input=query)

    def _extract(self, questions: List[str], completions: List[str],
                 ranges: List[List[str]]) -> List[str]:
        prompts = [self._prompt(q, c, r) for q, c, r in zip(questions, completions, ranges)]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        results: List[Optional[str]] = [None] * len(prompts)
        for b in range(0, len(order), self.batch_size):
            idx = order[b:b + self.batch_size]
            enc = self.tokenizer([prompts[i] for i in idx], return_tensors="pt",
                                 padding=True, truncation=True).to(self.model.device)
            with self.torch.inference_mode():
                out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens,
                                          do_sample=False,
                                          pad_token_id=self.tokenizer.pad_token_id)
            gen = out[:, enc["input_ids"].shape[1]:]
            for j, i in enumerate(idx):
                text = self.tokenizer.decode(gen[j], skip_special_tokens=True)
                for s in _XF_STOP:
                    text = text.split(s)[0]
                results[i] = text.strip()
        return results

    def primal_batch(self, completions: List[str],
                     questions: List[str]) -> List[Optional[bool]]:
        raws = self._extract(questions, completions, [["yes", "no"]] * len(completions))
        out = []
        for r in raws:
            rl = r.strip().lower()
            out.append(True if rl == "yes" else False if rl == "no" else None)
        return out

    def dual_batch(self, completions: List[str], candidates_list: List[List[str]],
                   questions: List[str]) -> List[Optional[str]]:
        raws = self._extract(questions, completions, candidates_list)
        out = []
        for raw, cands in zip(raws, candidates_list):
            ru = raw.strip().upper()
            match = next((c.upper() for c in cands if c.upper() == ru), None)
            out.append(match)
        return out


def build_parser(name: str = "xfinder", *, model: str = "IAAR-Shanghai/xFinder-qwen1505",
                 device: str = "auto", batch_size: int = 64,
                 max_new_tokens: int = 12):
    """Return the requested parser strategy. 'regex' loads nothing."""
    if name == "regex":
        return RegexParser()
    if name == "xfinder":
        return XFinderParser(model, device=device, batch_size=batch_size,
                             max_new_tokens=max_new_tokens)
    raise ValueError(f"Unknown parser: {name!r} (expected 'regex' or 'xfinder')")
