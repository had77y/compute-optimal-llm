"""
Why are answers wrong: wrong FORMAT or wrong CONTENT?

Generates the model's raw answers on the validation suite with the official settings (greedy, 512 tokens),
scores them exactly like evaluate.py, and puts every problem into one category:

  math:  correct | wrong_answer (gave a final '####' / 'answer is' answer, but the number is wrong)
         right_number_not_extracted (no final marker; the correct number IS in the text, but the grader took another)
         wrong_no_marker (no final marker, and the correct number is nowhere in the text)
         cut_off (hit the 512-token limit before giving a final answer) | no_number
  code:  correct | wrong_answer (code runs but gives wrong results: AssertionError)
         crash (code raises an error: NameError, TypeError, ...) | timeout
         syntax_error | wrong_function_name | no_code_block | cut_off

Formatting problems: right_number_not_extracted, cut_off, no_number,
                     no_code_block, syntax_error, wrong_function_name
Content problems:    wrong_answer, wrong_no_marker, crash, timeout

Usage (on a GPU node, from the repo root):
  python -m analysis.error_breakdown --model sft:d14_exp1_pretrain80pct
Writes results/errors_<tag>.jsonl (raw answer + category of every problem) and prints a summary table.
"""

import os
import re
import json
import argparse
from collections import Counter, defaultdict

import torch

from nanochat.common import compute_init, autodetect_device_type
from nanochat.checkpoint_manager import load_model_spec
from nanochat.inference import MeteredLM, item_seed
from tasks.eval_suite import (load_suite, extract_math_answer, math_answers_match, extract_program,
                              build_program, NUMBER_RE, CODE_TIMEOUT_SECONDS, CODE_MEMORY_BYTES)
from nanochat.execution import execute_code

MAX_TOKENS = 512 # official setting
FORMATTING = {"right_number_not_extracted", "cut_off", "no_number",
              "no_code_block", "syntax_error", "wrong_function_name"}


def classify_math(item, text, cut_off):
    pred = extract_math_answer(text)
    if math_answers_match(pred, item["answer"]):
        return "correct"
    if pred is None:
        return "cut_off" if cut_off else "no_number"
    if re.search(r"####|answer is|\\boxed\{", text, flags=re.IGNORECASE):
        return "wrong_answer" # the model committed to a final answer, and it is wrong
    if cut_off:
        return "cut_off"
    numbers_in_text = [n.replace(",", "") for n in NUMBER_RE.findall(text.replace("$", ""))]
    if any(math_answers_match(n, item["answer"]) for n in numbers_in_text):
        return "right_number_not_extracted" # no marker, and the grader took the last number instead of the right one
    return "wrong_no_marker" # no marker, and the right number is nowhere in the text


def classify_code(item, text, cut_off):
    if "```" not in text and not re.search(r"^\s*(def|import|from)\s", text, flags=re.MULTILINE):
        return "cut_off" if cut_off else "no_code_block"
    code = extract_program(text)
    try:
        compile(code, "<answer>", "exec")
    except SyntaxError:
        return "cut_off" if cut_off else "syntax_error"
    if not re.search(rf"def\s+{re.escape(item['entry_point'])}\s*\(", code):
        return "wrong_function_name"
    result = execute_code(build_program(item, code, item["test"]), timeout=CODE_TIMEOUT_SECONDS,
                          maximum_memory_bytes=CODE_MEMORY_BYTES)
    if result.success:
        return "correct"
    error = result.error or ""
    if "timed out" in error.lower():
        return "timeout"
    if error.startswith("AssertionError"):
        return "wrong_answer"
    return "crash"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="e.g. sft:d14_exp1_pretrain80pct")
    parser.add_argument("--suite", type=str, default="data/val")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    device_type = autodetect_device_type()
    _, _, _, _, device = compute_init(device_type)
    model, tokenizer, _ = load_model_spec(args.model, device, phase="eval")
    lm = MeteredLM(model, tokenizer)
    items = load_suite(args.suite)
    print(f"Generating answers for {len(items)} problems...")

    records = []
    with torch.inference_mode():
        for b in range(0, len(items), args.batch_size):
            batch = items[b:b + args.batch_size]
            lm.reset()
            prompts = [lm.render_chat(item["question"]) for item in batch]
            outs = lm.generate_many(prompts, keys=[item["id"] for item in batch], num_samples=1,
                                    max_tokens=MAX_TOKENS, temperature=0.0, top_k=50,
                                    seeds=[item_seed(item["id"]) for item in batch])
            for item, prompt, comps in zip(batch, prompts, outs):
                tokens = comps[0]
                text = lm.decode(tokens)
                cut_off = len(tokens) >= min(MAX_TOKENS, lm.max_seq_len - len(prompt))
                classify = classify_math if item["family"] == "math" else classify_code
                records.append({"id": item["id"], "subset": item["subset"], "category": classify(item, text, cut_off),
                                "reference": item.get("answer"), "question": item["question"], "raw_answer": text})
            print(f"  {len(records)}/{len(items)}")

    # Summary: one row per subset, one column per category
    by_subset = defaultdict(Counter)
    for r in records:
        by_subset[r["subset"]][r["category"]] += 1
    print("\n" + "=" * 80)
    for subset, counts in by_subset.items():
        n = sum(counts.values())
        wrong = n - counts["correct"]
        fmt = sum(c for k, c in counts.items() if k in FORMATTING)
        print(f"\n{subset} (n={n}): {counts['correct']} correct, {wrong} wrong "
              f"-> {fmt} formatting, {wrong - fmt} content")
        for category, c in counts.most_common():
            if category != "correct":
                kind = "format " if category in FORMATTING else "content"
                print(f"    [{kind}] {category:28s} {c:4d}  ({100 * c / n:.1f}% of subset)")

    tag = args.model.replace(":", "_").replace("/", "_")
    out = args.out or f"results/errors_{tag}.jsonl"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"\nWrote every raw answer + its category to {out}")


if __name__ == "__main__":
    main()
