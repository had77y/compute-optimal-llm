import ast
import json
import os
import re
from collections import Counter
from pathlib import Path

path = Path(os.environ["NANOCHAT_BASE_DIR"])
path = path / "data/sft/tinygsm_100k/train.jsonl"

stats = Counter()
examples = []

common = {0, 1, 2, 10, 12, 24, 60, 100, 365, 1000}

def numbers(text):
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return {
        float(x)
        for x in re.findall(r"\d+(?:\.\d+)?", text)
    }

with path.open() as f:
    for line in f:
        doc = json.loads(line)
        question = doc["messages"][0]["content"]
        answer = doc["messages"][1]["content"]

        stats["total"] += 1

        match = re.search(
            r"```python\s*(.*?)```", answer, re.DOTALL
        )

        if not match:
            stats["missing_code_block"] += 1
            continue

        try:
            tree = ast.parse(match.group(1))
        except SyntaxError:
            stats["invalid_syntax"] += 1
            continue

        funcs = [
            n for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "solution"
        ]

        if not funcs:
            stats["missing_solution"] += 1
            continue

        if not any(
            isinstance(n, ast.Return)
            for n in ast.walk(funcs[0])
        ):
            stats["missing_return"] += 1
            continue

        stats["structurally_valid"] += 1

        q_nums = numbers(question)
        allowed = q_nums | common | {x / 100 for x in q_nums}

        c_nums = {
            float(n.value)
            for n in ast.walk(tree)
            if isinstance(n, ast.Constant)
            and type(n.value) in (int, float)
        }

        unsupported = c_nums - allowed

        if unsupported:
            stats["unsupported_constants"] += 1

            if len(examples) < 5:
                examples.append({
                    "question": question,
                    "code": match.group(1),
                    "unsupported": sorted(unsupported)
                })
        else:
            stats["grounded_constants"] += 1

print("\n===== DATASET STATISTICS =====")

for key, count in stats.items():
    print(f"{key:28s}: {count:7d} ({100*count/stats['total']:.2f}%)")

print("\n===== FLAGGED EXAMPLES =====")

for example in examples:
    print(json.dumps(example, indent=2))
