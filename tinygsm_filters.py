# TinyGSM SFT filtering based on Python structure and numerical grounding.
import ast
import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path

# Allow common numerical constants used in conversions and calculations.
COMMON = {
    0, 1, 2, 4, 7, 10, 12, 24, 30, 31,
    52, 60, 100, 365, 1000, 3600
}

WORDS = {
    "zero": 0, "one": 1, "two": 2,
    "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "once": 1, "twice": 2,
    "half": 0.5, "quarter": 0.25
}

def normalize(x):
    return round(float(x), 8)

# Extract numerical values justified by the question using heuristic rules.
def grounded_numbers(question):
    q = question.lower()
    q = re.sub(r"(?<=\d),(?=\d{3}\b)", "", q)

    allowed = set(COMMON)

    allowed.update(
        float(x)
        for x in re.findall(r"\d+(?:\.\d+)?", q)
    )

    for word, value in WORDS.items():
        if re.search(r"\b" + word + r"\b", q):
            allowed.add(value)

    # Percentages and complementary percentages.
    for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", q):
        p = float(x)
        allowed.update([p / 100, 1 - p / 100, 100 - p])

    # Written numerical scales.
    scales = {
        "thousand": 1000,
        "million": 1000000,
        "billion": 1000000000
    }

    for x, unit in re.findall(
        r"(\d+(?:\.\d+)?)\s+(thousand|million|billion)",
        q
    ):
        allowed.add(float(x) * scales[unit])

    # Common currency denominations.
    if any(w in q for w in ["nickel", "dime", "quarter", "cent"]):
        allowed.update([0.01, 0.05, 0.10, 0.25, 5, 10, 25])

    return {normalize(x) for x in allowed}

# Require a parseable solution() function with a non-empty return.
def quality(doc):
    question = doc["messages"][0]["content"]
    answer = doc["messages"][1]["content"]

    match = re.search(
        r"```python\s*(.*?)```", answer, re.DOTALL
    )

    if not match:
        return False

    try:
        tree = ast.parse(match.group(1))
    except SyntaxError:
        return False

    funcs = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "solution"
    ]

    if not funcs:
        return False

    if not any(
        isinstance(n, ast.Return) and n.value is not None
        for n in ast.walk(funcs[0])
    ):
        return False

    # Check numerical literals in the code; this is not a proof of answer correctness.
    constants = {
        normalize(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant)
        and type(n.value) in (int, float)
    }

    return constants.issubset(grounded_numbers(question))

def digest(doc):
    canonical = json.dumps(
        doc["messages"],
        sort_keys=True,
        ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode()).hexdigest()

@lru_cache(maxsize=1)
def selections():
    path = Path(os.environ["NANOCHAT_BASE_DIR"])
    path /= "data/sft/tinygsm_100k/train.jsonl"

    # Construct quality and size-matched random subsets of the same original dataset.
    original = []
    selected = set()

    with path.open() as f:
        for line in f:
            doc = json.loads(line)
            h = digest(doc)

            original.append(h)

            if quality(doc):
                selected.add(h)

    # Deterministic random control of identical size.
    random_order = sorted(
        original,
        key=lambda h: hashlib.sha256(
            ("tinygsm-seed-42:" + h).encode()
        ).hexdigest()
    )

    random_selected = set(random_order[:len(selected)])

    print(f"Original: {len(original)}", flush=True)
    print(f"Quality retained: {len(selected)}", flush=True)
    print(f"Random retained: {len(random_selected)}", flush=True)

    return selected, random_selected

def keep_quality(document, record):
    return digest(document) in selections()[0]

def keep_random(document, record):
    return digest(document) in selections()[1]

if __name__ == "__main__":
    selections()
