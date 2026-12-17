# CodeParrot ablation: compare structural code quality filtering with random selection.
import ast
import hashlib
import json
import os

from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as pq


def document_hash(text):
    normalized = " ".join(text.split())
    return hashlib.sha1(normalized.encode()).hexdigest()


@lru_cache(maxsize=1)
def reserved_documents():
    # Exclude documents belonging to the original held-out validation set.
    root = Path(os.environ["NANOCHAT_BASE_DIR"])
    path = root / "data/codeparrot_10/val"

    hashes = set()

    for file in sorted(path.glob("*.parquet")):
        for batch in pq.ParquetFile(file).iter_batches(
            columns=["text"]
        ):
            for text in batch.column(0).to_pylist():
                hashes.add(document_hash(text))

    assert hashes, "Original validation set missing"
    return hashes


def quality_code(document, record):
    if document_hash(document) in reserved_documents():
        return False

    # Screen document length, minimum content and repetitive lines.
    if not 100 <= len(document) <= 100000:
        return False

    lines = [
        line.strip()
        for line in document.splitlines()
        if line.strip()
    ]

    if len(lines) < 5:
        return False

    if len(set(lines)) / len(lines) < 0.5:
        return False

    # Inspect Python syntax and program structure without executing the code.
    try:
        tree = ast.parse(document)
    except (SyntaxError, ValueError, RecursionError):
        return False

    nodes = list(ast.walk(tree))

    has_structure = any(
        isinstance(n, (
            ast.FunctionDef,
            ast.AsyncFunctionDef,
            ast.ClassDef
        ))
        for n in nodes
    )

    if not has_structure:
        return False

    meaningful = sum(
        isinstance(n, (
            ast.Assign,
            ast.Return,
            ast.For,
            ast.While,
            ast.If,
            ast.Try,
            ast.Call,
            ast.Raise
        ))
        for n in nodes
    )

    return meaningful >= 3


@lru_cache(maxsize=1)
def random_fraction():
    with open("configs/data/codeparrot_random_fraction.json") as f:
        return json.load(f)["fraction"]


def random_code(document, record):
    if document_hash(document) in reserved_documents():
        return False

    # Deterministic random control with approximately matched document count.
    digest = hashlib.sha256(
        ("cs433-control-v1:" + document_hash(document)).encode()
    ).digest()

    value = int.from_bytes(digest[:8], "big") / 2**64

    return value < random_fraction()
