# FineWeb ablation: language-confidence filtering versus random downsampling.
import hashlib
import os

from pathlib import Path
from functools import lru_cache

import pyarrow.parquet as pq


def document_hash(text):
    normalized = " ".join(text.split())
    return hashlib.sha1(normalized.encode()).hexdigest()


@lru_cache(maxsize=1)
def reserved_documents():
    path = (
        Path(os.environ["NANOCHAT_BASE_DIR"])
        / "data/fineweb/val"
    )

    hashes = set()

    for file in sorted(path.glob("*.parquet")):
        for batch in pq.ParquetFile(file).iter_batches(
            columns=["text"]
        ):
            for text in batch.column(0).to_pylist():
                hashes.add(document_hash(text))

    assert hashes, "FineWeb validation set missing"

    return hashes


def high_language_score(document, record):
    if document_hash(document) in reserved_documents():
        return False

    # Keep documents whose English language-confidence score is at least 0.95.
    score = record.get("language_score")

    return score is not None and score >= 0.95


def random_fineweb(document, record):
    if document_hash(document) in reserved_documents():
        return False

    digest = hashlib.sha256(
        ("fineweb-control-v1:" + document_hash(document)).encode()
    ).digest()

    value = int.from_bytes(digest[:8], "big") / 2**64

    # Random retention rate chosen to approximately match retained token volume.
    return value < 0.5229
