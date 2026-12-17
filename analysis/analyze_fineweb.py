import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

root = Path(os.environ["NANOCHAT_BASE_DIR"]) / "raw"

files = sorted(
    f for f in root.rglob("*.parquet")
    if "fineweb" in str(f).lower()
)

assert files, "No raw FineWeb files found"

thresholds = [0.65, 0.80, 0.90, 0.95, 0.97, 0.99]

total_docs = 0
total_tokens = 0

counts = {t: 0 for t in thresholds}
tokens = {t: 0 for t in thresholds}

for file in files:
    print("Processing:", file, flush=True)

    pf = pq.ParquetFile(file)

    for batch in pf.iter_batches(
        batch_size=8192,
        columns=["language_score", "token_count"]
    ):
        scores = np.array(
            batch.column(0).to_pylist(),
            dtype=float
        )

        lengths = np.array(
            batch.column(1).to_pylist(),
            dtype=float
        )

        total_docs += len(scores)
        total_tokens += np.nansum(lengths)

        for t in thresholds:
            mask = scores >= t
            counts[t] += int(mask.sum())
            tokens[t] += np.nansum(lengths[mask])

print("\nTotal documents:", total_docs)
print("Total source-reported tokens:", int(total_tokens))

print("\nThreshold | Documents retained | Tokens retained")

for t in thresholds:
    print(
        f"{t:.2f} | "
        f"{counts[t]:,} ({100*counts[t]/total_docs:.2f}%) | "
        f"{100*tokens[t]/total_tokens:.2f}%"
    )
