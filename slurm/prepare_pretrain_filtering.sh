#!/bin/bash
#SBATCH --job-name=filter_prep
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --time=06:00:00
#SBATCH --output=logs/filter_prep_%j.out

set -euo pipefail

cd ~/compute-optimal-llm
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/aboujaou/nanochat

# Prepare original datasets
cat > configs/data/pretrain_filter_sources.json <<'JSON'
{
  "pretrain": {
    "finemath_8": {
      "registry": "finemath",
      "num_shards": 8
    },
    "codeparrot_10": {
      "registry": "codeparrot",
      "num_shards": 10
    }
  }
}
JSON

python -u -m scripts.prepare_data \
    --config configs/data/pretrain_filter_sources.json \
    --num-workers 4 \
    2>&1 | tee logs/prepare_pretrain_sources.log

# Prepare quality-filtered CodeParrot
cat > configs/data/codeparrot_quality.json <<'JSON'
{
  "pretrain": {
    "codeparrot_quality": {
      "registry": "codeparrot",
      "num_shards": 10,
      "filter": "pretrain_filters:quality_code"
    }
  }
}
JSON

python -u -m scripts.prepare_data \
    --config configs/data/codeparrot_quality.json \
    --num-workers 4 \
    2>&1 | tee logs/prepare_codeparrot_quality.log

# Calculate the random control's retention probability
python - <<'PY'
import json
import os

root = os.environ["NANOCHAT_BASE_DIR"]

def manifest(name):
    with open(f"{root}/data/{name}/manifest.json") as f:
        return json.load(f)

original = manifest("codeparrot_10")
quality = manifest("codeparrot_quality")

fraction = min(
    1.0,
    (quality["counts"]["train"] + quality["counts"]["val"])
    / original["counts"]["train"]
)

print("Random selection fraction:", fraction)

with open("configs/data/codeparrot_random_fraction.json", "w") as f:
    json.dump({"fraction": fraction}, f, indent=2)
PY

# Prepare randomly selected CodeParrot
cat > configs/data/codeparrot_random.json <<'JSON'
{
  "pretrain": {
    "codeparrot_random": {
      "registry": "codeparrot",
      "num_shards": 10,
      "filter": "pretrain_filters:random_code"
    }
  }
}
JSON

python -u -m scripts.prepare_data \
    --config configs/data/codeparrot_random.json \
    --num-workers 4 \
    2>&1 | tee logs/prepare_codeparrot_random.log

# Print dataset statistics
python - <<'PY'
import json
import os

root = os.environ["NANOCHAT_BASE_DIR"]

for name in [
    "codeparrot_10",
    "codeparrot_quality",
    "codeparrot_random"
]:
    with open(f"{root}/data/{name}/manifest.json") as f:
        m = json.load(f)

    print(name, m["counts"])
    print("Training characters:", m["train_chars"])
PY

echo "DATA PREPARATION COMPLETED"
