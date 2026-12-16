#!/bin/bash
#SBATCH --job-name=tinygsm_filter
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --time=04:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/tinygsm_filter_%A_%a.out

set -euo pipefail

cd ~/compute-optimal-llm
source .venv/bin/activate

export NANOCHAT_BASE_DIR=/scratch/aboujaou/nanochat
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1

case "$SLURM_ARRAY_TASK_ID" in
    0)
        TAG=d12_S1_tinygsm_random
        DATA=tinygsm_random_matched
        ;;
    1)
        TAG=d12_S2_tinygsm_grounded
        DATA=tinygsm_grounded
        ;;
esac

# Match the number of TinyGSM training rows.
WEIGHT=$(python - "$DATA" <<'PY'
import sys
import json
import os
from pathlib import Path

root = Path(os.environ["NANOCHAT_BASE_DIR"])
data = root / "data/sft"

def count(name):
    m = json.loads((data / name / "manifest.json").read_text())
    return m["counts"]["train"]

assert count("tinygsm_grounded") == count("tinygsm_random_matched")
print(f"{100000.001 / count(sys.argv[1]):.12f}")
PY
)

MIX="gsm8k:4,mbpp:8,${DATA}:${WEIGHT},smoltalk:0.1"

echo "Experiment: $TAG"
echo "Mixture: $MIX"

# Start from the original P0 pretrained checkpoint.
python -u -m scripts.chat_sft \
    --source base \
    --model-tag d12_P0_original \
    --model-step 2520 \
    --output-tag "$TAG" \
    --load-optimizer 1 \
    --num-iterations 65 \
    --device-batch-size 8 \
    --init-lr-frac 0.8 \
    --warmup-ratio 0.0 \
    --warmdown-ratio 0.5 \
    --final-lr-frac 0.0 \
    --mixture "$MIX" \
    --save-every -1 \
    2>&1 | tee "logs/${TAG}_sft.log"

# Ensure that the intended training length was reached.
test -f "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$TAG/model_000065.pt"

# SFT evaluation.
python -m scripts.evaluate \
    --model "sft:$TAG:65" \
    --device-type cuda \
    --output "results/${TAG}.json" \
    --save-outputs "results/${TAG}_outputs.jsonl" \
    2>&1 | tee "logs/${TAG}_eval.log"

# Identical balanced RL.
python -u -m scripts.chat_rl \
    --source sft \
    --model-tag "$TAG" \
    --model-step 65 \
    --output-tag "${TAG}_rl" \
    --math-tokens 10000000 \
    --code-tokens 10000000 \
    --save-every 100 \
    --run dummy \
    --device-type cuda \
    2>&1 | tee "logs/${TAG}_rl.log"

# Final evaluation.
python -m scripts.evaluate \
    --model "rl:${TAG}_rl" \
    --device-type cuda \
    --output "results/${TAG}_rl.json" \
    --save-outputs "results/${TAG}_rl_outputs.jsonl" \
    2>&1 | tee "logs/${TAG}_rl_eval.log"

echo "EXPERIMENT COMPLETED: $TAG"
