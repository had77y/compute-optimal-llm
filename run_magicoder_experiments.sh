#!/bin/bash
#SBATCH --job-name=magicoder_sft
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --time=01:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/magicoder_%A_%a.out

set -euo pipefail

cd ~/compute-optimal-llm
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/aboujaou/nanochat

case "$SLURM_ARRAY_TASK_ID" in
    0)
        TAG=d14_sft_D1_magicoder_raw
        DATA=magicoder_raw
        ;;
    1)
        TAG=d14_sft_D2_magicoder_filtered
        DATA=magicoder_filtered
        ;;
esac

# Match the number of Magicoder examples in both mixtures.
WEIGHT=$(python - "$DATA" <<'PY'
import json
import os
import sys

root = os.environ["NANOCHAT_BASE_DIR"]

def count(name):
    with open(f"{root}/data/sft/{name}/manifest.json") as f:
        return json.load(f)["counts"]["train"]

n = min(
    10000,
    count("magicoder_raw"),
    count("magicoder_filtered")
)

assert n > 0

size = count(sys.argv[1])
print(min(1.0, (n + 0.001) / size))
PY
)

MIX="gsm8k:4,mbpp:8,tinygsm_100k:1,smoltalk:0.1,${DATA}:${WEIGHT}"

echo "Experiment: $TAG"
echo "Mixture: $MIX"

python -u -m scripts.chat_sft \
    --source base \
    --model-tag d14_exp1_pretrain80pct \
    --model-step 4015 \
    --output-tag "$TAG" \
    --load-optimizer 1 \
    --num-iterations 65 \
    --device-batch-size 8 \
    --init-lr-frac 0.8 \
    --warmup-ratio 0.0 \
    --warmdown-ratio 0.5 \
    --final-lr-frac 0.0 \
    --eval-every 200 \
    --eval-tokens 5242880 \
    --val-every 0 \
    --val-max-problems 400 \
    --save-every 25 \
    --mixture "$MIX" \
    2>&1 | tee "logs/${TAG}.log"

python -m scripts.evaluate \
    --model "sft:$TAG" \
    --device-type cuda \
    --output "results/${TAG}.json" \
    --save-outputs "results/${TAG}_outputs.jsonl" \
    2>&1 | tee "logs/${TAG}_eval.log"

echo "EXPERIMENT COMPLETED: $TAG"
