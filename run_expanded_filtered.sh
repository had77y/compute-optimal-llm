#!/bin/bash
#SBATCH --job-name=expanded_filter
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --time=18:00:00
#SBATCH --output=logs/expanded_filter_%j.out

set -euo pipefail

cd ~/compute-optimal-llm
source .venv/bin/activate

export NANOCHAT_BASE_DIR=/scratch/aboujaou/nanochat
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1

TAG=d12_expanded_filtered

# DATA PREPARATION
python -u -m scripts.prepare_data \
    --config configs/data/expanded_filtered.json \
    --num-workers 4 \
    2>&1 | tee "logs/${TAG}_prep.log"

# Verify that the filtered SFT pool contains 100K examples
python - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["NANOCHAT_BASE_DIR"]) / "data"
path = root / "sft/tinygsm_grounded_100k/manifest.json"

m = json.loads(path.read_text())
print(m["counts"])
assert m["counts"]["train"] == 100000
PY

# PRETRAINING
python -u -m scripts.base_train \
    --depth 12 \
    --max-seq-len 1024 \
    --window-pattern L \
    --num-iterations 7200 \
    --batch-size 512 \
    --device-batch-size 8 \
    --warmup-steps 40 \
    --warmdown-ratio 0.65 \
    --final-lr-frac 0.05 \
    --model-tag "$TAG" \
    --mixture "fineweb_high95_8:0.25,finemath_24:0.5,codeparrot_quality:0.25" \
    --eval-every 250 \
    --save-every 2400 \
    --sample-every -1 \
    2>&1 | tee "logs/${TAG}_pretrain.log"

# SUPERVISED FINE-TUNING
python -u -m scripts.chat_sft \
    --source base \
    --model-tag "$TAG" \
    --model-step 7200 \
    --output-tag "${TAG}_sft" \
    --load-optimizer 1 \
    --num-iterations 65 \
    --device-batch-size 8 \
    --init-lr-frac 0.8 \
    --warmup-ratio 0.0 \
    --warmdown-ratio 0.5 \
    --final-lr-frac 0.0 \
    --mixture "gsm8k:4,mbpp:8,tinygsm_grounded_100k:1,smoltalk:0.1" \
    --save-every -1 \
    2>&1 | tee "logs/${TAG}_sft.log"

# SFT EVALUATION
python -m scripts.evaluate \
    --model "sft:${TAG}_sft" \
    --device-type cuda \
    --output "results/${TAG}_sft.json" \
    2>&1 | tee "logs/${TAG}_sft_eval.log"

# REINFORCEMENT LEARNING
python -u -m scripts.chat_rl \
    --source sft \
    --model-tag "${TAG}_sft" \
    --output-tag "${TAG}_rl" \
    --math-tokens 10000000 \
    --code-tokens 10000000 \
    --save-every 100 \
    2>&1 | tee "logs/${TAG}_rl.log"

# EVALUATE EVERY SAVED RL CHECKPOINT
for FILE in "$NANOCHAT_BASE_DIR/chatrl_checkpoints/${TAG}_rl"/model_*.pt; do
    STEP=$(basename "$FILE" .pt)
    STEP=${STEP#model_}
    STEP=$((10#$STEP))

    python -m scripts.evaluate \
        --model "rl:${TAG}_rl:${STEP}" \
        --device-type cuda \
        --output "results/${TAG}_step${STEP}.json" \
        2>&1 | tee "logs/${TAG}_step${STEP}_eval.log"
done

echo "EXPERIMENT COMPLETED"
