#!/bin/bash
#SBATCH --job-name=best_magicoder
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --time=04:00:00
#SBATCH --output=logs/best_magicoder_%j.out

set -euo pipefail

cd ~/compute-optimal-llm
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/aboujaou/nanochat
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1

TAG=d12_P0_full_magicoder

# Verify that the required model and dataset exist
test -s "$NANOCHAT_BASE_DIR/base_checkpoints/d12_P0_full/model_007200.pt"
test -s "$NANOCHAT_BASE_DIR/data/sft/magicoder_filtered/manifest.json"

# SFT
python -u -m scripts.chat_sft \
    --source base \
    --model-tag d12_P0_full \
    --model-step 7200 \
    --output-tag "${TAG}_sft" \
    --load-optimizer 1 \
    --num-iterations 65 \
    --device-batch-size 8 \
    --init-lr-frac 0.8 \
    --warmup-ratio 0.0 \
    --warmdown-ratio 0.5 \
    --final-lr-frac 0.0 \
    --mixture "gsm8k:4,mbpp:8,tinygsm_100k:1,smoltalk:0.1,magicoder_filtered:0.379363" \
    --save-every -1 \
    2>&1 | tee "logs/${TAG}_sft.log"

# Evaluate SFT
python -m scripts.evaluate \
    --model "sft:${TAG}_sft" \
    --device-type cuda \
    --output "results/${TAG}_sft.json"

# RL
python -u -m scripts.chat_rl \
    --source sft \
    --model-tag "${TAG}_sft" \
    --output-tag "${TAG}_rl" \
    --math-tokens 10000000 \
    --code-tokens 10000000 \
    --save-every 100 \
    2>&1 | tee "logs/${TAG}_rl.log"

# Evaluate every saved RL checkpoint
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
