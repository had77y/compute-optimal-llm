#!/bin/bash
#SBATCH --job-name=eval_repro
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --time=00:30:00
#SBATCH --output=logs/eval_repro_%j.out

set -euo pipefail

cd ~/compute-optimal-llm
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/aboujaou/nanochat

TAG=d12_P0_full_repro_rl

for FILE in "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$TAG"/model_*.pt; do
    STEP=$(basename "$FILE" .pt)
    STEP=${STEP#model_}
    STEP=$((10#$STEP))

    python -m scripts.evaluate \
        --model "rl:${TAG}:${STEP}" \
        --device-type cuda \
        --output "results/${TAG}_step${STEP}.json" \
        2>&1 | tee "logs/${TAG}_step${STEP}_eval.log"
done
