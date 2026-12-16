#!/bin/bash
#SBATCH --job-name=filter_rl
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/filter_rl_%A_%a.out

set -euo pipefail

cd ~/compute-optimal-llm
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/aboujaou/nanochat
export PYTORCH_ALLOC_CONF=expandable_segments:True

case "$SLURM_ARRAY_TASK_ID" in
    0) PARENT=d12_P0_original ;;
    1) PARENT=d12_P1_random ;;
    2) PARENT=d12_P2_quality ;;
esac

TAG="${PARENT}_rl"

python -u -m scripts.chat_rl \
    --source sft \
    --model-tag "${PARENT}_sft" \
    --output-tag "$TAG" \
    --math-tokens 1e7 \
    --code-tokens 1e7 \
    --save-every 100 \
    2>&1 | tee "logs/${TAG}.log"

python -m scripts.evaluate \
    --model "rl:$TAG" \
    --device-type cuda \
    --output "results/${TAG}.json" \
    --save-outputs "results/${TAG}_outputs.jsonl" \
    2>&1 | tee "logs/${TAG}_eval.log"

