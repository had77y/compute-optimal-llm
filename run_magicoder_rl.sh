#!/bin/bash
#SBATCH --job-name=magicoder_rl
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --time=04:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/magicoder_rl_%A_%a.out

set -euo pipefail

cd ~/compute-optimal-llm
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/aboujaou/nanochat
export PYTORCH_ALLOC_CONF=expandable_segments:True

case "$SLURM_ARRAY_TASK_ID" in
    0)
        PARENT=d14_sft_D1_magicoder_raw
        TAG=d14_RL_D1_magicoder_raw
        ;;
    1)
        PARENT=d14_sft_D2_magicoder_filtered
        TAG=d14_RL_D2_magicoder_filtered
        ;;
esac

python -u -m scripts.chat_rl \
    --model-tag "$PARENT" \
    --model-step 65 \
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

