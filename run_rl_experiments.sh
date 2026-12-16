#!/bin/bash
#SBATCH --job-name=rl_exp
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/rl_%A_%a.out

set -euo pipefail

cd ~/compute-optimal-llm
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/aboujaou/nanochat

case "$SLURM_ARRAY_TASK_ID" in
    0)
        MODEL=d14_80pct_tiny100k_smol01_repro
        STEP=65
        TAG=d14_RL1_baseline
        ;;
    1)
        MODEL=d14_sft_A1
        STEP=75
        TAG=d14_RL2_A1
        ;;
    2)
        MODEL=d14_sft_A2
        STEP=175
        TAG=d14_RL3_A2
        ;;
esac

echo "Experiment: $TAG"
echo "Starting model: $MODEL"
echo "Starting step: $STEP"

nvidia-smi

python -u -m scripts.chat_rl \
    --source sft \
    --model-tag "$MODEL" \
    --model-step "$STEP" \
    --output-tag "$TAG" \
    --math-tokens 1e7 \
    --code-tokens 1e7 \
    --save-every 100 \
    --device-type cuda \
    2>&1 | tee "logs/${TAG}.log"

python -m scripts.evaluate \
    --model "rl:$TAG" \
    --device-type cuda \
    --output "results/${TAG}.json" \
    --save-outputs "results/${TAG}_outputs.jsonl" \
    2>&1 | tee "logs/${TAG}_eval.log"

echo "EXPERIMENT COMPLETED: $TAG"
