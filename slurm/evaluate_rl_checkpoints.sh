#!/bin/bash
#SBATCH --job-name=rl_ckpt_eval
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --time=00:30:00
#SBATCH --array=0-2
#SBATCH --output=logs/rl_ckpt_eval_%A_%a.out

set -euo pipefail

cd ~/compute-optimal-llm
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/aboujaou/nanochat

case "$SLURM_ARRAY_TASK_ID" in
    0) TAG=d12_P0_original_rl ;;
    1) TAG=d12_P0_full_rl ;;
    2) TAG=d12_S1_tinygsm_random_rl ;;
esac

for STEP in 100 200 300 400; do
    python -m scripts.evaluate \
        --model "rl:${TAG}:${STEP}" \
        --device-type cuda \
        --output "results/${TAG}_step${STEP}.json" \
        --save-outputs "results/${TAG}_step${STEP}_outputs.jsonl" \
        2>&1 | tee "logs/${TAG}_step${STEP}_eval.log"
done
