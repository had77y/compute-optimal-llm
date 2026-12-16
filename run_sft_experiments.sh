#!/bin/bash
#SBATCH --job-name=sft_exp
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/sft_%A_%a.out

set -euo pipefail

cd ~/compute-optimal-llm
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/aboujaou/nanochat

case "$SLURM_ARRAY_TASK_ID" in
    0)
        TAG=d14_sft_A1
        STEPS=130
        LR=0.8
        MIX="gsm8k:8,mbpp:16,tinygsm_100k:2,smoltalk:0.2"
        ;;
    1)
        TAG=d14_sft_A2
        STEPS=260
        LR=0.8
        MIX="gsm8k:16,mbpp:32,tinygsm_100k:4,smoltalk:0.4"
        ;;
    2)
        TAG=d14_sft_B1
        STEPS=65
        LR=0.8
        MIX="gsm8k:4,mbpp:16,tinygsm_100k:1,smoltalk:0.1"
        ;;
    3)
        TAG=d14_sft_C1
        STEPS=65
        LR=0.4
        MIX="gsm8k:4,mbpp:8,tinygsm_100k:1,smoltalk:0.1"
        ;;
esac

echo "Experiment: $TAG"
echo "Steps: $STEPS"
echo "Learning rate fraction: $LR"
echo "Mixture: $MIX"

nvidia-smi

python -u -m scripts.chat_sft \
    --source base \
    --model-tag d14_exp1_pretrain80pct \
    --model-step 4015 \
    --output-tag "$TAG" \
    --load-optimizer 1 \
    --num-iterations "$STEPS" \
    --device-batch-size 8 \
    --init-lr-frac "$LR" \
    --warmup-ratio 0.0 \
    --warmdown-ratio 0.5 \
    --final-lr-frac 0.0 \
    --eval-every 25 \
    --eval-tokens 5242880 \
    --val-every 25 \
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
