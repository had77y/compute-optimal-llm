#!/bin/bash
#SBATCH --job-name=pretrain_filter
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --time=08:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/pretrain_filter_%A_%a.out

set -euo pipefail

cd ~/compute-optimal-llm
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/aboujaou/nanochat
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1

case "$SLURM_ARRAY_TASK_ID" in
    0)
        TAG=d12_P0_original
        CODE=codeparrot_10
        ;;
    1)
        TAG=d12_P1_random
        CODE=codeparrot_random
        ;;
    2)
        TAG=d12_P2_quality
        CODE=codeparrot_quality
        ;;
esac

MIX="fineweb:0.25,finemath_8:0.5,${CODE}:0.25"

echo "Experiment: $TAG"
echo "Mixture: $MIX"

nvidia-smi

# Pretrain from random initialization
python -u -m scripts.base_train \
    --depth 12 \
    --max-seq-len 1024 \
    --window-pattern L \
    --num-iterations 2520 \
    --batch-size 512 \
    --device-batch-size 8 \
    --warmup-steps 40 \
    --warmdown-ratio 0.65 \
    --final-lr-frac 0.05 \
    --model-tag "$TAG" \
    --mixture "$MIX" \
    --eval-every 250 \
    --save-every 1260 \
    --sample-every -1 \
    2>&1 | tee "logs/${TAG}_pretrain.log"

# Common pretraining evaluation
for STEP in 1260 2520; do
    python -u evaluate_common_bpb.py "$TAG" "$STEP" \
        2>&1 | tee "logs/${TAG}_step${STEP}_bpb.log"
done

# Identical SFT for all three models
python -u -m scripts.chat_sft \
    --source base \
    --model-tag "$TAG" \
    --model-step 2520 \
    --output-tag "${TAG}_sft" \
    --load-optimizer 1 \
    --num-iterations 65 \
    --device-batch-size 8 \
    --init-lr-frac 0.8 \
    --warmup-ratio 0.0 \
    --warmdown-ratio 0.5 \
    --final-lr-frac 0.0 \
    --mixture "gsm8k:4,mbpp:8,tinygsm_100k:1,smoltalk:0.1" \
    --save-every -1 \
    2>&1 | tee "logs/${TAG}_sft.log"

# Official evaluation
python -m scripts.evaluate \
    --model "sft:${TAG}_sft" \
    --device-type cuda \
    --output "results/${TAG}.json" \
    --save-outputs "results/${TAG}_outputs.jsonl" \
    2>&1 | tee "logs/${TAG}_eval.log"

echo "EXPERIMENT COMPLETED: $TAG"
