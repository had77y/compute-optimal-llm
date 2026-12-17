#!/bin/bash
#SBATCH --job-name=reproduce_best
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --time=16:00:00
#SBATCH --output=logs/reproduce_best_%j.out

# Reproduction of the full-budget unfiltered D12 training recipe.
set -euo pipefail

cd ~/compute-optimal-llm
source .venv/bin/activate

export NANOCHAT_BASE_DIR=/scratch/aboujaou/nanochat
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1

TAG=d12_P0_full_repro

# Train from scratch using the selected 25/50/25 domain mixture.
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
    --mixture "fineweb:0.25,finemath_8:0.5,codeparrot_10:0.25" \
    --eval-every 250 \
    --save-every -1 \
    --sample-every -1 \
    2>&1 | tee "logs/${TAG}_pretrain.log"

# Warm-start from the final base checkpoint and its optimizer state.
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
    --mixture "gsm8k:4,mbpp:8,tinygsm_100k:1,smoltalk:0.1" \
    --save-every -1 \
    2>&1 | tee "logs/${TAG}_sft.log"

# Use balanced math and code token budgets.
# REINFORCEMENT LEARNING
python -u -m scripts.chat_rl \
    --source sft \
    --model-tag "${TAG}_sft" \
    --model-step 65 \
    --output-tag "${TAG}_rl" \
    --math-tokens 10000000 \
    --code-tokens 10000000 \
    --save-every 100 \
    2>&1 | tee "logs/${TAG}_rl.log"

# Initial evaluation uses step 100; step 300 later achieved 39.75.
# EVALUATE THE SELECTED CHECKPOINT
python -m scripts.evaluate \
    --model "rl:${TAG}_rl:100" \
    --device-type cuda \
    --output "results/${TAG}_rl_step100.json" \
    --save-outputs "results/${TAG}_rl_step100_outputs.jsonl" \
    2>&1 | tee "logs/${TAG}_rl_step100_eval.log"

echo "REPRODUCTION COMPLETED"
