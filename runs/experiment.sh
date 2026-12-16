#!/bin/bash
# CS-433 final model reproduction runner.
# D12, full-budget pretraining, reference SFT, balanced RL.
# Run from the repository root: NPROC=1 bash runs/experiment.sh

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

export OMP_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"

NPROC="${NPROC:-1}"
TAG=d12_P0_full_repro
RL_STEP=300
SUBMISSION_DIR="${SUBMISSION_DIR:-submission}"

mkdir -p "$NANOCHAT_BASE_DIR" logs results

# Set up the Python environment.
uv sync --extra gpu
source .venv/bin/activate

# Support single-GPU and multi-GPU training.
launch() {
    local module="$1"
    shift
    if [ "$NPROC" -gt 1 ]; then
        torchrun --standalone --nproc_per_node="$NPROC" \
            -m "$module" -- "$@"
    else
        python -u -m "$module" "$@"
    fi
}

# 1. Prepare all datasets using the official data pipeline.
python -m scripts.prepare_data \
    --config configs/data/baseline.json \
    --only fineweb

python -m scripts.prepare_data \
    --config configs/data/pretrain_filter_sources.json

python -m scripts.prepare_data \
    --config configs/data/sft_tiny100k.json

python -m scripts.prepare_data --rl

# 2. Train the fixed course tokenizer on baseline FineWeb.
python -m scripts.tok_train

# 3. Pretraining from random initialization.
launch scripts.base_train \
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

# 4. Supervised fine-tuning.
launch scripts.chat_sft \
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

# 5. Reinforcement learning with balanced token budgets.
launch scripts.chat_rl \
    --source sft \
    --model-tag "${TAG}_sft" \
    --model-step 65 \
    --output-tag "${TAG}_rl" \
    --math-tokens 10000000 \
    --code-tokens 10000000 \
    --save-every 100 \
    2>&1 | tee "logs/${TAG}_rl.log"

# 6. Evaluate the selected checkpoint.
launch scripts.evaluate \
    --model "rl:${TAG}_rl:${RL_STEP}" \
    --device-type cuda \
    --output "results/${TAG}_rl_step${RL_STEP}.json" \
    --save-outputs "results/${TAG}_rl_step${RL_STEP}_outputs.jsonl"

# 7. Package the selected model for submission.
python -m scripts.make_submission \
    --model "rl:${TAG}_rl:${RL_STEP}" \
    --data-card configs/data/final_data_card.json \
    --runner runs/experiment.sh \
    --out "$SUBMISSION_DIR"
