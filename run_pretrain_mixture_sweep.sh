#!/bin/bash
#SBATCH --job-name=pretrain_mix
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --time=15:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/pretrain_mix_%A_%a.out

set -euo pipefail

cd ~/compute-optimal-llm
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/aboujaou/nanochat
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1

case "$SLURM_ARRAY_TASK_ID" in
    0)
        TAG=d14_P0_full
        DEPTH=14
        STEPS=4850
        SAVE_EVERY=2425
        MIX="fineweb:0.25,finemath_8:0.5,codeparrot_10:0.25"
        CHECK_STEPS="2425 4850"
        ;;
    1)
        TAG=d12_P6_mix375
        DEPTH=12
        STEPS=2520
        SAVE_EVERY=1260
        MIX="fineweb:0.375,finemath_8:0.375,codeparrot_10:0.25"
        CHECK_STEPS="1260 2520"
        ;;
    2)
        TAG=d12_P7_mix65
        DEPTH=12
        STEPS=2520
        SAVE_EVERY=1260
        MIX="fineweb:0.1,finemath_8:0.65,codeparrot_10:0.25"
        CHECK_STEPS="1260 2520"
        ;;
esac

# Prevent overwriting an existing experiment.
if [ -e "$NANOCHAT_BASE_DIR/base_checkpoints/$TAG" ]; then
    echo "Checkpoint directory already exists: $TAG"
    exit 1
fi

echo "Experiment: $TAG"
echo "Mixture: $MIX"

nvidia-smi

# Pretrain from random initialization
python -u -m scripts.base_train \
    --depth "$DEPTH" \
    --max-seq-len 1024 \
    --window-pattern L \
    --num-iterations "$STEPS" \
    --batch-size 512 \
    --device-batch-size 8 \
    --warmup-steps 40 \
    --warmdown-ratio 0.65 \
    --final-lr-frac 0.05 \
    --model-tag "$TAG" \
    --mixture "$MIX" \
    --eval-every 250 \
    --save-every "$SAVE_EVERY" \
    --sample-every -1 \
    2>&1 | tee "logs/${TAG}_pretrain.log"

# Common pretraining evaluation
for STEP in $CHECK_STEPS; do
    python -u evaluate_common_bpb.py "$TAG" "$STEP" \
        2>&1 | tee "logs/${TAG}_step${STEP}_bpb.log"
done

# Identical SFT for all three models
python -u -m scripts.chat_sft \
    --source base \
    --model-tag "$TAG" \
    --model-step "$STEPS" \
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


# Balanced reinforcement learning
python -u -m scripts.chat_rl \
    --source sft \
    --model-tag "${TAG}_sft" \
    --model-step 65 \
    --output-tag "${TAG}_rl" \
    --math-tokens 10000000 \
    --code-tokens 10000000 \
    --save-every 100 \
    --run dummy \
    --device-type cuda \
    2>&1 | tee "logs/${TAG}_rl.log"

# Final official evaluation after RL
python -m scripts.evaluate \
    --model "rl:${TAG}_rl" \
    --device-type cuda \
    --output "results/${TAG}_rl.json" \
    --save-outputs "results/${TAG}_rl_outputs.jsonl" \
    2>&1 | tee "logs/${TAG}_rl_eval.log"


# Evaluate intermediate RL checkpoints.
for STEP in 100 200 300 400; do
    CKPT=$(printf "model_%06d.pt" "$STEP")

    if [ -f "$NANOCHAT_BASE_DIR/chatrl_checkpoints/${TAG}_rl/$CKPT" ]; then
        python -m scripts.evaluate \
            --model "rl:${TAG}_rl:${STEP}" \
            --device-type cuda \
            --output "results/${TAG}_rl_step${STEP}.json" \
            --save-outputs "results/${TAG}_rl_step${STEP}_outputs.jsonl" \
            2>&1 | tee "logs/${TAG}_rl_step${STEP}_eval.log"
    fi
done

echo "EXPERIMENT COMPLETED: $TAG"


