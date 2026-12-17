#!/bin/bash
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --exclude=kh065
#SBATCH --output=logs/final_%j.out

set -euo pipefail

cd ~/compute-optimal-llm
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/aboujaou/nanochat
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1

case "$1" in
    E1)
        BASE=d14_final_expanded15
        PARENT=${BASE}_sft
        TAG=${BASE}_rl

        python -u -m scripts.base_train \
            --depth 14 \
            --max-seq-len 1024 \
            --window-pattern L \
            --num-iterations 4800 \
            --batch-size 512 \
            --device-batch-size 8 \
            --warmup-steps 40 \
            --warmdown-ratio 0.65 \
            --final-lr-frac 0.05 \
            --model-tag "$BASE" \
            --mixture "fineweb_high95_8:0.25,finemath_24:0.5,codeparrot_quality:0.25" \
            --eval-every 250 \
            --save-every 2400 \
            --sample-every -1 \
            2>&1 | tee "logs/${BASE}_pretrain.log"

        python -u -m scripts.chat_sft \
            --source base \
            --model-tag "$BASE" \
            --model-step 4800 \
            --output-tag "$PARENT" \
            --load-optimizer 1 \
            --num-iterations 65 \
            --device-batch-size 8 \
            --init-lr-frac 0.8 \
            --warmup-ratio 0.0 \
            --warmdown-ratio 0.5 \
            --final-lr-frac 0.0 \
            --mixture "gsm8k:4,mbpp:8,tinygsm_grounded_100k:1,smoltalk:0.1" \
            --save-every -1 \
            2>&1 | tee "logs/${BASE}_sft.log"

        python -m scripts.evaluate \
            --model "sft:${PARENT}:65" \
            --device-type cuda \
            --output "results/${BASE}_sft.json" \
            --save-outputs "results/${BASE}_sft_outputs.jsonl" \
            2>&1 | tee "logs/${BASE}_sft_eval.log"
        ;;

    E2)
        PARENT=d12_P0_full_repro_sft
        TAG=d12_P0_full_repro_rl15
        ;;

    E3)
        PARENT=d14_P0_full_sft
        TAG=d14_P0_full_rl15
        ;;

    *)
        exit 1
        ;;
esac

echo "Experiment: $1"
echo "Parent: $PARENT"
echo "Output: $TAG"

test -s "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$PARENT/model_000065.pt"

python -u -m scripts.chat_rl \
    --source sft \
    --model-tag "$PARENT" \
    --model-step 65 \
    --output-tag "$TAG" \
    --math-tokens 15000000 \
    --code-tokens 15000000 \
    --save-every 50 \
    2>&1 | tee "logs/${TAG}.log"

for FILE in "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$TAG"/model_*.pt; do
    NAME=$(basename "$FILE" .pt)
    STEP=$((10#${NAME#model_}))

    python -m scripts.evaluate \
        --model "rl:${TAG}:${STEP}" \
        --device-type cuda \
        --output "results/${TAG}_step${STEP}.json" \
        --save-outputs "results/${TAG}_step${STEP}_outputs.jsonl" \
        2>&1 | tee "logs/${TAG}_step${STEP}_eval.log"
done

echo "EXPERIMENT COMPLETED: $TAG"
