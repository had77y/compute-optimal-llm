#!/bin/bash
#SBATCH --job-name=analyze_d16
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
cd ~/compute-optimal-llm
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat

python -m scripts.evaluate --model sft:d16_depth_test \
    --save-outputs results/d16_depth_test_outputs.jsonl \
    --output results/d16_depth_test_recheck.json

python3 - <<'PYEOF'
import json

with open("results/d16_depth_test_outputs.jsonl") as f:
    records = [json.loads(l) for l in f]

for subset in ["math/arithmetic", "math/gsm8k_easy", "code/python_math", "code/mbpp_easy"]:
    wrong = [r for r in records if r["subset"] == subset and not r["correct"]]
    right = [r for r in records if r["subset"] == subset and r["correct"]]
    print(f"\n{'='*100}\nSUBSET: {subset} | {len(right)} correct / {len(right)+len(wrong)} total\n{'='*100}")
    for r in wrong[:3]:
        print(f"\n--- WRONG (id={r['id']}, extracted={r['extracted']!r}, tokens={r['tokens']}) ---")
        print(r["output"][:1200])
    for r in right[:1]:
        print(f"\n--- (exemple correct, id={r['id']}, extracted={r['extracted']!r}) ---")
        print(r["output"][:1200])
PYEOF
