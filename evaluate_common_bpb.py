# Compare pretraining checkpoints using identical held-out domain datasets.
import sys
import torch

from nanochat.common import compute_init
from nanochat.checkpoint_manager import load_model
from nanochat.dataloader import (
    tokenizing_distributed_data_loader_bos_bestfit
)
from nanochat.loss_eval import evaluate_bpb
from nanochat.tokenizer import get_token_bytes

tag = sys.argv[1]
step = int(sys.argv[2])

_, _, _, _, device = compute_init("cuda")

model, tokenizer, meta = load_model(
    "base",
    device,
    phase="eval",
    model_tag=tag,
    step=step
)

token_bytes = get_token_bytes(device=device)

# Use original validation sources for fair comparison across filtering variants.
for source in ["fineweb", "finemath_8", "codeparrot_10"]:
    loader = tokenizing_distributed_data_loader_bos_bestfit(
        tokenizer,
        8,
        1024,
        split="val",
        mixture=[(source, 1.0)],
        device=device
    )

    # Measure bits per byte without updating model parameters; lower is better.
    with torch.no_grad():
        bpb = evaluate_bpb(model, loader, 256, token_bytes)

    print(f"COMMON_BPB {tag} {step} {source}: {bpb:.6f}")
