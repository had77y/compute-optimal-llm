# CS-433 — Experiment code

Our project extends the course's NanoChat pipeline through data selection, mixture experiments, compute allocation and checkpoint selection. This guide maps the team's additions to the final report.

## Data filters

| File | What it does | Report |
| --- | --- | --- |
| `my_filters.py` | Combined pretraining filters: FineWeb language score ≥ 0.65, 100–100,000 tokens and limited repetition; FineMath 200–200,000 characters, limited repetition, ≥ 1% digits and at least one mathematical operator; CodeParrot valid Python with a function/class, no automatic-generation markers and at most 80% comment lines. | **IV-A**, Table 2, Tables E1–E2 |
| `pretrain_filters.py` | Structural Python filter requiring suitable length, nonrepetitive lines and meaningful Python statements. A deterministic random selection retains approximately the same number of CodeParrot documents. | **IV-B**, Table 3, Tables F1–F4 (P1/P2) |
| `fineweb_filters.py` | FineWeb language score ≥ 0.95; a deterministic random control retains a similar amount of text. | **IV-B**, Table 3, Tables F1–F4 (P3/P4) |
| `magicoder_filters.py` | Selects short, syntactically valid Python solutions with a function containing a return statement. | **IV-C**, Table 4, Table G1 |
| `tinygsm_filters.py` | Checks Python solution structure and whether numerical constants can be justified by the question or common conversions. Includes a size-matched random control. | **IV-C**, Table 4, Table G2 |
| `expanded_filters.py` | Applies the TinyGSM quality rule to a larger source pool to obtain 100K filtered examples. | **V-B**, Table H1, Table I2 |

In `my_filters.py`, the web/math repetition rule rejects documents with over 30% duplicate nonempty lines or a dominant word 4-gram. The filters select existing examples without modifying or executing their code. The official deduplication and decontamination pipeline remains enabled. The rules are heuristics, not guarantees of correctness. The random controls help distinguish quality selection from reduced data coverage.

**Final model:** the packaged submission (checkpoint, compute ledger, tokenizer, data card and runner) is available on [Google Drive](https://drive.google.com/drive/folders/1NfZu88qJrZ1oUBCBW0sPPf-LppTThiqr?usp=sharing).

## Dataset configurations and preparation

| Files | Report |
| --- | --- |
| `configs/data/exp_filtered.json` | IV-A, Table E1 — combined source-filter settings for `my_filters.py`. |
| `configs/data/pretrain_filter_sources.json` | IV-B, V-A/B, I1 — prepares original FineMath and CodeParrot sources (8 and 10 shards). |
| `configs/data/codeparrot_quality.json`, `configs/data/codeparrot_random.json`, `configs/data/codeparrot_random_fraction.json`; `prepare_pretrain_filtering.sh` | IV-B, F1–F4 — CodeParrot quality selection and random control. |
| `configs/data/fineweb_filtering.json`; `prepare_fineweb_filtering.sh` | IV-B, F1–F4 — FineWeb filtering and random control. |
| `configs/data/magicoder_ablation.json` | IV-C, G1 — original and filtered Magicoder. |
| `configs/data/tinygsm_filtering.json`; `prepare_tinygsm_filtering.sh` | IV-C, G2 — filtered and random TinyGSM. |
| `configs/data/sft_tiny100k.json` | III-A/C, V, I1 — reference SFT datasets. |
| `configs/data/expanded_filtered.json` | V-B, H1, I2 — expanded filtered alternative; larger FineWeb/FineMath pools and 100K filtered TinyGSM examples. |
| `configs/data/final_data_card.json` | VI, I1 — dataset provenance and usage for the selected model. |

Other data and mixture configurations are in `configs/data/` and `configs/mixtures/`. The pretraining, SFT, and RL training stages use the course's `scripts/base_train.py`, `scripts/chat_sft.py`, and `scripts/chat_rl.py`. Sections III–V and Annexes A–H describe the experiment settings.

## Analysis and runners

| Files | Purpose and report |
| --- | --- |
| `analyze_fineweb.py`, `analyze_tinygsm.py` | Inspect language confidence, numerical grounding and retention — IV-B/C, Annexes F/G. |
| `evaluate_common_bpb.py` | Diagnostic comparison of base models on common validation data (bits per byte); supporting pretraining analysis, not a separate table in the final report. |
| `evaluate_rl_checkpoints.sh`, `eval_reproduction.sh` | Evaluate saved RL checkpoints with the official solver — V, H1, I2. |
| `reproduce_best.sh` | Original cluster runner for the unfiltered D12 recipe, assuming data are prepared — V-B, H1. |
| `run_final_models.sh` | Additional full-budget exploratory variants. |
| `runs/experiment.sh` | End-to-end runner for the selected submission — VI, I1. |

## Reproduce the selected model

The final runner is `runs/experiment.sh`. From the repository root, with `uv`, a CUDA GPU and sufficient storage available:

```bash
export NANOCHAT_BASE_DIR=/path/to/new/nanochat  # choose a fresh writable directory
NPROC=1 bash runs/experiment.sh
```

The runner prepares catalog data, trains the fixed tokenizer, pretrains the model, performs SFT and RL, evaluates the selected checkpoint, and packages it into `submission/` by default.

| Stage | Selected configuration |
| --- | --- |
| Pretraining | D12, context 1024, 7,200 steps; FineWeb / FineMath / CodeParrot = 25% / 50% / 25% (4 / 8 / 10 shards) |
| SFT | 65 steps; GSM8K ×4, MBPP ×8, TinyGSM-100K ×1, SmolTalk ×0.1 |
| RL | Balanced 10M math + 10M code token targets; select step 300 |

**Selected checkpoint:** `rl:d12_P0_full_repro_rl:300` — validation score **39.75**, using **98.74%** of the 3 × 10¹⁸ FLOP training budget. No additional quality filters were applied to this model. The expanded filtered alternative scored 38.45.

To evaluate the packaged model without retraining, download the [submission folder](https://drive.google.com/drive/folders/1NfZu88qJrZ1oUBCBW0sPPf-LppTThiqr?usp=sharing) into `submission/` at the repository root, then run:

```bash
source .venv/bin/activate
python -m scripts.evaluate --submission submission/
```

Training scores can vary between runs. The packaged checkpoint was verified at 39.75; the report and its annexes document the remaining experiment configurations and results.
