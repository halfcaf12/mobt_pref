# mobt-pref

Preference data in ML-from-human-feedback settings often contain contradictions (hidden context, multi-modal values, framing). This repo is a compact, directly runnable implementation of the core question:

> When pairwise preference data contain contradictions, does a simple two-component Mixture-of–Bradley–Terry (MoBT) model, combined with mixture-aware D-optimal query selection, reduce regret / label complexity relative to a single BT model with standard querying?

The implementation is intentionally pragmatic:
- Synthetic generators where ground truth is known (single-mode, two-selves mixture, cloning/IIA stress)
- Two models: BT and 2-component MoBT (EM with user-level responsibilities)
- Three acquisition policies: random, max-entropy (BT), mixture-aware D-opt (MoBT)
- Sweep runner that writes CSV checkpoints + analysis script that generates plots

## Repository structure (high-level)

- `src/experiments/run_sweep.py` — runs experiments and writes `logs/results_*.csv`
- `src/experiments/analyze_results.py` — reads result CSVs and writes `plots/*.png`
- `src/models/` — BT + MoBT
- `src/acquisition/` — random / max-entropy / mix_d_opt
- `src/envs/` — synthetic environments
- `src/diagnostics/` — cycle rate + BT misfit diagnostics
- `logs/`, `plots/`, `old/` — generated artifacts (often committed for provenance)

## Setup

Create/activate an environment (conda or venv), then install dependencies and install torch separately (CPU wheels):

```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
```
## Reproducibility

From repo root:

    export PYTHONPATH=./src
    bash sweep.sh

This produces:
- `logs/results_{env}_{policy}_seed{seed}.csv` (checkpointed metrics as `T_done` grows)
- `plots/*.png` (learning curves + diagnostic scatters from `analyze_results.py`)

Single run:

    export PYTHONPATH=./src

    python src/experiments/run_sweep.py \
      --env B_two_selves \
      --policy mix_d_opt \
      --seed 0 \
      --T_total 10000 \
      --batch_size 100 \
      --checkpoint_every 500 \
      --warmup_random 1000 \
      --T_test 5000 \
      --output_dir logs

    python src/experiments/analyze_results.py --logs_dir logs --output_dir plots
