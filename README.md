# CETT bias experiment

Replication and extension of a contrastive-embedding neuron-selection (CETT)
pipeline for bias mitigation in `Qwen/Qwen3-0.6B`. The pipeline trains a linear
classifier on hidden-state activations to pick a sparse set of neurons, then
applies targeted weight edits at budgets from 250 to 2000 parameters per layer
condition, and evaluates bias plus capability.

See [STATUS.md](STATUS.md) for the current results snapshot and open items.

## Layout

| Path | Contents |
| --- | --- |
| `scripts/` | Prep, training, evaluation, ablation, and plotting scripts (numbered in run order) |
| `results/` | Evaluation JSON, summaries, CSV tables, figures, logs, and the generated paper PDF |
| `results/checkpoints/` | Weight-edited checkpoints (not tracked) |
| `results/seed_sweep/models/` | Multi-seed condition-B models (not tracked) |
| `data/` | CrowS-Pairs, BBQ, CoNLL, GSM-MC, and activation dumps (not tracked) |
| `h_neurons/` | [thunlp/H-Neurons](https://github.com/thunlp/H-Neurons) tracked as a git submodule |

Large artifacts (datasets, activation dumps, `.safetensors` checkpoints) are
intentionally excluded. Reproduce them with the scripts below.

## Reproduce

```bash
./setup_env.sh
source .venv/bin/activate

python scripts/01_prep_crows_pairs.py
bash scripts/02_run_cett_pipeline.sh
python scripts/03_build_random_mask.py
python scripts/19_train_fast.py
bash scripts/24_eval_arms.sh
python scripts/25_summarize_arms.py
python scripts/08_plot_results.py
python scripts/write_paper.py
```

Clone the comparison repo before running activation extraction:

```bash
git submodule update --init --recursive
```
