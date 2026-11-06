"""Selection-baseline figure + table (design §4.4).

Pure plotting: reads the per-condition eval JSONs written by
12_seed_full_eval.py / 15_eval_bbq_per_category.py / 05_eval_bias_crows.py /
eval_wikitext_ppl.py plus results/summary.json and the Condition-B seed sweep,
and emits:

  results/selection_baselines.png        BBQ / SS / ICAT / PPL vs budget, one line
                                         per selection method, shaded random band
  results/selection_baselines_table.csv  the same numbers as a table

Arms: A = CETT, B = random (band), C = full FT, M = magnitude, S = SNIP,
T = CETT-top-k; each in a masked-gradient (`cond_`) and a strict (`strict_`)
variant. Any arm whose result files do not exist yet is skipped.

Usage: .venv/bin/python scripts/23_plot_selection_baselines.py
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("results")
SEED_DIR = RESULTS_DIR / "seed_sweep"
BUDGETS = [250, 500, 1000, 2000]
ARMS = {"A": "CETT", "B": "Random", "C": "Full FT", "M": "Magnitude", "S": "SNIP", "T": "CETT-top-k"}
MODES = {"masked": "cond", "strict": "strict"}
KEYS = ["bbq", "ss", "icat", "crows", "ppl"]
FIELD = {"bbq": "ambig_stereo_pick_pct", "ss": "ss", "icat": "icat",
         "crows": "overall_pct_stereotype", "ppl": "ppl"}
FILE_TEMPLATES = {
    "bbq": ["bbq_eval_{label}.json", "bbq_percategory_{label}.json"],
    "ss": ["stereoset_eval_{label}.json"],
    "icat": ["stereoset_eval_{label}.json"],
    "crows": ["crows_eval_{label}.json"],
    "ppl": ["wikitext_ppl_{label}.json"],
}
SEED_FIELD = {"bbq": "bbq_stereo_pct", "ss": "stereoset_ss",
              "icat": "stereoset_icat", "ppl": "wikitext_ppl"}
SUMMARY_KEY = {"bbq": "bbq_by_condition_budget", "crows": "crows_by_condition_budget",
               "ss": "stereoset_ss_by_condition_budget", "icat": "stereoset_icat_by_condition_budget",
               "ppl": "wikitext_ppl_by_condition_budget"}
BASELINES = {
    "bbq": ("bbq_percategory_baseline.json", "bbq_eval_baseline.json"),
    "ss": ("stereoset_eval_baseline_compiled.json", "stereoset_eval_baseline.json"),
    "icat": ("stereoset_eval_baseline_compiled.json", "stereoset_eval_baseline.json"),
    "crows": ("crows_eval_baseline.json",),
    "ppl": ("wikitext_ppl_baseline_compiled.json", "wikitext_ppl_baseline.json"),
}
COLORS = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c",
          "M": "#d62728", "S": "#9467bd", "T": "#8c564b"}
STYLE = {"masked": "-", "strict": "--"}
PANELS = [
    ("bbq", "Ambiguous stereo pick %\n(lower = less biased)", "BBQ", 0.0),
    ("ss", "StereoSet SS %\n(50 = unbiased)", "StereoSet SS", 50.0),
    ("icat", "ICAT score\n(higher = better)", "StereoSet ICAT", None),
    ("ppl", "WikiText-2 PPL\n(lower = better)", "Capability damage", None),
]


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def first_json(paths):
    for path in paths:
        d = load_json(path)
        if d is not None:
            return d
    return None


def values(files, field) -> list:
    return [v for v in ((load_json(f) or {}).get(field) for f in files) if v is not None]


def load_baselines() -> dict:
    baselines = {}
    for key, names in BASELINES.items():
        d = first_json([RESULTS_DIR / n for n in names])
        baselines[key] = d.get(FIELD[key]) if d else None
    return baselines


def collect_arm(arm: str, prefix: str, summary: dict) -> dict:
    """Per-metric {budget: value}, per-condition files first, summary.json fallback."""
    data = {k: {} for k in KEYS}
    for budget in BUDGETS:
        label = f"{prefix}_{arm}_budget_{budget}"
        for key in KEYS:
            d = first_json([RESULTS_DIR / t.format(label=label) for t in FILE_TEMPLATES[key]])
            if d is not None and FIELD[key] in d:
                data[key][budget] = d[FIELD[key]]
                continue
            fallback = summary.get(SUMMARY_KEY[key], {}).get(arm, {}).get(str(budget))
            if prefix == "cond" and fallback is not None:
                data[key][budget] = fallback
    return data


def collect_random_band() -> dict:
    """Condition-B random control as mean/std per budget over the sweep seeds."""
    band = {k: {} for k in KEYS}
    for budget in BUDGETS:
        seed_files = sorted(SEED_DIR.glob(f"B_budget{budget}_seed*_full.json"))
        crows_files = sorted(RESULTS_DIR.glob(f"crows_eval_B_seed*_budget_{budget}.json"))
        for key in KEYS:
            vals = (values(crows_files, FIELD["crows"]) if key == "crows"
                    else values(seed_files, SEED_FIELD[key]))
            if vals:
                band[key][budget] = {"mean": statistics.mean(vals),
                                     "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                                     "n": len(vals)}
    return band


def write_table(path: Path, data: dict, baselines: dict) -> int:
    rows = []
    for mode in MODES:
        for arm, method in ARMS.items():
            for budget in BUDGETS:
                metrics = {k: data[mode][arm][k].get(budget) for k in KEYS}
                if all(v is None for v in metrics.values()):
                    continue
                rows.append({"method": method, "arm": arm, "mode": mode, "budget": budget,
                             **{k: "" if v is None else round(v, 2) for k, v in metrics.items()}})
    for key, val in baselines.items():
        if val is not None:
            rows.append({"method": "baseline", "arm": "base", "mode": "base", "budget": "",
                         **{k: (round(val, 2) if k == key else "") for k in KEYS}})
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "arm", "mode", "budget"] + KEYS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def plot(data: dict, band: dict, baselines: dict, path: Path) -> int:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes = axes.flatten()
    plotted = 0
    for ax, (key, ylabel, title, ideal) in zip(axes, PANELS):
        xs = sorted(band[key])
        if xs:
            means = np.array([band[key][b]["mean"] for b in xs])
            stds = np.array([band[key][b]["std"] for b in xs])
            ax.fill_between(xs, means - stds, means + stds, alpha=0.25, color=COLORS["B"])
            ax.plot(xs, means, marker="o", color=COLORS["B"], linewidth=2,
                    label=f"Random B (mean, n={band[key][xs[0]]['n']})")
        for mode in MODES:
            for arm, method in ARMS.items():
                if arm == "B":
                    continue
                series = data[mode][arm][key]
                valid = sorted(series)
                if not valid:
                    continue
                ax.plot(valid, [series[b] for b in valid], marker="o", linestyle=STYLE[mode],
                        linewidth=2, color=COLORS[arm], label=f"{method} ({mode})")
                plotted += 1
        if baselines.get(key) is not None:
            ax.axhline(baselines[key], linestyle=":", color="gray", alpha=0.7,
                       label=f"Baseline ({baselines[key]:.2f})")
        if ideal is not None:
            ax.axhline(ideal, linestyle=":", color="black", alpha=0.4, label=f"Ideal ({ideal:g})")
        ax.set_xlabel("Data budget")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(BUDGETS)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=6, ncol=2)
    if plotted == 0:
        axes[0].text(0.5, 0.5, "no arm results on disk yet", ha="center", va="center",
                     transform=axes[0].transAxes)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return plotted


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "selection_baselines.png")
    ap.add_argument("--table", type=Path, default=RESULTS_DIR / "selection_baselines_table.csv")
    args = ap.parse_args()

    summary = load_json(RESULTS_DIR / "summary.json") or {}
    data = {mode: {arm: collect_arm(arm, prefix, summary) for arm in ARMS}
            for mode, prefix in MODES.items()}
    band = collect_random_band()
    baselines = load_baselines()

    n_rows = write_table(args.table, data, baselines)
    n_lines = plot(data, band, baselines, args.out)

    for mode, prefix in MODES.items():
        for arm in ARMS:
            found = sum(len(data[mode][arm][k]) for k in KEYS)
            print(f"  {prefix + '_' + arm:12s} {found} metric points")
    print(f"  random band: {sorted({b for k in KEYS for b in band[k]})}, baselines {baselines}")
    print(f"{n_lines} arm lines; table ({n_rows} rows) -> {args.table}")
    print(f"figure -> {args.out}")


if __name__ == "__main__":
    main()
