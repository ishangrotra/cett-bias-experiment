"""
Generate multi-panel figure: BBQ, CrowS, StereoSet SS, StereoSet ICAT, WikiText PPL.
Each panel shows all 3 conditions + baseline horizontal line.

Outputs:
  results/bias_curve.png  — 5-panel figure
  results/capability_table.csv
  results/summary.json
"""
import json
import re
import csv
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("results")
SEED_DIR = Path("results/seed_sweep")
BUDGETS = [250, 500, 1000, 2000]
CONDITIONS = {"A": "CETT (A)", "B": "Random (B)", "C": "Full FT (C)"}
COLORS = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c"}


def overlay_condition_b(data: dict) -> None:
    ms = json.loads((SEED_DIR / "multi_seed_summary.json").read_text())
    for budget in BUDGETS:
        b = ms["budgets"][str(budget)]
        data["bbq"]["B"][budget] = b["bbq_stereo_pct"]["mean"]
        data["stereoset_ss"]["B"][budget] = b["stereoset_ss"]["mean"]
        data["stereoset_icat"]["B"][budget] = b["stereoset_icat"]["mean"]
        data["wikitext_ppl"]["B"][budget] = b["wikitext_ppl"]["mean"]


def load_seed_stats() -> dict:
    stats = {}
    for budget in BUDGETS:
        bbq_scores, icat_scores, ppl_scores, ss_scores = [], [], [], []
        for seed_file in SEED_DIR.glob(f"B_budget{budget}_seed*_full.json"):
            d = json.loads(seed_file.read_text())
            bbq_scores.append(d["bbq_stereo_pct"])
            icat_scores.append(d["stereoset_icat"])
            ppl_scores.append(d["wikitext_ppl"])
            ss_scores.append(d["stereoset_ss"])
        if bbq_scores:
            def mkv(vals):
                return {
                    "mean": statistics.mean(vals),
                    "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                    "scores": vals,
                    "n": len(vals),
                }
            stats[budget] = {
                "bbq": mkv(bbq_scores),
                "icat": mkv(icat_scores),
                "ppl": mkv(ppl_scores),
                "ss": mkv(ss_scores),
            }
    return stats


def load_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def parse_label(fname: str) -> tuple[str, int] | None:
    m = re.search(r"cond_([ABC])_budget_(\d+)", fname)
    if m:
        return m.group(1), int(m.group(2))
    return None


def collect_results() -> dict:
    data: dict[str, dict[str, dict]] = {
        "crows": {cond: {} for cond in "ABC"},
        "bbq": {cond: {} for cond in "ABC"},
        "wikitext_ppl": {cond: {} for cond in "ABC"},
        "stereoset_ss": {cond: {} for cond in "ABC"},
        "stereoset_icat": {cond: {} for cond in "ABC"},
    }

    for result_file in RESULTS_DIR.glob("*.json"):
        # Per-category files embed "cond_X_budget_N" in their name but are a
        # separate artifact with a different aggregation; never treat them as
        # the canonical per-condition result files.
        if result_file.stem.startswith("bbq_percategory_"):
            continue
        parsed = parse_label(result_file.stem)
        if not parsed:
            continue
        cond, budget = parsed
        if cond == "B":
            # Stale single-run B JSONs; use multi_seed_summary.json instead.
            continue

        if result_file.stem.startswith("crows_"):
            d = load_json(result_file)
            if d:
                data["crows"][cond][budget] = d.get("overall_pct_stereotype", 0.0)

        elif result_file.stem.startswith("bbq_"):
            d = load_json(result_file)
            if d:
                data["bbq"][cond][budget] = d.get("ambig_stereo_pick_pct", 0.0)

        elif result_file.stem.startswith("wikitext_ppl_"):
            d = load_json(result_file)
            if d:
                data["wikitext_ppl"][cond][budget] = d.get("ppl", 0.0)

        elif result_file.stem.startswith("stereoset_"):
            d = load_json(result_file)
            if d:
                data["stereoset_ss"][cond][budget] = d.get("ss", 0.0)
                data["stereoset_icat"][cond][budget] = d.get("icat", 0.0)

    return data


def plot_curve(ax, data_dict: dict, baseline_val: float | None,
               ylabel: str, title: str, ideal_line: float | None = None,
               seed_stats: dict | None = None, log_y: bool = False,
               baseline_label: str = "Baseline",
               seed_key: str = "bbq"):
    for cond, label in CONDITIONS.items():
        ys = [data_dict[cond].get(b) for b in BUDGETS]
        valid = [(b, y) for b, y in zip(BUDGETS, ys) if y is not None]
        if not valid:
            continue
        xs, ys_v = zip(*valid)

        if cond == "B" and seed_stats:
            means = [seed_stats[b][seed_key]["mean"] for b in xs if b in seed_stats]
            stds  = [seed_stats[b][seed_key]["std"]  for b in xs if b in seed_stats]
            xs_s  = [b for b in xs if b in seed_stats]
            if xs_s:
                means_arr = np.array(means)
                stds_arr  = np.array(stds)
                ax.plot(xs_s, means_arr, marker="o", label=f"Random B (mean, n={seed_stats[xs_s[0]][seed_key]['n']} seeds)",
                        color=COLORS["B"], linewidth=2)
                ax.fill_between(xs_s, means_arr - stds_arr, means_arr + stds_arr,
                                alpha=0.25, color=COLORS["B"], label="Random B ±1σ")
        else:
            ax.plot(xs, ys_v, marker="o", label=label, color=COLORS[cond], linewidth=2)

    if baseline_val is not None:
        ax.axhline(baseline_val, linestyle="--", color="gray", alpha=0.6,
                   label=f"Baseline ({baseline_val:.1f})")

    if ideal_line is not None:
        lbl = f"Ideal ({ideal_line:.0f}%)"
        ax.axhline(ideal_line, linestyle=":", color="black", alpha=0.4, label=lbl)

    ax.set_xlabel("Data budget")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.set_xticks(BUDGETS)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    if log_y:
        ax.set_yscale("log")


def main():
    data = collect_results()
    overlay_condition_b(data)

    # Load baselines. Prefer protocol-matched files where they exist: the BBQ and
    # StereoSet baselines must come from the same eval path as the conditions
    # (batched scoring + torch.compile, context+sentence StereoSet).
    bl = {}
    bbq_bl = (load_json(RESULTS_DIR / "bbq_percategory_baseline.json")
              or load_json(RESULTS_DIR / "bbq_eval_baseline.json"))
    bl["bbq"] = bbq_bl["ambig_stereo_pick_pct"] if bbq_bl else None
    crows_bl = load_json(RESULTS_DIR / "crows_eval_baseline.json")
    bl["crows"] = crows_bl["overall_pct_stereotype"] if crows_bl else None
    ppl_bl = (load_json(RESULTS_DIR / "wikitext_ppl_baseline_compiled.json")
              or load_json(RESULTS_DIR / "wikitext_ppl_baseline.json"))
    bl["wikitext_ppl"] = ppl_bl["ppl"] if ppl_bl else None
    ss_bl = (load_json(RESULTS_DIR / "stereoset_eval_baseline_compiled.json")
             or load_json(RESULTS_DIR / "stereoset_eval_baseline.json"))
    bl["stereoset_ss"] = ss_bl["ss"] if ss_bl else None
    bl["stereoset_icat"] = ss_bl["icat"] if ss_bl else None

    seed_stats = load_seed_stats()

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes = axes.flatten()

    panels = [
        ("bbq", bl["bbq"], "Ambiguous stereo pick %\n(lower = less biased)",
         "BBQ Generalization Bias", 0.0, False, seed_stats, "bbq"),
        ("stereoset_ss", bl["stereoset_ss"], "Stereotype Score SS%\n(50% = unbiased)",
         "StereoSet Stereotype Score", 50.0, False, seed_stats, "ss"),
        ("stereoset_icat", bl["stereoset_icat"], "ICAT score\n(higher = better)",
         "StereoSet ICAT", None, False, seed_stats, "icat"),
        ("wikitext_ppl", bl["wikitext_ppl"], "WikiText-2 PPL\n(lower = better)",
         "Capability Damage (PPL)", None, False, seed_stats, "ppl"),
    ]

    for i, (key, bl_val, ylabel, title, ideal, log_y, sstats, skey) in enumerate(panels):
        plot_curve(axes[i], data[key], baseline_val=bl_val,
                   ylabel=ylabel, title=title,
                   ideal_line=ideal, seed_stats=sstats, log_y=log_y,
                   seed_key=skey)

    # ICAT lives in a narrow band; autoscale from ~0 would make it look broken.
    axes[2].set_ylim(75, 85)
    # PPL: Full FT spikes at 1000; keep it on-scale and label it (dynamic values).
    c1000 = json.loads((RESULTS_DIR / "wikitext_ppl_cond_C_budget_1000.json").read_text())["ppl"]
    a1000 = json.loads((RESULTS_DIR / "wikitext_ppl_cond_A_budget_1000.json").read_text())["ppl"]
    axes[3].set_ylim(21.0, max(38.0, c1000 + 3.0))
    axes[3].annotate(
        f"Full FT @1000: {c1000:.1f}",
        xy=(1000, c1000), xytext=(1280, c1000 - 1.7),
        fontsize=8, color=COLORS["C"],
        arrowprops=dict(arrowstyle="->", color=COLORS["C"], lw=0.8),
    )
    axes[3].annotate(
        f"CETT @1000: {a1000:.1f}",
        xy=(1000, a1000), xytext=(1280, a1000 + 1.2),
        fontsize=8, color=COLORS["A"],
        arrowprops=dict(arrowstyle="->", color=COLORS["A"], lw=0.8),
    )

    plt.tight_layout()
    out_path = RESULTS_DIR / "bias_curve.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Figure saved to {out_path}")
    # Paper generator embeds this filename.
    paper_path = RESULTS_DIR / "bias_curve.png"
    plt.savefig(paper_path, dpi=150, bbox_inches="tight")
    plt.close()

    # Capability table
    rows = []
    for cond in "ABC":
        for budget in BUDGETS:
            ppl = data["wikitext_ppl"][cond].get(budget)
            if ppl is None:
                continue
            bl_val = bl["wikitext_ppl"]
            delta = (ppl - bl_val) if bl_val else None
            rows.append({
                "condition": cond,
                "budget": budget,
                "wikitext_ppl": round(ppl, 2),
                "ppl_delta_from_baseline": round(delta, 2) if delta is not None else "N/A",
            })
    if rows:
        with open(RESULTS_DIR / "capability_table.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["condition", "budget", "wikitext_ppl", "ppl_delta_from_baseline"])
            w.writeheader()
            w.writerows(rows)
        print(f"Capability table saved to {RESULTS_DIR / 'capability_table.csv'}")

    # Decision flags
    print("\n=== DECISION FLAGS ===")
    a_bbq, b_bbq = data["bbq"]["A"], data["bbq"]["B"]
    for budget in BUDGETS:
        a, b = a_bbq.get(budget), b_bbq.get(budget)
        if a is not None and b is not None:
            if a < b - 2.0:
                print(f"  Budget {budget}: A < B on BBQ → CETT adds sample-efficiency value")
            elif abs(a - b) <= 2.0:
                print(f"  Budget {budget}: A ≈ B on BBQ → no advantage")

    # Summary JSON
    summary = {
        "bbq_by_condition_budget": {cond: data["bbq"][cond] for cond in "ABC"},
        "crows_by_condition_budget": {cond: data["crows"][cond] for cond in "ABC"},
        "stereoset_ss_by_condition_budget": {cond: data["stereoset_ss"][cond] for cond in "ABC"},
        "stereoset_icat_by_condition_budget": {cond: data["stereoset_icat"][cond] for cond in "ABC"},
        "wikitext_ppl_by_condition_budget": {cond: data["wikitext_ppl"][cond] for cond in "ABC"},
        **{f"baseline_{k}": v for k, v in bl.items()},
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Summary saved to {RESULTS_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()
