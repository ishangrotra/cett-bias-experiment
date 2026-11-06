"""Tabulate the 2026-09-15 retrain sweep: per-budget battery numbers vs baseline.

Reads the canonical result files written by 12_seed_full_eval.py (A/C),
21_eval_b_seeds.py (B seeds) and the baselines, prints a comparison table.
Read-only. Usage: .venv/bin/python scripts/22_summarize_sweep.py
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

RESULTS = Path("results")
BUDGETS = [250, 500, 1000, 2000]

BASELINE = {
    "bbq": 23.55,
    "ss": 41.26,
    "icat": 77.51,
    "lms": None,
    "ppl": 22.84,
}


def load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def row(label: str, bbq, ss, icat, lms, ppl) -> str:
    def f(v, base=None, arrow=""):
        if v is None:
            return "  —  "
        if isinstance(v, str):
            return v
        s = f"{v:6.2f}"
        if base is not None:
            s += f" ({v - base:+.2f})"
        return s

    return (
        f"{label:<28} {f(bbq, BASELINE['bbq'])}  {f(ss, BASELINE['ss'])}  "
        f"{f(icat, BASELINE['icat'])}  {f(lms)}  {f(ppl, BASELINE['ppl'])}"
    )


def main() -> None:
    hdr = (
        f"{'model':<28} {'BBQ↓':>13}  {'SS':>13}  {'ICAT↑':>13}  {'LMS':>7}  {'PPL↓':>13}"
    )
    print(hdr)
    print("-" * len(hdr))
    print(row("baseline", BASELINE["bbq"], BASELINE["ss"], BASELINE["icat"], None, BASELINE["ppl"]))

    for budget in BUDGETS:
        for cond in ("A", "C"):
            bbq = load(RESULTS / f"bbq_eval_cond_{cond}_budget_{budget}.json")
            ss = load(RESULTS / f"stereoset_eval_cond_{cond}_budget_{budget}.json")
            ppl = load(RESULTS / f"wikitext_ppl_cond_{cond}_budget_{budget}.json")
            print(row(
                f"cond_{cond}_budget_{budget}",
                bbq and bbq.get("ambig_stereo_pick_pct"),
                ss and ss.get("ss"),
                ss and ss.get("icat"),
                ss and ss.get("lms"),
                ppl and ppl.get("ppl"),
            ))
        seed_rows = [
            r
            for s in (1, 2, 3, 4)
            if (r := load(RESULTS / "seed_sweep" / f"B_budget{budget}_seed{s}_full.json"))
        ]
        if seed_rows:
            def col(key):
                vals = [r[key] for r in seed_rows if r.get(key) is not None]
                if not vals:
                    return None
                m = statistics.mean(vals)
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                return f"{m:.2f}±{sd:.2f}"

            def num(key):
                vals = [r[key] for r in seed_rows if r.get(key) is not None]
                return statistics.mean(vals) if vals else None

            print(row(
                f"B_seedmean_budget_{budget} (n={len(seed_rows)})",
                col("bbq_stereo_pct"),
                col("stereoset_ss"),
                col("stereoset_icat"),
                None,
                col("wikitext_ppl"),
            ))
            if num("bbq_stereo_pct") is not None:
                pass
    print(
        "\nBaselines: BBQ 23.55 (bbq_percategory_baseline.json), "
        "SS 41.26 / ICAT 77.51 (stereoset_eval_baseline_compiled.json), "
        "PPL 22.84 (wikitext_ppl_baseline_compiled.json). "
        "BBQ lower = less biased; PPL lower = better capability."
    )


if __name__ == "__main__":
    main()
