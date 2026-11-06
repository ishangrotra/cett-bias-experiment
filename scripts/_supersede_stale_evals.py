"""Move eval artifacts that predate the 2026-09-14/15 checkpoint retrain to _superseded.

Guard: a file is only moved if its mtime is older than the first retrained
checkpoint (2026-09-14 22:55). Nothing is deleted. An accounting README is
written in the destination.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DEST = RESULTS / "_superseded" / "stale_evals_vs_2026-09-15_retrain"
CUTOFF = time.mktime(time.strptime("2026-09-14 22:00", "%Y-%m-%d %H:%M"))

GLOBS = [
    "results/bbq_eval_cond_*.json",
    "results/bbq_percategory_cond_*.json",
    "results/bbq_percategory_B_seed*.json",
    "results/ner_eval_cond_*.json",
    "results/stereoset_eval_cond_*.json",
    "results/wikitext_ppl_cond_*.json",
    "results/wino_eval_cond_*.json",
    "results/crows_eval_cond_*.json",
    "results/seed_sweep/B_budget*_seed*_full.json",
    "results/seed_sweep/multi_seed_summary.json",
]

DEST.mkdir(parents=True, exist_ok=True)
moved = []
for pattern in GLOBS:
    for f in sorted(ROOT.glob(pattern)):
        mtime = f.stat().st_mtime
        if mtime >= CUTOFF:
            print(f"KEEP  (newer than cutoff) {f.relative_to(ROOT)}")
            continue
        target = DEST / f.relative_to(RESULTS)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(f), str(target))
        moved.append((str(f.relative_to(RESULTS)), time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime))))
        print(f"MOVE  {f.relative_to(RESULTS)}")

readme = ["# Stale eval artifacts (superseded 2026-09-15)", "",
          "All checkpoints were retrained on 2026-09-14/15 with the new-generation",
          "CETT mask (68 neurons from the 4,828-sample extraction, see",
          "results/cett_mask.json and results/c_grid_search.json). Every eval file",
          "below was produced from the OLD checkpoints (mtimes 2026-06-27..2026-09-11),",
          "so its numbers do not describe the models on disk. Each file was moved",
          "(not deleted) with its original mtime:", ""]
for name, ts in moved:
    readme.append(f"- `{name}` (mtime {ts})")
readme += ["", "Baselines were kept: the base model (Qwen/Qwen3-0.6B) is unchanged.",
           "Regenerate all cond_* / seed evals via scripts/20_eval_sweep_2026-09-15.sh."]
(DEST / "README.md").write_text("\n".join(readme) + "\n")
print(f"\n{len(moved)} files moved to {DEST.relative_to(ROOT)}")
