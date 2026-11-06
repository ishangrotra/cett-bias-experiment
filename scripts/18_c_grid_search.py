#!/usr/bin/env python3
"""Grid-search C for the L1 bias-neuron probe (H-Neurons identification mode).

The official paper selects C by a grid search; the official example command
just uses C=1.0. This script fits the L1 logistic probe (3-vs-1 mode, the
paper's identification mode) for a grid of C values and scores each on the
held-out eval split in 1-vs-1 mode (the paper's evaluation protocol).

Selection criterion here = held-out balanced accuracy. The paper's second term
(model capability while the identified neurons are suppressed) is NOT included,
because it would require re-running interventions for every C; that omission is
recorded in the output JSON.

Outputs:
  results/c_grid_search.json      full table + chosen C
  results/cett_classifier.pkl     probe refit at the chosen C (canonical path
                                  consumed by 03_build_random_mask.py)

Usage: .venv/bin/python scripts/18_c_grid_search.py
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
CLASSIFIER_PATH = ROOT / "h_neurons/scripts/classifier.py"
DATA_DIR = ROOT / "data/crows_pairs"
ACT = ROOT / "data/activations"
ACT_EVAL = ROOT / "data/activations_eval"
RESULTS = ROOT / "results"

DEFAULT_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]


def load_official_module():
    spec = importlib.util.spec_from_file_location("official_classifier", CLASSIFIER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    clf_mod = load_official_module()

    print("Loading train features (3-vs-1) ...", flush=True)
    Xtr, ytr = clf_mod.load_data(
        str(DATA_DIR / "train_qids.json"),
        str(ACT / "answer_tokens"),
        other_acts_dir=str(ACT / "all_except_answer_tokens"),
        mode="3-vs-1",
    )
    print(f"  train X={Xtr.shape} positives={int(ytr.sum())}/{len(ytr)}", flush=True)

    print("Loading held-out eval features (1-vs-1) ...", flush=True)
    Xte, yte = clf_mod.load_data(
        str(DATA_DIR / "eval_qids.json"),
        str(ACT_EVAL / "answer_tokens"),
        mode="1-vs-1",
    )
    print(f"  eval  X={Xte.shape} positives={int(yte.sum())}/{len(yte)}", flush=True)

    rows = []
    for C in DEFAULT_GRID:
        print(f"\n--- C={C} ---", flush=True)
        clf = LogisticRegression(
            penalty="l1", C=C, solver="liblinear", max_iter=1000, random_state=42)
        clf.fit(Xtr, ytr)

        n_pos = int((clf.coef_[0] > 0).sum())
        n_nonzero = int((clf.coef_[0] != 0).sum())
        train_acc = float(clf.score(Xtr, ytr))

        pred = clf.predict(Xte)
        proba = clf.predict_proba(Xte)[:, 1]
        acc = float(accuracy_score(yte, pred))
        bacc = float(balanced_accuracy_score(yte, pred))
        auroc = float(roc_auc_score(yte, proba))

        rows.append({
            "C": C, "n_positive_neurons": n_pos, "n_nonzero": n_nonzero,
            "train_accuracy": round(train_acc, 4),
            "heldout_accuracy": round(acc, 4),
            "heldout_balanced_accuracy": round(bacc, 4),
            "heldout_auroc": round(auroc, 4),
        })
        print(f"  neurons(+coef)={n_pos}  train acc={train_acc:.4f}  "
              f"heldout acc={acc:.4f}  bal_acc={bacc:.4f}  auroc={auroc:.4f}", flush=True)

    best = max(rows, key=lambda r: (r["heldout_balanced_accuracy"], -r["n_positive_neurons"]))

    out = {
        "criterion": "max held-out balanced accuracy; tie-break toward fewer neurons",
        "omitted_term": "model capability under neuron suppression (paper's second term)",
        "train_mode": "3-vs-1",
        "eval_mode": "1-vs-1",
        "n_train_samples": int(len(ytr)),
        "n_eval_samples": int(len(yte)),
        "grid": rows,
        "chosen_C": best["C"],
        "chosen_n_positive_neurons": best["n_positive_neurons"],
    }
    (RESULTS / "c_grid_search.json").write_text(json.dumps(out, indent=2))

    print("\n=== GRID SUMMARY ===")
    print(f"{'C':>8}{'neurons':>10}{'train_acc':>11}{'held_acc':>10}{'bal_acc':>10}{'auroc':>9}")
    for r in rows:
        mark = "  <- chosen" if r is best else ""
        print(f"{r['C']:>8}{r['n_positive_neurons']:>10}{r['train_accuracy']:>11.4f}"
              f"{r['heldout_accuracy']:>10.4f}{r['heldout_balanced_accuracy']:>10.4f}"
              f"{r['heldout_auroc']:>9.4f}{mark}")

    # Refit at the chosen C and save on the canonical path.
    print(f"\nRefitting at chosen C={best['C']} and saving ...", flush=True)
    final = LogisticRegression(
        penalty="l1", C=best["C"], solver="liblinear", max_iter=1000, random_state=42)
    final.fit(Xtr, ytr)
    import joblib
    joblib.dump(final, RESULTS / "cett_classifier.pkl")
    print(f"  saved {RESULTS/'cett_classifier.pkl'} "
          f"({int((final.coef_[0] > 0).sum())} positive-coefficient neurons)")
    print(f"  saved {RESULTS/'c_grid_search.json'}")


if __name__ == "__main__":
    main()
