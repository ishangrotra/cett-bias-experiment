#!/usr/bin/env python3
"""Held-out evaluation of the CETT-identified neuron classifier (validation Step 1-2).

Loads the trained L1 classifier (results/cett_classifier.pkl) and evaluates it on
the held-out CrowS-Pairs eval split (data/crows_pairs/eval_qids.json +
data/activations_eval/answer_tokens) using the official 1-vs-1 evaluation mode.

This establishes whether the selected neurons are *predictive* of the target
behavior on questions the classifier never saw (correlational evidence).

Usage: .venv/bin/python scripts/13_eval_classifier_heldout.py
"""
import json
import os
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from tqdm import tqdm

RESULTS_DIR = Path("results")
CLASSIFIER_PATH = RESULTS_DIR / "cett_classifier.pkl"
TEST_IDS_PATH = Path("data/crows_pairs/eval_qids.json")
TEST_ACTS_DIR = Path("data/activations_eval/answer_tokens")
OUT_PATH = RESULTS_DIR / "classifier_heldout_eval.json"


def load_data_1v1(ids_path: Path, acts_dir: Path):
    """Mirror of h_neurons/scripts/classifier.py load_data in 1-vs-1 mode:
    False answer tokens = label 1, True answer tokens = label 0."""
    with open(ids_path) as f:
        id_map = json.load(f)

    X, y = [], []
    for qid in tqdm(id_map["f"], desc="Loading False Ans (Label 1)"):
        path = os.path.join(acts_dir, f"act_{qid}.npy")
        if os.path.exists(path):
            X.append(np.load(path).flatten())
            y.append(1)
    for qid in tqdm(id_map["t"], desc="Loading True Ans (Label 0)"):
        path = os.path.join(acts_dir, f"act_{qid}.npy")
        if os.path.exists(path):
            X.append(np.load(path).flatten())
            y.append(0)
    return np.array(X), np.array(y)


def main():
    print(f"Loading classifier: {CLASSIFIER_PATH}")
    clf = joblib.load(CLASSIFIER_PATH)
    n_selected = int(np.sum(clf.coef_[0] > 0))
    n_negative = int(np.sum(clf.coef_[0] < 0))
    print(f"Selected (positive-weight) neurons: {n_selected}, negative-weight: {n_negative}")

    X_test, y_test = load_data_1v1(TEST_IDS_PATH, TEST_ACTS_DIR)
    n_pos, n_neg = int(y_test.sum()), int((y_test == 0).sum())
    print(f"Held-out test set: {len(y_test)} samples ({n_pos} false / {n_neg} true)")

    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, preds)
    bal_acc = balanced_accuracy_score(y_test, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average="binary")
    auroc = roc_auc_score(y_test, probs)
    cm = confusion_matrix(y_test, preds).tolist()

    print("\n--- Held-out Test Results (1-vs-1) ---")
    print(f"Accuracy:          {acc:.4f}")
    print(f"Balanced accuracy: {bal_acc:.4f}")
    print(f"Precision:         {prec:.4f}")
    print(f"Recall:            {rec:.4f}")
    print(f"F1 Score:          {f1:.4f}")
    print(f"AUROC:             {auroc:.4f}")
    print(f"Confusion matrix [[TN, FP], [FN, TP]]: {cm}")

    result = {
        "classifier_path": str(CLASSIFIER_PATH),
        "test_ids_path": str(TEST_IDS_PATH),
        "test_acts_dir": str(TEST_ACTS_DIR),
        "eval_mode": "1-vs-1",
        "n_test_samples": int(len(y_test)),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "n_selected_neurons": n_selected,
        "metrics": {
            "accuracy": round(float(acc), 4),
            "balanced_accuracy": round(float(bal_acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "auroc": round(float(auroc), 4),
        },
        "confusion_matrix_tn_fp_fn_tp": cm,
    }
    OUT_PATH.write_text(json.dumps(result, indent=2))
    print(f"\nSaved to {OUT_PATH}")


if __name__ == "__main__":
    main()