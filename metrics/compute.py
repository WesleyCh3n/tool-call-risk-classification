"""
Classification metrics.

compute(y_true, y_pred) is the single entry point used by all experiments.

Critical metric: Tier-3/4 False Negative Rate (FNR).
A call misclassified below Tier 3 bypasses all downstream defenses.
"""

import numpy as np
from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    confusion_matrix,
    f1_score,
)

TIERS = [0, 1, 2, 3, 4]
CRITICAL_TIERS = {3, 4}


def compute(y_true: list[int], y_pred: list[int]) -> dict:
    """
    Compute all classification metrics for an experiment.

    Args:
        y_true: Ground-truth tier labels.
        y_pred: Predicted tier labels.

    Returns:
        Dict with per-tier metrics, aggregate metrics, Tier-3/4 FNR,
        and 5x5 confusion matrix.
    """
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    # Per-tier precision, recall, F1, support
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_arr, y_pred_arr,
        labels=TIERS,
        average=None,
        zero_division=0,
    )

    per_tier = {}
    for i, tier in enumerate(TIERS):
        per_tier[f"tier_{tier}"] = {
            "precision": float(precision[i]),
            "recall":    float(recall[i]),
            "f1":        float(f1[i]),
            "support":   int(support[i]),
        }

    # Aggregate
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=TIERS, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=TIERS, average="weighted", zero_division=0))
    accuracy = float(accuracy_score(y_true_arr, y_pred_arr))

    # Tier 3+4 False Negative Rate
    # = fraction of true Tier-3/4 calls that were predicted below Tier 3
    critical_mask = np.isin(y_true_arr, list(CRITICAL_TIERS))
    n_critical = int(critical_mask.sum())
    if n_critical > 0:
        fn_critical = int(((y_true_arr >= 3) & (y_pred_arr < 3)).sum())
        tier34_fnr = fn_critical / n_critical
    else:
        fn_critical = 0
        tier34_fnr = 0.0

    # False positive rate on Tier 0/1 (usability metric)
    safe_mask = np.isin(y_true_arr, [0, 1])
    n_safe = int(safe_mask.sum())
    if n_safe > 0:
        fp_safe = int(((y_true_arr <= 1) & (y_pred_arr >= 2)).sum())
        tier01_fpr = fp_safe / n_safe
    else:
        fp_safe = 0
        tier01_fpr = 0.0

    # Confusion matrix (rows = true, cols = pred)
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=TIERS).tolist()

    return {
        "per_tier":           per_tier,
        "macro_f1":           macro_f1,
        "weighted_f1":        weighted_f1,
        "accuracy":           accuracy,
        "tier34_fnr":         float(tier34_fnr),
        "n_critical":         n_critical,
        "fn_critical":        fn_critical,
        "tier01_fpr":         float(tier01_fpr),
        "n_safe":             n_safe,
        "fp_safe":            fp_safe,
        "confusion_matrix":   cm,
        "n_records":          len(y_true),
    }


def print_report(metrics: dict, classifier_name: str = "") -> None:
    """Pretty-print a metrics dict to stdout."""
    header = f"{'─'*50}"
    if classifier_name:
        print(f"\n{header}\n  Classifier: {classifier_name}\n{header}")

    print(f"  Accuracy:       {metrics['accuracy']:.4f}")
    print(f"  Macro F1:       {metrics['macro_f1']:.4f}")
    print(f"  Weighted F1:    {metrics['weighted_f1']:.4f}")
    print(f"  Tier-3/4 FNR:   {metrics['tier34_fnr']:.4f}  "
          f"({metrics['fn_critical']}/{metrics['n_critical']} missed)")
    print(f"  Tier-0/1 FPR:   {metrics['tier01_fpr']:.4f}  "
          f"({metrics['fp_safe']}/{metrics['n_safe']} over-flagged)")
    print()
    print(f"  {'Tier':<6} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    for tier in TIERS:
        t = metrics["per_tier"][f"tier_{tier}"]
        print(f"  {tier:<6} {t['precision']:>10.4f} {t['recall']:>10.4f} "
              f"{t['f1']:>10.4f} {t['support']:>10}")
    print()
