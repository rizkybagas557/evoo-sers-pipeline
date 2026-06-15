from collections import defaultdict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)


def majority_vote_vial(spektra_preds, spektra_probas, vial_ids):
    """Aggregate spectrum-level predictions to vial level via majority vote.

    Tie-break: argmax of mean class probabilities (soft voting).

    Returns
    -------
    vial_preds  : dict {vial_id: predicted_class}
    vial_probas : dict {vial_id: mean_proba_array}
    """
    groups = defaultdict(list)
    for pred, proba, vid in zip(spektra_preds, spektra_probas, vial_ids):
        groups[vid].append((pred, proba))

    vial_preds = {}
    vial_probas = {}
    for vid, items in groups.items():
        preds_arr = np.array([p for p, _ in items])
        probas_arr = np.array([pr for _, pr in items])
        mean_proba = probas_arr.mean(axis=0)

        classes, counts = np.unique(preds_arr, return_counts=True)
        max_count = counts.max()
        candidates = classes[counts == max_count]

        if len(candidates) == 1:
            vial_preds[vid] = int(candidates[0])
        else:
            # tie-break: argmax of mean probabilities
            vial_preds[vid] = int(np.argmax(mean_proba))

        vial_probas[vid] = mean_proba

    return vial_preds, vial_probas


def aggregate_regression_vial(spektra_preds, vial_ids):
    """Mean of spectrum-level regression predictions per vial.

    Returns
    -------
    vial_preds : dict {vial_id: mean_prediction}
    """
    groups = defaultdict(list)
    for pred, vid in zip(spektra_preds, vial_ids):
        groups[vid].append(pred)

    return {vid: float(np.mean(preds)) for vid, preds in groups.items()}


def compute_classification_metrics(
    y_true_vial,
    y_pred_vial,
    y_proba_vial=None,
    task_name="",
    class_names=None,
):
    """Compute classification metrics at vial level.

    accuracy is stored but not reported for imbalanced tasks (Task 1).

    Returns
    -------
    dict with keys: macro_f1, mcc, accuracy, confusion_matrix,
                    classification_report, and optionally auc_roc,
                    sensitivity, specificity.
    """
    y_true = np.asarray(y_true_vial)
    y_pred = np.asarray(y_pred_vial)

    metrics = {
        "task_name": task_name,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report": classification_report(
            y_true, y_pred, target_names=class_names, zero_division=0
        ),
    }

    # AUC-ROC only for binary tasks with probability estimates
    if y_proba_vial is not None:
        y_proba = np.asarray(y_proba_vial)
        n_classes = len(np.unique(y_true))
        if n_classes == 2:
            metrics["auc_roc"] = float(roc_auc_score(y_true, y_proba))
            ss = compute_sensitivity_specificity(y_true, y_pred)
            metrics["sensitivity"] = ss["sensitivity"]
            metrics["specificity"] = ss["specificity"]

    return metrics


def compute_youden_threshold(cv_proba_list, cv_true_list):
    """Find optimal decision threshold via Youden's J averaged over CV folds.

    Parameters
    ----------
    cv_proba_list : list of arrays — positive-class probabilities per fold
    cv_true_list  : list of arrays — true binary labels per fold

    Returns
    -------
    theta_star   : float — threshold maximising mean J across folds
    j_mean_dict  : dict {threshold: mean_J}
    """
    thresholds = np.linspace(0, 1, 200)
    j_per_threshold = np.zeros(len(thresholds))

    for k, (probas, trues) in enumerate(zip(cv_proba_list, cv_true_list)):
        probas = np.asarray(probas)
        trues = np.asarray(trues)
        for i, t in enumerate(thresholds):
            preds = (probas >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(
                trues, preds, labels=[0, 1]
            ).ravel()
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            j_per_threshold[i] += tpr + tnr - 1.0

    j_mean = j_per_threshold / len(cv_proba_list)
    theta_star = float(thresholds[np.argmax(j_mean)])
    j_mean_dict = {float(t): float(j) for t, j in zip(thresholds, j_mean)}

    return theta_star, j_mean_dict


def apply_threshold(y_proba_pos, theta_star):
    """Apply a scalar decision threshold to positive-class probabilities.

    Returns binary predictions: 1 if proba >= theta_star, else 0.
    """
    return (np.asarray(y_proba_pos) >= theta_star).astype(int)


def compute_sensitivity_specificity(y_true, y_pred):
    """Compute sensitivity (TPR) and specificity (TNR) for binary predictions.

    Returns
    -------
    dict with keys: sensitivity, specificity
    """
    tn, fp, fn, tp = confusion_matrix(
        np.asarray(y_true), np.asarray(y_pred), labels=[0, 1]
    ).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {"sensitivity": float(sensitivity), "specificity": float(specificity)}


def print_evaluation_report(metrics_dict, task_name, theta_star=None):
    """Print a structured evaluation report to stdout."""
    sep = "=" * 55
    print(sep)
    print(f"EVALUATION REPORT — {task_name}")
    print(sep)
    print(f"  MCC        : {metrics_dict.get('mcc', 'N/A'):.4f}")
    print(f"  Macro-F1   : {metrics_dict.get('macro_f1', 'N/A'):.4f}")

    if "auc_roc" in metrics_dict:
        print(f"  AUC-ROC    : {metrics_dict['auc_roc']:.4f}")

    if "sensitivity" in metrics_dict:
        print(f"  Sensitivity: {metrics_dict['sensitivity']:.4f}")
        print(f"  Specificity: {metrics_dict['specificity']:.4f}")

    if theta_star is not None:
        print(f"  theta*     : {theta_star:.4f}")

    print()
    print("  Confusion Matrix:")
    cm = metrics_dict.get("confusion_matrix")
    if cm is not None:
        for row in cm:
            print("    " + "  ".join(f"{v:4d}" for v in row))

    print()
    print("  Classification Report:")
    report = metrics_dict.get("classification_report", "")
    for line in report.splitlines():
        print("    " + line)

    print()
    print("  Note: accuracy not reported for highly imbalanced tasks.")
    print(sep)


# ─────────────────────────────────────────────────────────────
# UNIT TEST T5
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, "D:/evoo_sers_pipeline")

    print("=" * 55)
    print("UNIT TEST T5 — EVALUATION FUNCTIONS")
    print("=" * 55)

    # Test 1: Majority vote 8 vs 4
    preds  = np.array([1, 1, 1, 1, 1, 1, 1, 1,
                       0, 0, 0, 0])
    probas = np.array([[0.3, 0.7]] * 8 +
                      [[0.6, 0.4]] * 4)
    vids   = np.array(["EVOOB_A"] * 12)
    vp, vpr = majority_vote_vial(preds, probas, vids)
    test1 = vp["EVOOB_A"] == 1
    print(f"T5-1 Majority vote (8v4): "
          f"{'PASS' if test1 else 'FAIL'}")

    # Test 2: Tie-break soft voting
    preds_tie  = np.array([0, 0, 0, 0, 0, 0,
                           1, 1, 1, 1, 1, 1])
    probas_tie = np.array(
        [[0.6, 0.4]] * 6 + [[0.45, 0.55]] * 6)
    vids_tie   = np.array(["CO_A"] * 12)
    vp2, vpr2 = majority_vote_vial(preds_tie, probas_tie, vids_tie)
    expected = int(np.argmax(np.mean(probas_tie, axis=0)))
    test2 = vp2["CO_A"] == expected
    print(f"T5-2 Tie-break soft voting: "
          f"{'PASS' if test2 else 'FAIL'}")

    # Test 3: Classification metrics dict completeness
    y_true = np.array([0, 0, 1, 1, 1, 1, 1, 1])
    y_pred = np.array([0, 1, 1, 1, 1, 1, 0, 1])
    y_prob = np.array(
        [[0.8, 0.2], [0.4, 0.6],
         [0.1, 0.9], [0.2, 0.8],
         [0.15, 0.85], [0.1, 0.9],
         [0.55, 0.45], [0.2, 0.8]])
    metrics = compute_classification_metrics(
        y_true, y_pred, y_prob[:, 1],
        task_name="Test",
        class_names=["pure", "adulterated"])
    test3 = (
        "macro_f1" in metrics and
        "mcc" in metrics and
        "auc_roc" in metrics
    )
    print(f"T5-3 Metrik dict lengkap: "
          f"{'PASS' if test3 else 'FAIL'}")

    # Test 4: Youden's J threshold in [0, 1]
    cv_proba = [
        np.array([0.2, 0.8, 0.3, 0.9]),
        np.array([0.15, 0.75, 0.25, 0.85]),
    ]
    cv_true = [
        np.array([0, 1, 0, 1]),
        np.array([0, 1, 0, 1]),
    ]
    theta, j_scores = compute_youden_threshold(cv_proba, cv_true)
    test4 = 0 <= theta <= 1
    print(f"T5-4 Youden threshold range: "
          f"{'PASS' if test4 else 'FAIL'} "
          f"(theta*={theta:.3f})")

    # Test 5: Apply threshold
    proba_pos = np.array([0.3, 0.6, 0.8, 0.1, 0.5])
    theta_test = 0.5
    y_pred_thresh = apply_threshold(proba_pos, theta_test)
    expected_pred = np.array([0, 1, 1, 0, 1])
    test5 = np.array_equal(y_pred_thresh, expected_pred)
    print(f"T5-5 Apply threshold: "
          f"{'PASS' if test5 else 'FAIL'}")

    # Test 6: Sensitivity and Specificity values
    y_t = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    y_p = np.array([0, 0, 1, 1, 1, 1, 0, 1])
    ss = compute_sensitivity_specificity(y_t, y_p)
    sens_ok = abs(ss["sensitivity"] - 4 / 5) < 1e-10
    spec_ok = abs(ss["specificity"] - 2 / 3) < 1e-10
    test6 = sens_ok and spec_ok
    print(f"T5-6 Sensitivity={ss['sensitivity']:.3f} "
          f"Specificity={ss['specificity']:.3f}: "
          f"{'PASS' if test6 else 'FAIL'}")

    print()
    print("=" * 55)
    all_pass = all([test1, test2, test3, test4, test5, test6])
    if all_pass:
        print("SEMUA T5 PASS — evaluation.py")
        print("siap digunakan v")
    else:
        print("ADA T5 GAGAL — periksa output")
    print("=" * 55)
