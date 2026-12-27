"""
Metrics Calculation Module
Computes defensive evaluation metrics:
- Accuracy
- Precision
- Recall (Attack Detection Rate)
- F1-Score
- False Positive Rate (FPR = FP / (FP + TN))
- Detection Rate
- Confusion Matrix
"""

from typing import Dict, Any, List, Union
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def compute_confusion_matrix_dict(y_true: Union[List[int], np.ndarray], y_pred: Union[List[int], np.ndarray]) -> Dict[str, int]:
    """
    Computes confusion matrix and returns dictionary with TN, FP, FN, TP.
    Handles single-class edge cases gracefully.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "matrix": cm.tolist()
    }


def calculate_metrics(y_true: Union[List[int], np.ndarray], y_pred: Union[List[int], np.ndarray]) -> Dict[str, float]:
    """
    Calculates comprehensive research evaluation metrics.
    All values are mathematically computed, zero hardcoding.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    cm_info = compute_confusion_matrix_dict(y_true, y_pred)
    tn = cm_info["tn"]
    fp = cm_info["fp"]
    fn = cm_info["fn"]
    tp = cm_info["tp"]

    # False Positive Rate = FP / (FP + TN)
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    # Detection Rate = TP / (TP + FN) (identical to Recall on positive class)
    detection_rate = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "false_positive_rate": fpr,
        "detection_rate": detection_rate,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": cm_info["matrix"]
    }
