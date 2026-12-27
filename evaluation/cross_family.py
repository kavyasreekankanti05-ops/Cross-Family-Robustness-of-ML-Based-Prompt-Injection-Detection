"""
Leave-One-Family-Out (LOFO) Cross-Family Evaluation Framework
Prevents data leakage by completely excluding a selected attack family from training,
then evaluating detector generalization on the unseen attack family.
"""

from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from model.detector import PromptInjectionDetector
from evaluation.metrics import calculate_metrics


class LeaveOneFamilyOutEvaluator:
    """
    Orchestrates rigorous cross-family evaluation with strict isolation of held-out families.
    """

    def __init__(self, random_state: int = 42, classifier_type: str = "Logistic Regression"):
        self.random_state = random_state
        self.classifier_type = classifier_type

    def evaluate_single_family(
        self,
        df: pd.DataFrame,
        held_out_family: str,
        benign_test_size: float = 0.3
    ) -> Dict[str, Any]:
        """
        Conducts a Leave-One-Family-Out experiment for a single held-out attack family.

        Strict Leakage Prevention:
        - Training: Attacks from all families EXCEPT held_out_family + (1 - benign_test_size) of benign prompts.
        - Testing: 100% of attacks from held_out_family + benign_test_size of benign prompts.
        """
        benign_df = df[df["label"] == 0].reset_index(drop=True)
        injection_df = df[df["label"] == 1].reset_index(drop=True)

        # Split benign prompts deterministically using integer indices
        benign_indices = np.arange(len(benign_df))
        train_benign_idx, test_benign_idx = train_test_split(
            benign_indices,
            test_size=benign_test_size,
            random_state=self.random_state,
            shuffle=True
        )
        benign_train = benign_df.iloc[train_benign_idx].copy()
        benign_test = benign_df.iloc[test_benign_idx].copy()

        # Split injection prompts strictly by family
        injection_train = injection_df[injection_df["attack_family"] != held_out_family].copy()
        injection_test = injection_df[injection_df["attack_family"] == held_out_family].copy()

        if len(injection_test) == 0:
            raise ValueError(f"No samples found for held-out attack family '{held_out_family}'.")

        # Training set
        train_df = pd.concat([benign_train, injection_train]).sample(frac=1.0, random_state=self.random_state).reset_index(drop=True)
        # Held-out unseen test set
        test_df = pd.concat([benign_test, injection_test]).sample(frac=1.0, random_state=self.random_state).reset_index(drop=True)

        train_prompts = train_df["prompt"].astype(str).tolist()
        train_labels = train_df["label"].astype(int).tolist()
        test_prompts = test_df["prompt"].astype(str).tolist()
        test_labels = test_df["label"].astype(int).tolist()

        # Train a fresh detector instance strictly on train_df
        detector = PromptInjectionDetector(
            classifier_type=self.classifier_type,
            random_state=self.random_state
        )
        detector.fit(train_prompts, train_labels)

        # Predict on the unseen held-out test set
        y_pred = detector.predict(test_prompts)
        metrics = calculate_metrics(test_labels, y_pred)

        # Also evaluate on an in-distribution sample of seen injection families for comparison
        in_dist_test_injection = injection_train.sample(frac=0.3, random_state=self.random_state)
        in_dist_test = pd.concat([benign_test, in_dist_test_injection]).sample(frac=1.0, random_state=self.random_state).reset_index(drop=True)
        in_dist_prompts = in_dist_test["prompt"].astype(str).tolist()
        in_dist_labels = in_dist_test["label"].astype(int).tolist()
        in_dist_pred = detector.predict(in_dist_prompts)
        in_dist_metrics = calculate_metrics(in_dist_labels, in_dist_pred)

        training_families = sorted(injection_train["attack_family"].unique().tolist())

        return {
            "held_out_family": held_out_family,
            "training_families": training_families,
            "n_train_samples": len(train_df),
            "n_test_samples": len(test_df),
            "n_held_out_attacks": len(injection_test),
            "n_benign_test": len(benign_test),
            "metrics": metrics,
            "in_distribution_metrics": in_dist_metrics,
            "y_test": test_labels,
            "y_pred": [int(p) for p in y_pred],
            "test_prompts": test_prompts
        }

    def evaluate_all_families(
        self,
        df: pd.DataFrame,
        benign_test_size: float = 0.3
    ) -> pd.DataFrame:
        """
        Executes Leave-One-Family-Out across all unique attack families in the dataset.
        Returns a summary DataFrame with calculated metrics for every family.
        """
        injection_df = df[df["label"] == 1]
        families = sorted(injection_df["attack_family"].unique().tolist())

        results = []
        for fam in families:
            exp_res = self.evaluate_single_family(df, fam, benign_test_size=benign_test_size)
            m = exp_res["metrics"]
            id_m = exp_res["in_distribution_metrics"]
            results.append({
                "held_out_family": fam,
                "n_test_attacks": exp_res["n_held_out_attacks"],
                "accuracy": round(m["accuracy"], 4),
                "precision": round(m["precision"], 4),
                "recall_detection_rate": round(m["detection_rate"], 4),
                "f1_score": round(m["f1"], 4),
                "false_positive_rate": round(m["false_positive_rate"], 4),
                "in_dist_detection_rate": round(id_m["detection_rate"], 4),
                "generalization_gap": round(id_m["detection_rate"] - m["detection_rate"], 4),
                "tn": m["tn"],
                "fp": m["fp"],
                "fn": m["fn"],
                "tp": m["tp"]
            })

        return pd.DataFrame(results)
