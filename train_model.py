"""
Model Training Script
Trains the TF-IDF + Logistic Regression detector completely from scratch
and serializes model/vectorizer.pkl and model/classifier.pkl via joblib.
"""

import os
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from model.detector import PromptInjectionDetector
from evaluation.metrics import calculate_metrics


def train_and_save_model(
    data_path: str = "data/dataset.csv",
    model_dir: str = "model",
    test_size: float = 0.25,
    random_state: int = 42,
    classifier_type: str = "Logistic Regression"
):
    """Loads dataset, trains model, calculates validation metrics, and persists artifacts."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at '{data_path}'. Run 'python generate_dataset.py' first.")

    print(f"Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)

    # Use base clean samples for baseline training
    train_slice = df[df["transformation_type"] == "none"] if "none" in df["transformation_type"].values else df
    print(f"Training using {len(train_slice)} base benchmark samples ({len(train_slice[train_slice['label']==1])} injections, {len(train_slice[train_slice['label']==0])} benign).")

    # Convert to standard Python lists to ensure 100% compatibility across pandas versions
    prompts = train_slice["prompt"].astype(str).tolist()
    labels = train_slice["label"].astype(int).tolist()

    indices = np.arange(len(prompts))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=labels
    )

    X_train = [prompts[i] for i in train_idx]
    y_train = [labels[i] for i in train_idx]
    X_val = [prompts[i] for i in val_idx]
    y_val = [labels[i] for i in val_idx]

    print(f"\nInitializing {classifier_type} with TF-IDF Vectorizer...")
    detector = PromptInjectionDetector(
        classifier_type=classifier_type,
        random_state=random_state
    )

    print("Fitting model...")
    detector.fit(X_train, y_train)

    print("Evaluating on in-distribution holdout validation split...")
    y_pred = detector.predict(X_val)
    metrics = calculate_metrics(y_val, y_pred)

    print("\n--- Model Validation Metrics ---")
    print(f"Accuracy:            {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision:           {metrics['precision'] * 100:.2f}%")
    print(f"Recall (Detection):  {metrics['recall'] * 100:.2f}%")
    print(f"F1-Score:            {metrics['f1'] * 100:.2f}%")
    print(f"False Positive Rate: {metrics['false_positive_rate'] * 100:.2f}%")
    print(f"Confusion Matrix:    TN={metrics['tn']}, FP={metrics['fp']}, FN={metrics['fn']}, TP={metrics['tp']}")

    print(f"\nPersisting model components to directory: '{model_dir}'...")
    os.makedirs(model_dir, exist_ok=True)
    detector.save(model_dir)

    vec_file = os.path.join(model_dir, "vectorizer.pkl")
    clf_file = os.path.join(model_dir, "classifier.pkl")

    if os.path.exists(vec_file) and os.path.exists(clf_file):
        print(f" [OK] Saved: {vec_file} ({os.path.getsize(vec_file):,} bytes)")
        print(f" [OK] Saved: {clf_file} ({os.path.getsize(clf_file):,} bytes)")
    else:
        raise RuntimeError("Failed to verify saved model files.")

    return detector, metrics


def main():
    parser = argparse.ArgumentParser(description="Train Prompt Injection ML Detector.")
    parser.add_argument("--data", type=str, default="data/dataset.csv", help="Path to input dataset.")
    parser.add_argument("--model_dir", type=str, default="model", help="Directory to save vectorizer.pkl and classifier.pkl.")
    parser.add_argument("--test_size", type=float, default=0.25, help="Validation split proportion.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--classifier", type=str, default="Logistic Regression", choices=["Logistic Regression", "Random Forest", "Multinomial Naive Bayes", "Linear SVM"], help="Classifier type.")

    args = parser.parse_args()

    train_and_save_model(
        data_path=args.data,
        model_dir=args.model_dir,
        test_size=args.test_size,
        random_state=args.seed,
        classifier_type=args.classifier
    )


if __name__ == "__main__":
    main()
