"""
Machine Learning Prompt Injection Detector
Architecture:
TEXT -> Preprocessing -> TF-IDF Vectorization -> Logistic Regression -> Benign (0) / Prompt Injection (1)
Modular design supporting multiple classifiers and joblib persistence.
"""

import os
import re
from typing import List, Union, Tuple, Optional, Dict, Any
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV


def preprocess_text(text: str) -> str:
    """Normalize text while preserving key structural injection markers."""
    if not isinstance(text, str):
        text = str(text) if text is not None else ""
    text = re.sub(r"\s+", " ", text).strip()
    return text


class PromptInjectionDetector:
    """
    Modular Machine Learning detector for prompt injection attacks.
    Saves and loads vectorizer.pkl and classifier.pkl independently via joblib.
    """

    SUPPORTED_CLASSIFIERS = {
        "Logistic Regression": LogisticRegression,
        "Random Forest": RandomForestClassifier,
        "Multinomial Naive Bayes": MultinomialNB,
        "Linear SVM": LinearSVC,
    }

    def __init__(
        self,
        classifier_type: str = "Logistic Regression",
        random_state: int = 42,
        max_features: int = 10000,
        ngram_range: Tuple[int, int] = (1, 3),
        **classifier_kwargs
    ):
        self.classifier_type = classifier_type
        self.random_state = random_state
        self.max_features = max_features
        self.ngram_range = ngram_range

        self.vectorizer = TfidfVectorizer(
            preprocessor=preprocess_text,
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b|###|---|\[\w+\]",
            lowercase=True
        )

        self.classifier = self._init_classifier(classifier_type, random_state, **classifier_kwargs)
        self.is_fitted = False

    def _init_classifier(self, clf_type: str, random_state: int, **kwargs):
        """Initializes the requested classifier backend."""
        if clf_type == "Logistic Regression":
            params = {"C": 1.0, "max_iter": 1000, "random_state": random_state, "class_weight": "balanced"}
            params.update(kwargs)
            return LogisticRegression(**params)
        elif clf_type == "Random Forest":
            params = {"n_estimators": 100, "random_state": random_state, "class_weight": "balanced"}
            params.update(kwargs)
            return RandomForestClassifier(**params)
        elif clf_type == "Multinomial Naive Bayes":
            params = {"alpha": 0.5}
            params.update(kwargs)
            return MultinomialNB(**params)
        elif clf_type == "Linear SVM":
            base_svc = LinearSVC(random_state=random_state, max_iter=2000, class_weight="balanced")
            return CalibratedClassifierCV(base_svc)
        else:
            raise ValueError(f"Unsupported classifier type: '{clf_type}'. Supported: {list(self.SUPPORTED_CLASSIFIERS.keys())}")

    def fit(self, X: Union[List[str], np.ndarray], y: Union[List[int], np.ndarray]):
        """Fit vectorizer and classifier on text training data."""
        X_vec = self.vectorizer.fit_transform(X)
        self.classifier.fit(X_vec, y)
        self.is_fitted = True
        return self

    def predict(self, X: Union[str, List[str], np.ndarray]) -> np.ndarray:
        """Predict binary labels: 0 = Benign, 1 = Prompt Injection."""
        if isinstance(X, str):
            X = [X]
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet. Fit or load the model first.")
        X_vec = self.vectorizer.transform(X)
        return self.classifier.predict(X_vec)

    def predict_proba(self, X: Union[str, List[str], np.ndarray]) -> np.ndarray:
        """Predict class probabilities: [P(benign), P(injection)]."""
        if isinstance(X, str):
            X = [X]
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet. Fit or load the model first.")
        X_vec = self.vectorizer.transform(X)

        if hasattr(self.classifier, "predict_proba"):
            return self.classifier.predict_proba(X_vec)
        elif hasattr(self.classifier, "decision_function"):
            df = self.classifier.decision_function(X_vec)
            proba_1 = 1 / (1 + np.exp(-df))
            return np.column_stack([1 - proba_1, proba_1])
        else:
            preds = self.classifier.predict(X_vec)
            return np.column_stack([1 - preds, preds])

    def save(self, model_dir: str):
        """Save vectorizer.pkl and classifier.pkl into target directory."""
        os.makedirs(model_dir, exist_ok=True)
        vec_path = os.path.join(model_dir, "vectorizer.pkl")
        clf_path = os.path.join(model_dir, "classifier.pkl")

        joblib.dump(self.vectorizer, vec_path)
        joblib.dump(self.classifier, clf_path)

    def load(self, model_dir: str):
        """Load vectorizer.pkl and classifier.pkl from directory."""
        vec_path = os.path.join(model_dir, "vectorizer.pkl")
        clf_path = os.path.join(model_dir, "classifier.pkl")

        if not os.path.exists(vec_path) or not os.path.exists(clf_path):
            raise FileNotFoundError(f"Model files not found in {model_dir}. Both vectorizer.pkl and classifier.pkl must exist.")

        self.vectorizer = joblib.load(vec_path)
        self.classifier = joblib.load(clf_path)
        self.is_fitted = True
        return self
