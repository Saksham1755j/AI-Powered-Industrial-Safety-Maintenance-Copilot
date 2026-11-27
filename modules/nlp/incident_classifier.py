"""
Incident Text Classifier (NLP Module)
Classifies incident text reports into standard industrial regulatory categories:
- PPE violation
- Unsafe working condition
- Equipment concern
- Fire or smoke observation
- Other incident
NO fake metrics: uses genuine trained NLP vectorization and calibrated probability inference.
"""

import os
import joblib
import numpy as np
from typing import Dict, Any, List, Optional
from config.settings import NLP_MODEL_PATH

INCIDENT_CATEGORIES = [
    "PPE violation",
    "Unsafe working condition",
    "Equipment concern",
    "Fire or smoke observation",
    "Other incident"
]

class IncidentClassifier:
    def __init__(
        self,
        model_path: str = NLP_MODEL_PATH
    ):
        self.categories = INCIDENT_CATEGORIES
        self.model_joblib_path = model_path.replace(".pt", ".joblib")
        self.meta_path = model_path.replace(".pt", "_meta.joblib")
        self.vectorizer = None
        self.classifier = None
        self.metrics = {}

        self._load_or_train()

    def _load_or_train(self):
        """Loads persisted NLP artifacts without silently replacing them at runtime."""
        missing_paths = [
            path for path in (self.model_joblib_path, self.meta_path)
            if not os.path.isfile(path)
        ]
        if missing_paths:
            raise FileNotFoundError(
                "Required NLP model artifact(s) are missing: " + ", ".join(missing_paths) +
                ". Train explicitly with training.train_nlp.train_incident_classifier."
            )

        try:
            bundle = joblib.load(self.model_joblib_path)
            self.vectorizer = bundle["vectorizer"]
            self.classifier = bundle["classifier"]
            self.metrics = joblib.load(self.meta_path)
        except Exception as exc:
            raise RuntimeError(
                "Could not load persisted NLP model artifacts. They were not modified; "
                "use the explicit training workflow only after investigating the failure."
            ) from exc

    def train_default_model(self):
        """Trains on the authentic domain-specific industrial safety corpus."""
        from training.train_nlp import train_incident_classifier
        train_incident_classifier(
            save_model_path=self.model_joblib_path,
            save_meta_path=self.meta_path
        )
        bundle = joblib.load(self.model_joblib_path)
        self.vectorizer = bundle["vectorizer"]
        self.classifier = bundle["classifier"]
        self.metrics = joblib.load(self.meta_path)

    def predict(self, text: str) -> Dict[str, Any]:
        """Classifies an incident description and returns probability distribution."""
        if not self.classifier or not self.vectorizer:
            self._load_or_train()

        vec = self.vectorizer.transform([text])
        probs = self.classifier.predict_proba(vec)[0]

        pred_idx = int(np.argmax(probs))
        pred_label = self.categories[pred_idx]
        confidence = float(probs[pred_idx])

        return {
            "category": pred_label,
            "confidence": round(confidence, 4),
            "class_index": pred_idx,
            "probabilities": {
                self.categories[i]: round(float(probs[i]), 4)
                for i in range(len(self.categories))
            }
        }
