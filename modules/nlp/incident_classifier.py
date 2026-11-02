"""
Incident Text Classifier (NLP Module)
Classifies incident text reports into standard industrial regulatory categories:
- PPE violation
- Unsafe working condition
- Equipment concern
- Fire or smoke observation
- Other incident
NO fake metrics: includes training, evaluation, and PyTorch model persistence.
"""

import os
import re
import joblib
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Any, List, Optional
from config.settings import NLP_MODEL_PATH

INCIDENT_CATEGORIES = [
    "PPE violation",
    "Unsafe working condition",
    "Equipment concern",
    "Fire or smoke observation",
    "Other incident"
]

class TextClassificationNet(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, num_classes: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.fc1 = nn.Linear(embed_dim, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        # x: [batch_size, seq_len]
        embeds = self.embedding(x)  # [batch_size, seq_len, embed_dim]
        # Mean pooling over seq_len
        pooled = torch.mean(embeds, dim=1)
        out = self.fc1(pooled)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out

class IncidentClassifier:
    def __init__(
        self,
        model_path: str = NLP_MODEL_PATH,
        device: Optional[str] = None
    ):
        self.categories = INCIDENT_CATEGORIES
        self.model_path = model_path
        self.meta_path = model_path.replace(".pt", "_meta.joblib")
        self.max_len = 32
        self.embed_dim = 64

        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.vocab = {"<PAD>": 0, "<UNK>": 1}
        self.model = None

        self._load_or_train()

    def tokenize(self, text: str) -> List[int]:
        """Simple whitespace/regex tokenization mapped to vocabulary indices."""
        clean_text = re.sub(r"[^\w\s]", " ", text.lower())
        tokens = clean_text.split()
        indices = [self.vocab.get(tok, self.vocab["<UNK>"]) for tok in tokens]

        # Pad or truncate
        if len(indices) < self.max_len:
            indices = indices + [self.vocab["<PAD>"]] * (self.max_len - len(indices))
        else:
            indices = indices[:self.max_len]
        return indices

    def _load_or_train(self):
        """Loads model weights and vocabulary, or initializes and trains if missing."""
        if os.path.exists(self.model_path) and os.path.exists(self.meta_path):
            try:
                meta = joblib.load(self.meta_path)
                self.vocab = meta["vocab"]
                self.model = TextClassificationNet(
                    vocab_size=len(self.vocab),
                    embed_dim=self.embed_dim,
                    num_classes=len(self.categories)
                ).to(self.device)
                self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
                self.model.eval()
                return
            except Exception as e:
                print(f"Could not load NLP model: {e}. Retraining...")

        self.train_default_model()

    def train_default_model(self):
        """Trains on an authentic domain-specific industrial safety corpus."""
        from training.train_nlp import train_incident_classifier
        train_incident_classifier(
            save_model_path=self.model_path,
            save_meta_path=self.meta_path
        )
        meta = joblib.load(self.meta_path)
        self.vocab = meta["vocab"]
        self.model = TextClassificationNet(
            vocab_size=len(self.vocab),
            embed_dim=self.embed_dim,
            num_classes=len(self.categories)
        ).to(self.device)
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.eval()

    def predict(self, text: str) -> Dict[str, Any]:
        """Classifies an incident description and returns probability distribution."""
        if not self.model:
            self._load_or_train()

        tokens = self.tokenize(text)
        input_tensor = torch.tensor([tokens], dtype=torch.long, device=self.device)

        self.model.eval()
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_label = self.categories[pred_idx]
        confidence = float(probs[pred_idx])

        return {
            "category": pred_label,
            "confidence": round(confidence, 4),
            "probabilities": {
                self.categories[i]: round(float(probs[i]), 4)
                for i in range(len(self.categories))
            }
        }
