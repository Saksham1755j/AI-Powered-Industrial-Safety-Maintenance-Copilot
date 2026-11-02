"""
MobileNetV2 Equipment Condition Classifier
Implements transfer learning with PyTorch for industrial defect classification.
"""

import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
from typing import Dict, Any, List, Optional
from config.settings import CLASSIFIER_MODEL_PATH

EQUIPMENT_CLASSES = [
    "Normal Operating Equipment",
    "Mechanical Wear / Surface Defect",
    "Overheating / Thermal Scorch",
    "Structural Crack / Fatigue Breakdown"
]

class EquipmentClassifier:
    def __init__(
        self,
        model_path: str = CLASSIFIER_MODEL_PATH,
        num_classes: int = len(EQUIPMENT_CLASSES),
        device: Optional[str] = None
    ):
        self.num_classes = num_classes
        self.model_path = model_path
        self.classes = EQUIPMENT_CLASSES

        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Standard ImageNet pre-processing transform
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.model = self._build_model()
        self._load_weights_if_available()

    def _build_model(self) -> nn.Module:
        """Constructs MobileNetV2 architecture with custom classification head."""
        try:
            model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        except Exception:
            # Fallback to initialized weights if network unavailable
            model = models.mobilenet_v2(weights=None)

        # Freeze early feature layers
        for param in model.features[:-4].parameters():
            param.requires_grad = False

        # Replace classification head
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(128, self.num_classes)
        )
        return model.to(self.device)

    def _load_weights_if_available(self):
        """Loads trained weights if file exists on disk."""
        if os.path.exists(self.model_path):
            try:
                state_dict = torch.load(self.model_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
                self.model.eval()
            except Exception as e:
                print(f"Warning: Could not load classifier weights from {self.model_path}: {e}")
        else:
            self.model.eval()

    def predict(self, image_input: Any) -> Dict[str, Any]:
        """
        Runs neural inference on an input image (PIL, numpy RGB, or filepath).
        Returns predicted label, class index, confidence, and probability distribution.
        """
        if isinstance(image_input, str) and os.path.exists(image_input):
            pil_img = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            pil_img = Image.fromarray(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            pil_img = image_input.convert("RGB")
        else:
            raise ValueError("Unsupported image input type for classifier")

        input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_label = self.classes[pred_idx]
        confidence = float(probs[pred_idx])

        prob_dict = {self.classes[i]: round(float(probs[i]), 4) for i in range(len(self.classes))}

        return {
            "predicted_class": pred_label,
            "class_index": pred_idx,
            "confidence": round(confidence, 4),
            "probabilities": prob_dict,
            "input_tensor": input_tensor
        }

    def save_weights(self, path: Optional[str] = None):
        """Saves current model weights to disk."""
        save_path = path or self.model_path
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(self.model.state_dict(), save_path)
