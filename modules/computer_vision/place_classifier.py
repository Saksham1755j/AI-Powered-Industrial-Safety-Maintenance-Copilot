"""
Indoor Place / Location Classifier
MobileNetV2 transfer-learning classifier that detects the indoor environment type
from an image and maps it to the nearest industrial zone label used by the SCADA
compliance engine.

Classes  : corridor, home, office, restaurant, station
Zone map : see PLACE_TO_ZONE below.
"""

import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
from typing import Dict, Any, List, Optional
from config.settings import PLACE_CLASSIFIER_MODEL_PATH

# ---------------------------------------------------------------------------
# Class catalogue (must match the order used during training)
# ---------------------------------------------------------------------------
PLACE_CLASSES: List[str] = ["corridor", "home", "office", "restaurant", "station"]

# Maps the classifier output to the zone vocabulary used in the compliance engine
PLACE_TO_ZONE: Dict[str, str] = {
    "corridor": "Corridor / Passage",
    "home": "Off-Site / Non-Industrial",
    "office": "Office / Control Room",
    "restaurant": "Cafeteria / Break Room",
    "station": "Workstation / Plant Floor",
}


class PlaceClassifier:
    """
    MobileNetV2-based indoor place classifier.

    Provides the same interface as EquipmentClassifier so both can be used
    interchangeably in the app.

    Parameters
    ----------
    model_path : str
        Path to the trained state-dict file (.pt).  When the file does not
        exist the model still loads (with pre-trained ImageNet backbone weights)
        but confidence scores will be unreliable until the model is trained.
    num_classes : int
        Number of place classes (default: len(PLACE_CLASSES) = 5).
    device : str, optional
        Force a specific device string, e.g. ``"cpu"`` or ``"cuda:0"``.
        When *None* (default) the best available device is used.
    """

    def __init__(
        self,
        model_path: str = PLACE_CLASSIFIER_MODEL_PATH,
        num_classes: int = len(PLACE_CLASSES),
        device: Optional[str] = None,
    ):
        self.num_classes = num_classes
        self.model_path = model_path
        self.classes = PLACE_CLASSES

        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Standard ImageNet pre-processing transform (matches training pipeline)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        self.model = self._build_model()
        self._load_weights_if_available()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_model(self) -> nn.Module:
        """Constructs MobileNetV2 architecture with 5-class head for place detection."""
        try:
            model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        except Exception:
            # Fallback: randomly-initialised backbone (no network required)
            model = models.mobilenet_v2(weights=None)

        # Freeze early feature extraction layers to speed up training on CPU
        for param in model.features[:-4].parameters():
            param.requires_grad = False

        # Replace classification head with a custom 5-class head
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(128, self.num_classes),
        )
        return model.to(self.device)

    def _load_weights_if_available(self):
        """Loads fine-tuned weights from disk if the .pt file exists."""
        if os.path.exists(self.model_path):
            try:
                state_dict = torch.load(
                    self.model_path, map_location=self.device, weights_only=True
                )
                self.model.load_state_dict(state_dict)
                self.model.eval()
            except Exception as e:
                print(
                    f"[PlaceClassifier] Warning: could not load weights from "
                    f"{self.model_path}: {e}"
                )
                self.model.eval()
        else:
            self.model.eval()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_trained(self) -> bool:
        """Returns True when fine-tuned weights have been loaded from disk."""
        return os.path.exists(self.model_path)

    def predict(self, image_input: Any) -> Dict[str, Any]:
        """
        Classifies the indoor place / environment shown in *image_input*.

        Parameters
        ----------
        image_input : PIL.Image | np.ndarray | str
            Accepts a PIL Image, a NumPy RGB array, or a file path string.

        Returns
        -------
        dict with keys:
            place        – predicted class label (str)
            zone         – mapped industrial zone name (str)
            class_index  – integer class index
            confidence   – softmax probability of the top class (float, 0–1)
            probabilities – dict mapping each class label to its probability
            trained      – whether fine-tuned weights were used (bool)
        """
        if isinstance(image_input, str) and os.path.exists(image_input):
            pil_img = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            pil_img = Image.fromarray(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            pil_img = image_input.convert("RGB")
        else:
            raise ValueError(
                f"[PlaceClassifier] Unsupported image input type: {type(image_input)}"
            )

        input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_place = self.classes[pred_idx]
        confidence = float(probs[pred_idx])

        prob_dict = {
            self.classes[i]: round(float(probs[i]), 4)
            for i in range(len(self.classes))
        }

        return {
            "place": pred_place,
            "zone": PLACE_TO_ZONE.get(pred_place, pred_place.capitalize()),
            "class_index": pred_idx,
            "confidence": round(confidence, 4),
            "probabilities": prob_dict,
            "trained": self.is_trained,
        }

    def save_weights(self, path: Optional[str] = None):
        """Saves current model state dict to *path* (defaults to model_path)."""
        save_path = path or self.model_path
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(self.model.state_dict(), save_path)
