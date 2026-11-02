"""
Explainable AI (XAI) - Grad-CAM Implementation for MobileNetV2
Visualizes heatmaps highlighting image regions that influenced classification decisions.
Distinct from YOLO bounding box detection confidence.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from typing import Dict, Any, Optional, Tuple

class GradCAMExplainer:
    def __init__(self, classifier_engine):
        self.classifier = classifier_engine
        self.model = self.classifier.model
        self.device = self.classifier.device

        self.gradients = None
        self.activations = None

        # Hook into the last convolutional feature block of MobileNetV2
        self.target_layer = self.model.features[-1]
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_heatmap(
        self,
        image_input: Any,
        target_class_idx: Optional[int] = None,
        alpha: float = 0.55
    ) -> Dict[str, Any]:
        """
        Computes Grad-CAM activations and generates a colormap overlay.
        """
        # Convert input to PIL and BGR numpy for blending
        if isinstance(image_input, str):
            orig_pil = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            orig_pil = Image.fromarray(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            orig_pil = image_input.convert("RGB")
        else:
            raise ValueError("Unsupported input format for Grad-CAM")

        orig_w, orig_h = orig_pil.size
        orig_np_rgb = np.array(orig_pil)
        orig_np_bgr = cv2.cvtColor(orig_np_rgb, cv2.COLOR_RGB2BGR)

        # Prepare input tensor
        input_tensor = self.classifier.transform(orig_pil).unsqueeze(0).to(self.device)
        input_tensor.requires_grad = True

        self.model.eval()
        output = self.model(input_tensor)

        if target_class_idx is None:
            target_class_idx = int(torch.argmax(output, dim=1).item())

        score = output[0, target_class_idx]

        # Zero existing grads and backward pass
        self.model.zero_grad()
        score.backward()

        # Extract gradients and activations
        gradients = self.gradients.detach()
        activations = self.activations.detach()

        # Global average pooling of gradients to get alpha weights
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)

        # Linear combination of activations
        cam = torch.sum(weights * activations, dim=1).squeeze(0)
        # ReLU to consider only features that have a positive influence on the class
        cam = F.relu(cam)

        cam_np = cam.cpu().numpy()
        # Normalize
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        # Resize heatmap to original image dimensions
        heatmap_resized = cv2.resize(cam_np, (orig_w, orig_h))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)

        # Apply JET colormap
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

        # Alpha blend with original image
        blended = cv2.addWeighted(heatmap_color, alpha, orig_np_bgr, 1.0 - alpha, 0)
        blended_rgb = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)

        target_class_name = self.classifier.classes[target_class_idx]

        return {
            "heatmap_raw": heatmap_resized,
            "blended_image_rgb": blended_rgb,
            "target_class": target_class_name,
            "target_class_idx": target_class_idx,
            "explanation_text": (
                f"Grad-CAM Heatmap indicates intense spatial saliency (red/yellow regions) "
                f"which concentrated activations for '{target_class_name}'."
            )
        }
