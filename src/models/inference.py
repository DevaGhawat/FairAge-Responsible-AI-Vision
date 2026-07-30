from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from src.evaluation.policy_safety import apply_policy


AGE_CLASSES = [
    "0-2",
    "3-9",
    "10-19",
    "20-29",
    "30-39",
    "40-49",
    "50-59",
    "60-69",
    "more than 70",
]


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(num_classes: int = 9) -> nn.Module:
    model = models.efficientnet_b2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def load_model(checkpoint_path: str | Path) -> nn.Module:
    checkpoint_path = Path(checkpoint_path)
    device = get_device()

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = build_model(num_classes=len(AGE_CLASSES))
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    else:
        state_dict = ckpt

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def get_transform(img_size: int = 288):
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def predict_age_bucket(
    image: Image.Image,
    model: nn.Module,
    confidence_threshold: float = 0.75,
) -> Dict[str, Any]:
    device = get_device()

    if image.mode != "RGB":
        image = image.convert("RGB")

    transform = get_transform(img_size=288)
    x = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        confidence, pred_idx = torch.max(probs, dim=1)

    pred_idx = int(pred_idx.item())
    confidence = float(confidence.item())
    pred_age = AGE_CLASSES[pred_idx]

    policy_decision = apply_policy(
        pred_age=pred_age,
        confidence=confidence,
        threshold=confidence_threshold,
    )

    return {
        "predicted_index": pred_idx,
        "predicted_age": pred_age,
        "confidence": confidence,
        "policy_decision": policy_decision,
        "manual_fallback": policy_decision != "assistive_adult_bucket",
    }
