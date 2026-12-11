import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

import config
from tools.cnn_model import PneumoniaCNN, CLASS_NAMES, IMAGE_SIZE

MODEL_PATH = config.MODELS_DIR / "pneumonia_cnn.pt"
HEATMAP_DIR = config.OUTPUTS_DIR / "heatmaps"
HEATMAP_DIR.mkdir(parents=True, exist_ok=True)

CONFIDENCE_THRESHOLD = 0.75

_model = None

_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


def _load_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run train_cnn.py first.")
        m = PneumoniaCNN(num_classes=len(CLASS_NAMES))
        m.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        m.eval()
        _model = m
    return _model


def _prepare(image_path: str):
    img = Image.open(image_path).convert("L")
    tensor = _tf(img).unsqueeze(0)
    return img, tensor


def predict_image(image_path: str) -> dict:
    model = _load_model()
    _, tensor = _prepare(image_path)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze(0).numpy()

    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    entropy = float(-sum(p * math.log(p + 1e-12) for p in probs) / math.log(len(probs)))

    return {
        "source": "local_cnn",
        "prediction": CLASS_NAMES[pred_idx],
        "confidence": round(confidence, 4),
        "probabilities": {CLASS_NAMES[i]: round(float(p), 4) for i, p in enumerate(probs)},
        "normalized_entropy": round(entropy, 4),
        "uncertain": confidence < CONFIDENCE_THRESHOLD,
    }


def gradcam_heatmap(image_path: str, target_class: str = None) -> str:
    model = _load_model()
    img, tensor = _prepare(image_path)

    if target_class is None:
        with torch.no_grad():
            target_idx = int(model(tensor).argmax(dim=1).item())
    else:
        target_idx = CLASS_NAMES.index(target_class)

    target_layer = model.features[-3]  # last Conv2d
    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        grayscale_cam = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(target_idx)])[0]

    base = np.array(img.resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float32) / 255.0
    base_rgb = np.stack([base, base, base], axis=-1)
    overlay = show_cam_on_image(base_rgb, grayscale_cam, use_rgb=True)

    out_img = Image.fromarray(overlay).resize((256, 256), Image.NEAREST)
    out_path = HEATMAP_DIR / f"{Path(image_path).stem}_gradcam_{CLASS_NAMES[target_idx]}.png"
    out_img.save(out_path)
    return str(out_path)


if __name__ == "__main__":
    import csv

    samples_dir = config.DATA_DIR / "samples"
    with open(samples_dir / "labels.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    correct = 0
    for r in rows:
        path = samples_dir / r["filename"]
        result = predict_image(str(path))
        ok = result["prediction"] == r["label_name"]
        correct += ok
        print(f"{r['filename']:<25} true={r['label_name']:<10} pred={result['prediction']:<10} "
              f"conf={result['confidence']:.3f} uncertain={result['uncertain']} {'OK' if ok else 'WRONG'}")

    print(f"\nCorrect: {correct}/{len(rows)}")

    heatmap = gradcam_heatmap(str(samples_dir / rows[0]["filename"]))
    print("Grad-CAM saved to:", heatmap)