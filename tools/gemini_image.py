import json
from pathlib import Path

from PIL import Image

import config
from tools.llm_client import gemini_vision

UPSCALED_DIR = config.OUTPUTS_DIR / "upscaled"
UPSCALED_DIR.mkdir(parents=True, exist_ok=True)

VALID_FINDINGS = {"normal", "pneumonia", "unclear"}

PROMPT = """You are assisting an EDUCATIONAL prototype (not clinical use).
The image is a low-resolution pediatric chest X-ray from the PneumoniaMNIST dataset.
Describe visible findings and classify it as one of: "normal", "pneumonia", or "unclear".
Use "unclear" if the image quality or resolution does not allow a reasonable judgment.

Respond ONLY with a valid JSON object, no markdown, no backticks:
{
  "finding": "normal" | "pneumonia" | "unclear",
  "confidence": <number between 0 and 1>,
  "observations": ["short observation 1", "short observation 2"],
  "image_quality": "good" | "limited" | "poor"
}"""


def _upscale(image_path: str, size: int = 256) -> str:
    img = Image.open(image_path).convert("L")
    if img.size[0] >= size:
        return image_path
    out_path = UPSCALED_DIR / f"{Path(image_path).stem}_{size}.png"
    img.resize((size, size), Image.BICUBIC).save(out_path)
    return str(out_path)


def _parse_json(text: str) -> dict:
    clean = text.strip().replace("```json", "").replace("```", "").strip()
    start = clean.find("{")
    end = clean.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON in Gemini response: {text[:300]}")
    return json.loads(clean[start:end + 1])


def gemini_image_findings(image_path: str, extra_context: str = "") -> dict:
    upscaled = _upscale(image_path)
    prompt = PROMPT
    if extra_context:
        prompt += f"\n\nAdditional focus for this analysis: {extra_context}"

    try:
        raw = gemini_vision(prompt, image_path=upscaled)
        data = _parse_json(raw)
        finding = str(data.get("finding", "unclear")).lower().strip()
        if finding not in VALID_FINDINGS:
            finding = "unclear"
        confidence = float(data.get("confidence", 0.0))
        confidence = max(0.0, min(1.0, confidence))
        return {
            "source": "gemini",
            "prediction": finding,
            "confidence": round(confidence, 4),
            "observations": data.get("observations", []),
            "image_quality": data.get("image_quality", "unknown"),
            "error": None,
        }
    except Exception as e:
        return {
            "source": "gemini",
            "prediction": "unclear",
            "confidence": 0.0,
            "observations": [],
            "image_quality": "unknown",
            "error": str(e),
        }


if __name__ == "__main__":
    samples_dir = config.DATA_DIR / "samples"
    test_files = ["test_0_pneumonia.png", "test_1_normal.png", "test_9_normal.png", "test_3_normal.png"]

    for name in test_files:
        result = gemini_image_findings(str(samples_dir / name))
        print(f"\n=== {name} ===")
        print(json.dumps(result, indent=2, ensure_ascii=False))