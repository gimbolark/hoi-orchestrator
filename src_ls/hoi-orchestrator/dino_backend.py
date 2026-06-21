
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from label_studio_ml.model import LabelStudioMLBase
from label_studio_ml.response import ModelResponse

logger = logging.getLogger(__name__)

MODEL_ID = os.getenv("GDINO_MODEL_ID", "IDEA-Research/grounding-dino-base")
BOX_THRESHOLD = float(os.getenv("BOX_THRESHOLD", "0.30"))
TEXT_THRESHOLD = float(os.getenv("TEXT_THRESHOLD", "0.25"))
LOCAL_FILES_ROOT = Path(os.getenv("LOCAL_FILES_ROOT", "/home/gimbo/code/repos/hand-object-final"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_processor = None
_model = None

PROMPTS: List[str] = [
    "hand",
    "graphics card",
    "computer fan",
    "screw",
    "small screwdriver",
    "large screwdriver",
]

PHRASE_TO_LABEL: Dict[str, str] = {
    "hand":                            "hand",
    "graphics card":                   "GPU",
    "gpu":                             "GPU",
    "computer fan":                    "fan",
    "fan":                             "fan",
    "screw":                           "screw",
    "small screw":                     "screw",
    "big screw":                       "screw",
    "small screwdriver":               "small_screwdriver",
    "precision screwdriver":           "small_screwdriver",
    "large screwdriver":               "big_screwdriver",
    "big screwdriver":                 "big_screwdriver",
}

def build_text_prompt() -> str:
    return " . ".join(PROMPTS) + " ."

def map_label(phrase: str) -> Optional[str]:
    return PHRASE_TO_LABEL.get(phrase.strip().lower())

def get_model():
    global _processor, _model
    if _model is None:
        logger.info(f"Loading Grounding DINO model: {MODEL_ID} on {DEVICE}")
        _processor = AutoProcessor.from_pretrained(MODEL_ID)
        _model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(DEVICE)
        logger.info("Model ready.")
    return _processor, _model

class GroundingDINOBackend(LabelStudioMLBase):
    def setup(self):
        self.set("model_version", "grounding-dino-base")

    def _resolve_path(self, image_value: str, task_id=None) -> str:
        if os.path.exists(image_value):
            return image_value

        parsed = urlparse(image_value)
        if parsed.path == "/data/local-files/":
            qs = parse_qs(parsed.query)
            rel = qs.get("d", [None])[0]
            if rel:
                candidate = LOCAL_FILES_ROOT / rel
                if candidate.exists():
                    return str(candidate)
                logger.warning(f"Local file not found: {candidate}")

        return self.get_local_path(image_value, task_id=task_id)

    def predict(
        self, tasks: List[Dict], context: Optional[Dict] = None, **kwargs
    ) -> ModelResponse:
        processor, model = get_model()
        text_prompt = build_text_prompt()
        predictions = []

        for task in tasks:
            image_value = task["data"].get("image") or next(iter(task["data"].values()))
            path = self._resolve_path(image_value, task.get("id"))

            image = Image.open(path).convert("RGB")
            img_w, img_h = image.size

            inputs = processor(images=image, text=text_prompt, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                outputs = model(**inputs)

            results = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=BOX_THRESHOLD,
                text_threshold=TEXT_THRESHOLD,
                target_sizes=[(img_h, img_w)],
            )[0]

            regions = []
            for box, score, phrase in zip(
                results["boxes"], results["scores"], results["text_labels"]
            ):
                ls_label = map_label(phrase)
                if ls_label is None:
                    continue

                x1, y1, x2, y2 = box.tolist()
                regions.append(
                    {
                        "from_name": "label",
                        "to_name": "image",
                        "type": "rectanglelabels",
                        "value": {
                            "rectanglelabels": [ls_label],
                            "x": x1 / img_w * 100,
                            "y": y1 / img_h * 100,
                            "width": (x2 - x1) / img_w * 100,
                            "height": (y2 - y1) / img_h * 100,
                        },
                        "score": float(score),
                    }
                )

            all_scores = [r["score"] for r in regions]
            avg_score = sum(all_scores) / max(len(all_scores), 1)
            predictions.append(
                {
                    "result": regions,
                    "score": avg_score,
                    "model_version": self.model_version,
                }
            )

        return ModelResponse(predictions=predictions)
