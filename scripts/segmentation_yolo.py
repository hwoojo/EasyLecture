"""Ultralytics YOLO person-mask adapter for segmentation comparisons.

The model is pretrained on COCO and is used only to locate the lecturer. Its
class masks are combined into one boolean mask at the input frame resolution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "segmentation" / "yolo26n-seg.pt"


class Yolo:
    """Return the union of detected person instance masks for a BGR image."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        imgsz: int = 640,
        conf: float = 0.25,
        device: str = "cpu",
        threads: int = 4,
    ) -> None:
        path = Path(model_path) if model_path is not None else DEFAULT_MODEL
        if not path.is_file():
            raise FileNotFoundError(
                f"YOLO segmentation weights not found: {path}. Download "
                "yolo26n-seg.pt from the Ultralytics assets release and place it there."
            )

        try:
            import torch
            from ultralytics import YOLO as UltralyticsYOLO
        except ImportError as exc:
            raise RuntimeError(
                "YOLO segmentation requires the optional `ultralytics` package. "
                "Install it with `pip install ultralytics==8.4.197`."
            ) from exc

        if threads < 1:
            raise ValueError("threads must be positive")
        if device == "cpu":
            torch.set_num_threads(int(threads))

        self.model_path = path
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.device = device
        self.model = UltralyticsYOLO(str(path))

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        """Infer a person mask with shape ``(height, width)`` and bool dtype."""
        if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("expected a BGR image with shape (height, width, 3)")
        if bgr.size == 0:
            raise ValueError("expected a non-empty BGR image")

        height, width = bgr.shape[:2]
        results = self.model.predict(
            source=bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            device=self.device,
            verbose=False,
            retina_masks=True,
        )
        if not results:
            return np.zeros((height, width), dtype=bool)

        result: Any = results[0]
        masks = result.masks
        boxes = result.boxes
        if masks is None or boxes is None or len(masks.data) == 0:
            return np.zeros((height, width), dtype=bool)

        names = result.names
        name_items = names.items() if hasattr(names, "items") else enumerate(names)
        person_ids = {int(class_id) for class_id, name in name_items
                      if str(name).strip().lower() == "person"}
        if not person_ids:
            raise ValueError("the loaded segmentation model has no `person` class")

        classes = boxes.cls.detach().cpu().numpy().astype(np.int64, copy=False)
        instance_masks = masks.data.detach().cpu().numpy()
        person_mask = np.zeros((height, width), dtype=bool)
        for class_id, mask in zip(classes, instance_masks):
            if int(class_id) not in person_ids:
                continue
            if mask.shape != (height, width):
                import cv2

                mask = cv2.resize(mask.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)
            person_mask |= mask > 0.5
        return person_mask
