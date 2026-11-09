"""MediaPipe multiclass person segmentation adapter.

The adapter accepts an OpenCV BGR image and returns a boolean person mask at
the input image's original resolution. It uses Google's public MediaPipe
SelfieMulticlass checkpoint and includes every non-background category.
"""

from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "segmentation" / "selfie_multiclass_256x256.tflite"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
)
PERSON_LABELS = ("hair", "body-skin", "face-skin", "clothes", "others")


class MediaPipe:
    """Run the pretrained MediaPipe multiclass segmenter on one BGR frame."""

    def __init__(self, model_path: str | Path | None = None, threshold: float = 0.5):
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL
        self.threshold = float(threshold)
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe checkpoint not found: {self.model_path}. Download it from {MODEL_URL}"
            )

        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe runtime is required. Install it with `pip install mediapipe==1.2.2`."
            ) from exc

        options = mp.tasks.vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            output_category_mask=False,
            output_confidence_masks=True,
        )
        self._mp = mp
        self._segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(options)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Return a boolean person mask with the same height and width as image."""
        frame = np.asarray(image)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            raise ValueError("image must be a non-empty HxWx3 BGR array")
        if frame.dtype != np.uint8:
            raise TypeError("image must use uint8 BGR pixels")

        rgb = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._segmenter.segment(mp_image)

        masks = result.confidence_masks
        if masks and len(masks) >= len(PERSON_LABELS) + 1:
            # The checkpoint emits [background, hair, body-skin, face-skin,
            # clothes, others]. Summing mutually exclusive person classes gives
            # the model's total non-background confidence.
            person_probability = np.zeros(masks[0].numpy_view().shape, dtype=np.float32)
            for class_mask in masks[1:len(PERSON_LABELS) + 1]:
                person_probability += np.asarray(class_mask.numpy_view(), dtype=np.float32)
        elif result.category_mask is not None:
            # Keep compatibility with category-mask-only runtime versions.
            labels = np.asarray(result.category_mask.numpy_view())
            person_probability = (labels != 0).astype(np.float32)
        else:
            raise RuntimeError("MediaPipe returned no usable segmentation masks")

        height, width = frame.shape[:2]
        if person_probability.shape != (height, width):
            person_probability = cv2.resize(
                person_probability,
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )
        return person_probability >= self.threshold

    def close(self) -> None:
        self._segmenter.close()

    def __enter__(self) -> "MediaPipe":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
