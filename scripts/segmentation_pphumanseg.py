"""Run the public OpenCV Zoo PP-HumanSeg export with ONNX Runtime."""
from pathlib import Path

import cv2
import numpy as np


class PPHumanSeg:
    def __init__(self, model_path=None):
        import onnxruntime as ort

        self.model_path = Path(model_path) if model_path else (
            Path(__file__).resolve().parents[1] / "models/segmentation/human_segmentation_pphumanseg_2023mar.onnx"
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(self.model_path), options,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, bgr):
        rgb = cv2.resize(bgr[:, :, ::-1], (192, 192))
        tensor = (rgb.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
        logits = self.session.run(None, {self.input_name: tensor})[0][0]
        return cv2.resize(logits[1] - logits[0], bgr.shape[:2][::-1]) > 0
