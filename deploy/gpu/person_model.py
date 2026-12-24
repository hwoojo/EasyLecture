"""YOLO raw segmentation preprocessing/postprocessing shared by CPU/GPU checks."""
import cv2
import numpy as np


def preprocess(image, size=640):
    height, width = image.shape[:2]
    gain = min(size / height, size / width)
    resized = (round(width * gain), round(height * gain))
    pad_x = (size - resized[0]) / 2
    pad_y = (size - resized[1]) / 2
    result = cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR)
    result = cv2.copyMakeBorder(result, round(pad_y - .1), round(pad_y + .1),
                                round(pad_x - .1), round(pad_x + .1),
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    tensor = np.ascontiguousarray(result[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= 255
    return tensor, (gain, pad_x, pad_y)


def person_mask(outputs, original_shape, letterbox, confidence=.25, iou=.7):
    predictions = next(array for array in outputs if array.ndim == 3)[0].T
    prototypes = next(array for array in outputs if array.ndim == 4)[0]
    channels, mask_h, mask_w = prototypes.shape
    classes = predictions.shape[1] - 4 - channels
    if classes != 80:
        raise ValueError('Expected the exported COCO model with 80 classes')
    scores = predictions[:, 4:4 + classes]
    labels = scores.argmax(axis=1)
    best_scores = scores.max(axis=1)
    keep = (labels == 0) & (best_scores >= confidence)
    rows = predictions[keep]
    scores = best_scores[keep]
    height, width = original_shape[:2]
    result = np.zeros((height, width), bool)
    if not len(rows):
        return result
    xywh = rows[:, :4].copy()
    xywh[:, :2] -= xywh[:, 2:] / 2
    retained = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), confidence, iou)
    if len(retained) == 0:
        return result
    gain, pad_x, pad_y = letterbox
    for index in np.asarray(retained).reshape(-1):
        row = rows[index]
        logits = (row[-channels:] @ prototypes.reshape(channels, -1)).reshape(mask_h, mask_w)
        # Ultralytics process_mask_native removes letterbox padding before resize.
        mask_gain = min(mask_h / height, mask_w / width)
        mask_pad_x = (mask_w - width * mask_gain) / 2
        mask_pad_y = (mask_h - height * mask_gain) / 2
        left, right = round(mask_pad_x - .1), round(mask_w - mask_pad_x + .1)
        top, bottom = round(mask_pad_y - .1), round(mask_h - mask_pad_y + .1)
        logits = cv2.resize(logits[top:bottom, left:right], (width, height), interpolation=cv2.INTER_LINEAR)
        x, y, w, h = row[:4]
        x1, x2 = (x - w / 2 - pad_x) / gain, (x + w / 2 - pad_x) / gain
        y1, y2 = (y - h / 2 - pad_y) / gain, (y + h / 2 - pad_y) / gain
        inside = ((np.arange(width)[None, :] >= x1) & (np.arange(width)[None, :] < x2) &
                  (np.arange(height)[:, None] >= y1) & (np.arange(height)[:, None] < y2))
        result |= (logits > 0) & inside
    return result
