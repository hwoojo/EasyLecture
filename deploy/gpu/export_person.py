"""Export the locally reviewed person model for TensorRT 8.5 on Jetson."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ['YOLO_AUTOINSTALL'] = 'False'
from ultralytics import YOLO
import ultralytics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    args = parser.parse_args()
    model = YOLO(str(args.weights))
    if model.names.get(0) != 'person':
        raise ValueError('Expected the COCO person class at index zero')
    destination = Path(model.export(format='onnx', imgsz=640, opset=12, dynamic=False,
                                    simplify=False, nms=None, device='cpu'))
    identity = dict(weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                    onnx_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                    ultralytics=ultralytics.__version__, opset=12, input_size=640,
                    output='raw COCO segmentation with 32 mask coefficients')
    destination.with_suffix('.export.json').write_text(json.dumps(identity, indent=2))
    print(destination)


if __name__ == '__main__':
    main()
