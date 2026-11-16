"""Compare the same ONNX model on Jetson CPU and the TensorRT service."""
import argparse
import json
from pathlib import Path
import statistics
import time
import urllib.request

import cv2
import numpy as np
import onnxruntime as ort
from person_model import preprocess, person_mask


def request_json(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--onnx', type=Path, required=True)
    parser.add_argument('--images', type=Path, nargs='+', required=True)
    parser.add_argument('--url', default='http://127.0.0.1:18090')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.onnx), options, providers=['CPUExecutionProvider'])
    name = session.get_inputs()[0].name
    images = [cv2.imread(str(path)) for path in args.images]
    if any(image is None for image in images):
        raise ValueError('An input image could not be read')
    health = request_json(args.url + '/health')
    if health['identity']['device'] != 'cuda:0':
        raise RuntimeError('The service did not confirm CUDA')
    tensor, _ = preprocess(images[0])
    for _ in range(5):
        session.run(None, {name: tensor})
    rows = []
    for index in range(args.repeats):
        image = images[index % len(images)]
        tensor, letterbox = preprocess(image)
        start = time.perf_counter()
        outputs = session.run(None, {name: tensor})
        cpu_ms = (time.perf_counter() - start) * 1000
        expected = person_mask(outputs, image.shape, letterbox)
        start = time.perf_counter()
        ok, encoded = cv2.imencode('.png', image)
        if not ok:
            raise RuntimeError('Cannot encode image')
        request = urllib.request.Request(args.url + '/person-mask', data=encoded.tobytes(),
                                         headers={'Content-Type': 'image/png'}, method='POST')
        with urllib.request.urlopen(request, timeout=60) as response:
            actual = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_GRAYSCALE) > 0
        service_ms = (time.perf_counter() - start) * 1000
        if actual.shape != expected.shape:
            raise ValueError('Returned mask has the wrong shape')
        union = int((expected | actual).sum())
        intersection = int((expected & actual).sum())
        iou = intersection / union if union else 1.
        gpu = request_json(args.url + '/health')['metrics']['last_gpu_roundtrip_ms']
        rows.append(dict(image=args.images[index % len(images)].name, cpu_model_ms=cpu_ms,
                         gpu_model_with_transfers_ms=gpu, gpu_service_roundtrip_ms=service_ms,
                         mask_iou=iou, foreground_pixels=int(actual.sum())))
    report = dict(identity=health['identity'], cpu_provider=session.get_providers(),
                  conditions=dict(repeats=args.repeats, cpu_threads=4, warmup=5,
                                  model_input='1x3x640x640', cpu='ONNX Runtime FP32', gpu='TensorRT FP16 enabled',
                                  model_timing='CPU run versus GPU execution plus memory copies',
                                  service_timing='lossless PNG encoding, HTTP, preprocessing, GPU, postprocessing'),
                  median_cpu_model_ms=statistics.median(row['cpu_model_ms'] for row in rows),
                  median_gpu_model_ms=statistics.median(row['gpu_model_with_transfers_ms'] for row in rows),
                  median_gpu_service_ms=statistics.median(row['gpu_service_roundtrip_ms'] for row in rows),
                  minimum_mask_iou=min(row['mask_iou'] for row in rows), rows=rows)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != 'rows'}, indent=2))
    if report['minimum_mask_iou'] < .98:
        raise RuntimeError('CPU/GPU mask agreement is below the 0.98 acceptance threshold')
    if not any(row['foreground_pixels'] for row in rows):
        raise RuntimeError('The test images did not exercise person detection')


if __name__ == '__main__':
    main()
