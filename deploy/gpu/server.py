"""Single-context TensorRT person segmentation service for Jetson."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import time

import cv2
import numpy as np
import tensorrt as trt

from person_model import preprocess, person_mask
from trt_runtime import TensorRTModel, build_engine, device_signature


MAX_IMAGE_BYTES = 16 * 1024 * 1024


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--onnx', type=Path, required=True)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8090)
    args = parser.parse_args()
    metadata_path = args.engine.with_suffix('.json')
    expected = dict(onnx_sha256=sha256(args.onnx), tensorrt=trt.__version__, precision='fp16-enabled', gpu=device_signature())
    existing = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    if not args.engine.exists() or any(existing.get(key) != value for key, value in expected.items()):
        build_engine(args.onnx, args.engine)
        metadata_path.write_text(json.dumps(expected, indent=2))
    runtime = TensorRTModel(args.engine)
    for _ in range(5):
        runtime(np.zeros(runtime.buffers[runtime.inputs[0]].shape, np.float32))
    implementation = hashlib.sha256()
    for filename in ('server.py', 'person_model.py', 'trt_runtime.py'):
        implementation.update(filename.encode())
        implementation.update(Path(__file__).with_name(filename).read_bytes())
    identity = dict(expected, backend='tensorrt', device='cuda:0',
                    implementation_sha256=implementation.hexdigest(),
                    engine_sha256=sha256(args.engine), input_shape=list(runtime.buffers[runtime.inputs[0]].shape))
    metrics = dict(inference_count=0)

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, data, content_type='application/json'):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != '/health':
                self.send(404, b'{}')
                return
            self.send(200, json.dumps(dict(identity=identity, metrics=metrics)).encode())

        def do_POST(self):
            if self.path != '/person-mask':
                self.send(404, b'{}')
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= MAX_IMAGE_BYTES:
                    self.send(413, b'{"error":"invalid image size"}')
                    return
                data = self.rfile.read(length)
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image is None or image.size > 3840 * 2160 * 3:
                    raise ValueError('Invalid image dimensions')
                tensor, letterbox = preprocess(image)
                start = time.perf_counter()
                outputs = runtime(tensor)
                gpu_ms = (time.perf_counter() - start) * 1000
                mask = person_mask(outputs, image.shape, letterbox)
                ok, encoded = cv2.imencode('.png', mask.astype(np.uint8) * 255)
                if not ok:
                    raise RuntimeError('Cannot encode mask')
                metrics.update(inference_count=metrics['inference_count'] + 1,
                               last_gpu_roundtrip_ms=gpu_ms)
                self.send(200, encoded.tobytes(), 'image/png')
            except (ValueError, RuntimeError) as exc:
                self.send(422, json.dumps(dict(error=str(exc))).encode())

        def log_message(self, message, *values):
            print(message % values, flush=True)

    server = HTTPServer(('0.0.0.0', args.port), Handler)
    server.timeout = 60
    print(json.dumps(dict(ready=True, identity=identity)), flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        runtime.close()


if __name__ == '__main__':
    main()
