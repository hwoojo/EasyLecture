"""OCR TensorRT engine profiles and target-device build metadata."""
import fcntl
import hashlib
import json
from pathlib import Path

import tensorrt as trt
from trt_runtime import build_engine, device_signature


OCR_MODELS = {
    'det': dict(filename='PP-OCRv6_det_small.onnx', fp16=False,
                profile=((1, 3, 32, 32), (1, 3, 736, 1280), (1, 3, 1600, 1600))),
    'rec-en': dict(filename='PP-OCRv6_rec_medium.onnx', fp16=False,
                   profile=((1, 3, 48, 320), (6, 3, 48, 640), (6, 3, 48, 2048))),
    'rec-ko': dict(filename='korean_PP-OCRv5_rec_mobile.onnx', fp16=False,
                   profile=((1, 3, 48, 320), (6, 3, 48, 640), (6, 3, 48, 2048))),
}


def prepare_engine(name, model_directory, engine_directory):
    spec = OCR_MODELS[name]
    source = Path(model_directory) / spec['filename']
    directory = Path(engine_directory)
    directory.mkdir(parents=True, exist_ok=True)
    engine = directory / ('ocr-' + name + '.engine')
    metadata_path = engine.with_suffix('.json')
    expected = dict(onnx_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    tensorrt=trt.__version__, gpu=device_signature(),
                    precision='fp16-enabled' if spec['fp16'] else 'fp32-tf32-disabled',
                    output_representation='ctc-top1' if name.startswith('rec-') else 'probability-map',
                    profile=[list(shape) for shape in spec['profile']])
    with engine.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        if name == 'det':
            existing.setdefault('output_representation', 'probability-map')
        if not engine.exists() or any(existing.get(key) != value for key, value in expected.items()):
            print('Building OCR engine: ' + name, flush=True)
            build_engine(source, engine, fp16=spec['fp16'], profile=spec['profile'], ctc=name.startswith('rec-'))
            temporary = metadata_path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(expected, indent=2))
            temporary.replace(metadata_path)
    identity = dict(expected, engine_sha256=hashlib.sha256(engine.read_bytes()).hexdigest())
    return engine, identity
