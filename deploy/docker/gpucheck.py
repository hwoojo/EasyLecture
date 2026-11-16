"""Execute an actual TensorRT model in the JetPack 5 GPU worker image."""
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, '/opt/gpu')


def main():
    host = Path('/opt/check/host-l4t').read_text()
    match = re.search(r'R(\d+).*REVISION:\s*([\d.]+)', host)
    release = '.'.join(match.groups()) if match else None
    expected = os.environ.get('EASYLECTURE_EXPECTED_L4T', '35.5.0')
    if release != expected:
        raise RuntimeError('Host L4T {!r} does not match expected {!r}'.format(release, expected))
    import numpy as np
    import tensorrt as trt
    from trt_runtime import TensorRTModel, device_signature
    runtime = TensorRTModel(os.environ.get('EASYLECTURE_GPU_ENGINE', '/engines/person-fp16.engine'))
    try:
        tensor = np.zeros(runtime.buffers[runtime.inputs[0]].shape, np.float32)
        outputs = runtime(tensor)
        if not outputs or not all(np.isfinite(output).all() for output in outputs):
            raise RuntimeError('Invalid model outputs')
        print(json.dumps(dict(host_l4t=release, python=sys.version.split()[0],
                              tensorrt=trt.__version__, gpu=device_signature(),
                              backend='cuda:0', model_inference_checked=True,
                              output_shapes=[list(output.shape) for output in outputs]), indent=2))
    finally:
        runtime.close()


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('GPU preflight failed: {}: {}'.format(type(exc).__name__, exc), file=sys.stderr)
        sys.exit(1)
