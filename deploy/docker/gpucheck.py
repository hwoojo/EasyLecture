"""Check the chosen image on the Jetson GPU without modifying app services.

This proves tensor and cuDNN execution, not OCR/model inference compatibility.
"""
import json
import os
from pathlib import Path
import re
import sys


def main():
    if sys.version_info < (3, 11):
        raise RuntimeError('The app requires Python 3.11+; this image cannot run it unchanged')
    host = Path('/opt/check/host-l4t').read_text()
    match = re.search(r'R(\d+).*REVISION:\s*([\d.]+)', host)
    release = '.'.join(match.groups()) if match else None
    expected = os.environ.get('EASYLECTURE_EXPECTED_L4T', '35.5.0')
    if release != expected:
        raise RuntimeError(f'Host L4T {release!r} does not match expected {expected!r}')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in this image/runtime')
    with torch.inference_mode():
        matrix = torch.ones((64, 64), device='cuda')
        product = matrix @ matrix
        torch.cuda.synchronize()
        assert torch.all(product == 64).item()
        conv = torch.nn.Conv2d(3, 4, 3).to('cuda')
        output = conv(torch.zeros((1, 3, 32, 32), device='cuda'))
        torch.cuda.synchronize()
        assert output.is_cuda and tuple(output.shape) == (1, 4, 30, 30)
    print(json.dumps(dict(host_l4t=release, python=sys.version.split()[0],
                          torch=torch.__version__, cuda=torch.version.cuda,
                          cudnn=torch.backends.cudnn.version(),
                          device=torch.cuda.get_device_name(0), tensor_check='passed',
                          model_inference_checked=False), indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'GPU preflight failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
