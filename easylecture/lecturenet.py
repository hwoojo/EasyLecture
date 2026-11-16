"""Runtime adapter for the public FCN-LectureNet V34 handwriting binarizer.

Input is an OpenCV BGR uint8 frame; output is a same-size bool mask where True
marks handwriting. No training or image-specific tuning is performed here.

The layer layout and preprocessing follow the authors' MIT-licensed release:
https://github.com/kdavila/lecturemath/tree/245d58a20393166addacb9ece75326ef3455b16f/ACCESS2021_release
The separately hosted model weights are published in that release's README.
Copyright (c) 2021 Kenny Davila and Fei Xu.

Upstream MIT License notice:
Copyright (c) 2021 Kenny Davila and Fei Xu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import argparse
import os
from importlib.util import find_spec
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "models" / "segmentation" / "lecturenet_v34.dat"
CHECKPOINT_URL = (
    "https://www.dropbox.com/scl/fi/j4odjoft6sz6foe7c8qao/"
    "LectureNet_model_BIN_V34_final.dat?rlkey=903f7hronoc7ao360ykxbakwb&dl=1"
)
CHECKPOINT_SHA256 = "d3721339db6cc2d2de2a29816bfcaca38f2d4c4bc8a1eb75a7402a194604b144"


def checkpoint_path():
    return Path(os.environ.get("EASYLECTURE_LECTURENET_MODEL") or DEFAULT_CHECKPOINT).expanduser().resolve()


def require_checkpoint():
    path = checkpoint_path()
    if not path.is_file():
        raise FileNotFoundError("심층 모드 모델을 준비하세요: easylecture lecturenet-model")
    if find_spec("torch") is None or find_spec("PIL") is None:
        raise RuntimeError("심층 모드 의존성을 설치하세요: python -m pip install -e '.[deep]'")
    return path


def prepare_checkpoint():
    from .storage import digest

    path = checkpoint_path()
    if path.is_file() and digest(path) == CHECKPOINT_SHA256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".download", delete=False) as file:
        temporary = Path(file.name)
        try:
            with urlopen(CHECKPOINT_URL, timeout=90) as response:
                shutil.copyfileobj(response, file)
            file.close()
            if digest(temporary) != CHECKPOINT_SHA256:
                raise ValueError("LectureNet V34 체크포인트 SHA-256이 일치하지 않습니다.")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def _conv_block(torch, in_channels: int, out_channels: int, kernel: int = 3):
    pad = (kernel - 1) // 2
    return torch.nn.Sequential(
        torch.nn.Conv2d(in_channels, out_channels, kernel, padding=pad),
        torch.nn.BatchNorm2d(out_channels),
        torch.nn.GELU(),
    )


class _FCNLectureNet:
    """Minimal inference-only equivalent of the released FCN_LectureNet."""

    def __new__(cls):
        import torch
        from torch import nn

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                down = (3, 48, 96, 192, 384, 768)
                for i in range(1, 6):
                    setattr(self, f"conv_down_block_{i}", _conv_block(torch, down[i - 1], down[i]))
                    setattr(self, f"conv_block_pool_{i}", nn.MaxPool2d(2))

                self.mid_block = _conv_block(torch, 768, 768)

                # (upsampled channels, skip channels, output channels)
                up = (
                    (768, 768, 384),
                    (384, 384, 192),
                    (192, 192, 96),
                    (96, 96, 48),
                    (48, 48, 32),
                )
                for level, (source, skip, output) in zip((5, 4, 3, 2, 1), up):
                    setattr(self, f"transposed_conv_{level}", nn.ConvTranspose2d(source, output, 2, stride=2))
                    setattr(self, f"upsample_block_{level}", nn.Sequential(nn.BatchNorm2d(output), nn.GELU()))
                    setattr(self, f"conv_up_block_{level}", _conv_block(torch, output + skip, output))

                # Pixel-wise binarizer, text-region branch, and reconstruction branch.
                self.conv_pixels_1 = _conv_block(torch, 3 + 32, 32, kernel=7)
                self.conv_pixels_2 = _conv_block(torch, 3 + 32, 16, kernel=7)
                self.conv_out = nn.Sequential(nn.Conv2d(3 + 16, 1, 7, padding=3), nn.BatchNorm2d(1))
                self.conv_text_mask_out = nn.Sequential(nn.Conv2d(32, 1, 7, padding=3), nn.BatchNorm2d(1))
                self.conv_reconstruct = nn.Sequential(
                    nn.Conv2d(32, 3, 3, padding=1), nn.BatchNorm2d(3), nn.Tanh()
                )

            def encode_decode(self, x):
                skips = []
                for i in range(1, 6):
                    x = getattr(self, f"conv_down_block_{i}")(x)
                    skips.append(x)
                    x = getattr(self, f"conv_block_pool_{i}")(x)
                x = self.mid_block(x)
                for level in (5, 4, 3, 2, 1):
                    skip = skips[level - 1]
                    x = getattr(self, f"transposed_conv_{level}")(x, output_size=skip.shape)
                    x = getattr(self, f"upsample_block_{level}")(x)
                    x = torch.cat((x, skip), dim=1)
                    x = getattr(self, f"conv_up_block_{level}")(x)
                return x

            def forward(self, x0):
                x_up1 = self.encode_decode(x0)
                text_mask = self.conv_text_mask_out(x_up1)
                bin_text_mask = torch.sigmoid(text_mask)
                rec_img = self.conv_reconstruct(x_up1)
                diff_img = (x0 - rec_img) * bin_text_mask
                x_pixels = self.conv_pixels_1(torch.cat((diff_img, x_up1), dim=1))
                x_pixels = self.conv_pixels_2(torch.cat((diff_img, x_pixels), dim=1))
                output = self.conv_out(torch.cat((diff_img, x_pixels), dim=1))
                return output

        return Network()


class LectureNet:
    """Call the released binarizer as ``mask = LectureNet()(bgr_frame)``."""

    def __init__(self, checkpoint: str | Path | None = None, device: str | None = None):
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - depends on optional runtime
            raise RuntimeError(
                "FCN-LectureNet needs CPU PyTorch. Install a CPU build in the project environment."
            ) from exc

        self.model_path = Path(checkpoint) if checkpoint else checkpoint_path()
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"FCN-LectureNet checkpoint not found: {self.model_path}\n"
                f"Download the public V34 weights from {CHECKPOINT_URL}"
            )
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # Bound CPU thread count to avoid oversubscribing when the adapter is run
        # beside the video pipeline's own OpenCV workers.
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

        self.net = _FCNLectureNet().to(self.device)
        state = torch.load(self.model_path, map_location="cpu", weights_only=True)
        self.net.load_state_dict(state, strict=True)
        self.net.eval()

    def __call__(self, bgr_frame: np.ndarray) -> np.ndarray:
        import torch
        from PIL import Image

        if not isinstance(bgr_frame, np.ndarray) or bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3:
            raise ValueError("Expected an HxWx3 OpenCV BGR frame")
        if bgr_frame.dtype != np.uint8:
            raise ValueError("Expected a uint8 OpenCV BGR frame")

        original_height, original_width = bgr_frame.shape[:2]
        image = Image.fromarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
        width, height = image.size
        # Match the authors' inference path: halve very large images until at
        # most 2.5 megapixels, then restore the binary mask with nearest-neighbor.
        while width * height > 2_500_000:
            image = image.resize((int(width / 2), int(height / 2)), Image.Resampling.LANCZOS)
            width, height = image.size

        rgb = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).unsqueeze(0)
        tensor = tensor.mul(2.0).sub(1.0).to(self.device)
        with torch.inference_mode():
            logits = self.net(tensor)[0, 0]
            # The released net is trained against black ink (target value 0)
            # and white background (target value 1). The paper code inverts its
            # 0/255 output for ink-oriented downstream processing.
            ink = torch.sigmoid(logits) < 0.5
        mask = ink.to(dtype=torch.uint8, device="cpu").numpy()
        if mask.shape != (original_height, original_width):
            mask = cv2.resize(mask, (original_width, original_height), interpolation=cv2.INTER_NEAREST)
        return mask.astype(bool, copy=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="input image path")
    parser.add_argument("--out", type=Path, help="where to save the white-on-black ink mask")
    parser.add_argument("--checkpoint", type=Path, help="override local checkpoint path")
    args = parser.parse_args()
    frame = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if frame is None:
        parser.error(f"Could not read image: {args.image}")
    started = perf_counter()
    model = LectureNet(args.checkpoint)
    mask = model(frame)
    elapsed = perf_counter() - started
    output = args.out or args.image.with_name(args.image.stem + ".lecturenet-mask.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), mask.astype(np.uint8) * 255)
    print(f"mask={output} shape={mask.shape} ink_fraction={mask.mean():.4f} elapsed_seconds={elapsed:.3f}")


if __name__ == "__main__":
    main()
