#!/usr/bin/env bash
# Run on JetPack 5.1.3 / Orin with Docker access.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p artifacts/cudnn-headers
cp -L /usr/include/aarch64-linux-gnu/cudnn*.h /usr/include/cudnn*.h artifacts/cudnn-headers/
docker build -t easylecture-whisper-builder:jetpack5 -f Dockerfile.builder .
docker run --rm --runtime nvidia \
  -v /usr/local/cuda-11.4:/usr/local/cuda-11.4:ro \
  -v "$PWD/artifacts:/build" easylecture-whisper-builder:jetpack5
docker build -t easylecture-whisper-gpu:jetpack5 .
