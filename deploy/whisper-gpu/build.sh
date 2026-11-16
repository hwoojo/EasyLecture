#!/usr/bin/env bash
set -euo pipefail
cmake -S /src/ctranslate2 -B /build/cmake \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/build/ct2 \
  -DWITH_MKL=OFF -DWITH_RUY=ON -DOPENMP_RUNTIME=COMP \
  -DWITH_CUDA=ON -DWITH_CUDNN=ON -DWITH_FLASH_ATTN=OFF \
  -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-11.4 -DCUDA_ARCH_LIST=8.7 \
  -DCUDNN_INCLUDE_DIR=/build/cudnn-headers \
  -DCUDNN_LIBRARIES=/usr/lib/aarch64-linux-gnu/libcudnn.so.8 -DBUILD_CLI=OFF
cmake --build /build/cmake --parallel 2
cmake --install /build/cmake
cd /src/ctranslate2/python
CTRANSLATE2_ROOT=/build/ct2 python3 setup.py bdist_wheel --dist-dir /build/wheels
