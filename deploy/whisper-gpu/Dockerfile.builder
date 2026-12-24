FROM nvcr.io/nvidia/l4t-tensorrt@sha256:17cd2bcce55cf42018c6d76ba71bab52387b145e015e4d2aa2747b1763c82246
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git python3-dev python3-pip \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --no-cache-dir setuptools==70.3.0 wheel==0.45.1 pybind11==2.12.0 numpy==1.24.4
RUN git clone https://github.com/OpenNMT/CTranslate2.git /src/ctranslate2 \
    && cd /src/ctranslate2 && git checkout 8f4d134b5a71f452a5d0f86fd1fa134a355e2547 \
    && git submodule update --init --recursive
COPY build.sh /opt/build.sh
ENTRYPOINT ["bash", "/opt/build.sh"]
