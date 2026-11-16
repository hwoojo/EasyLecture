FROM nvcr.io/nvidia/l4t-tensorrt@sha256:17cd2bcce55cf42018c6d76ba71bab52387b145e015e4d2aa2747b1763c82246
RUN apt-get update && apt-get install -y --no-install-recommends python3-pip libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY artifacts/ct2/lib/ /opt/ct2/lib/
COPY artifacts/wheels/ /wheels/
COPY requirements.txt /opt/whisper/requirements.txt
RUN python3 -m pip install --no-cache-dir /wheels/*.whl -r /opt/whisper/requirements.txt
ENV LD_LIBRARY_PATH=/opt/ct2/lib:/usr/local/cuda/lib64:/usr/lib/aarch64-linux-gnu/tegra PYTHONUNBUFFERED=1
WORKDIR /opt/whisper
COPY server.py ./
EXPOSE 8091
HEALTHCHECK --start-period=180s --interval=15s --timeout=5s --retries=4 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8091/health',timeout=3).read()"
ENTRYPOINT ["python3", "server.py"]
CMD ["--models", "/models"]
