# JetPack 5 / CUDA 11.4 / TensorRT 8.5 runtime. The Python 3.8 worker serves segmentation and OCR to the Python 3.11 app.
FROM nvcr.io/nvidia/l4t-tensorrt@sha256:17cd2bcce55cf42018c6d76ba71bab52387b145e015e4d2aa2747b1763c82246
RUN apt-get update && apt-get install -y --no-install-recommends python3-opencv python3-numpy \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/gpu
COPY trt_runtime.py person_model.py server.py ocr_models.py build_ocr.py ./
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
EXPOSE 8090
HEALTHCHECK --start-period=1800s --interval=15s --timeout=5s --retries=4 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8090/health',timeout=3).read()"
ENTRYPOINT ["python3", "server.py"]
CMD ["--onnx", "/models/yolo26n-seg.onnx", "--engine", "/engines/person-fp16.engine"]
