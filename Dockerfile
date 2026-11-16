# syntax=docker/dockerfile:1
# Multi-platform index (Python 3.11.18, Debian bookworm); CPU serving only.
ARG PYTHON_IMAGE=python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
FROM ${PYTHON_IMAGE} AS build
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
WORKDIR /opt/easylecture
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY deploy/docker/requirements-cpu.lock /tmp/requirements-cpu.lock
RUN pip install --only-binary=:all: -r /tmp/requirements-cpu.lock
COPY pyproject.toml ./
COPY easylecture ./easylecture
RUN pip install --no-deps --no-build-isolation -e . && pip check

FROM ${PYTHON_IMAGE} AS runtime
ARG VCS_REF=local-uncommitted
LABEL org.opencontainers.image.title="EasyLecture" \
      org.opencontainers.image.revision=${VCS_REF}
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp/easylecture-home XDG_CACHE_HOME=/tmp/cache \
    EASYLECTURE_SERVE_DATA=/var/lib/easylecture/data \
    EASYLECTURE_OCR_MODELS=/var/lib/easylecture/models/ocr \
    EASYLECTURE_WHISPER_MODELS=/var/lib/easylecture/models/whisper \
    EASYLECTURE_LECTURENET_MODEL=/var/lib/easylecture/models/segmentation/lecturenet_v34.dat
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 easylecture \
    && useradd --uid 10001 --gid 10001 --no-create-home easylecture \
    && mkdir -p /var/lib/easylecture/data /var/lib/easylecture/models /opt/easylecture/build-info \
    && chown -R 10001:10001 /var/lib/easylecture \
    && dpkg-query -W > /opt/easylecture/build-info/os-packages.txt
WORKDIR /opt/easylecture
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/easylecture /opt/easylecture
COPY deploy/docker/healthcheck.py deploy/docker/healthcheck.py
RUN python -m pip freeze > build-info/python-packages.txt \
    && VCS_REF="$VCS_REF" python -c 'import json,os,pathlib; pathlib.Path("deployment.json").write_text(json.dumps({"release":"container-"+os.environ["VCS_REF"][:12],"commit":os.environ["VCS_REF"],"runtime":"docker-cpu"}))'
USER 10001:10001
EXPOSE 8765
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=4 \
    CMD ["python", "deploy/docker/healthcheck.py"]
CMD ["python", "-m", "uvicorn", "easylecture.launcher:application", "--factory", "--host", "0.0.0.0", "--port", "8765", "--workers", "1"]
