# Docker 실행과 Jetson 배포

코드는 로컬에서 수정·테스트·커밋합니다. Jetson에는 같은 커밋의 소스를 전송하고 ARM64 이미지를 빌드해서 실행합니다. 로컬 AMD64에서 만든 단일 플랫폼 이미지를 Jetson에 그대로 복사하지 않습니다. 별도 레지스트리를 사용한다면 ARM64 이미지 또는 multi-platform 이미지를 게시하는 방식도 가능합니다.

## 현재 제공 범위

- `Dockerfile`: CPU 앱·OCR·FFmpeg·ffprobe. Python 3.11.18 베이스 이미지는 multi-platform digest, Python 의존성은 `deploy/docker/requirements-cpu.lock`의 정확한 버전으로 고정합니다.
- `compose.yaml`: 앱과 선택적 ngrok 컨테이너. 업로드·결과와 모델은 각각 named volume에 저장합니다. ngrok 이미지도 multi-platform digest로 고정합니다.
- `compose.gpu-check.yaml`: Jetson GPU 이미지 후보를 검사하는 독립 실행 구성입니다. 기본 GPU 이미지는 지정하지 않았으며 앱 서비스를 변경하지 않습니다.
- `.dockerignore`: 앱 소스와 필수 빌드 파일만 보냅니다. 영상·모델·실험·`.git`·로컬 인증 파일은 이미지 빌드 컨텍스트에서 제외합니다.

CPU 이미지는 현재 GPU·PyTorch·사람 Segmentation·Whisper 실행 환경을 포함하지 않습니다. `EASYLECTURE_PERSON_MODEL`을 이 이미지에 설정하면 해당 의존성이 없으므로 실행할 수 없습니다. GPU 이미지로 가장해 CPU 이미지를 `runtime: nvidia`로 실행하지 않습니다.

호스트에는 Tailscale·SSH·Docker 및 Jetson GPU 드라이버·NVIDIA Container Runtime을 둡니다. 컨테이너는 호스트 드라이버와의 호환성을 대체하지 않습니다. Jetson은 마지막 확인 당시 L4T R35.5.0 / CUDA 11.4였습니다. 현재 ONNX Runtime의 GPU 지원 조합은 별도 검증이 필요합니다: https://onnxruntime.ai/docs/build/eps.html

## 로컬 실행

Docker Engine과 Docker Compose 2.24 이상이 필요합니다. 필수 비밀 설정 없이 로컬 CPU 앱부터 확인할 수 있습니다.

```bash
cp .env.example .env
docker compose build app
docker compose up -d --wait app
docker compose ps
```

브라우저: `http://127.0.0.1:18765`. 컨테이너 내부 앱은 `0.0.0.0:8765`에서 듣지만 호스트에는 loopback 18765만 게시합니다. 기존 호스트 서비스의 8765와 충돌하지 않습니다.

코드 수정 후에는 다시 `docker compose build app`과 `docker compose up -d --wait app`을 실행합니다. 기본 구성은 소스를 실시간 마운트하지 않습니다.

OCR 모델은 영속 모델 볼륨 안에 준비합니다.

```bash
docker compose run --rm app easylecture ocr-models --language ko
docker compose run --rm app easylecture ocr-models --language en
```

토큰·도메인·인증은 이미지에 넣지 않습니다. `.env`와 `deploy/docker/*.env`는 git에서 제외합니다.

## Jetson에 같은 커밋 전달

Dockerfile·Compose·앱 변경을 검토하고 로컬에서 커밋한 후 실행합니다. 아래는 배포용 폴더에 소스를 전송하는 예입니다. 기존 `~/easylecture-service`는 사용하지 않습니다.

```bash
# 로컬
revision=$(git rev-parse HEAD)
git archive --format=tar.gz HEAD Dockerfile compose.yaml compose.gpu-check.yaml \
  .dockerignore .env.example pyproject.toml easylecture deploy/docker \
  > "/tmp/easylecture-container-$revision.tar.gz"
ssh smarcle48@smarcle48-desktop 'mkdir -p ~/easylecture-container'
scp "/tmp/easylecture-container-$revision.tar.gz" \
  smarcle48@smarcle48-desktop:~/easylecture-container/source.tar.gz
```

Jetson에서:

```bash
cd ~/easylecture-container
tar -xzf source.tar.gz
cp .env.example .env
# .env의 EASYLECTURE_VCS_REF와 EASYLECTURE_IMAGE_TAG를 전송한 커밋 SHA로 지정
nano .env
docker compose build app
docker compose up -d --wait app
docker compose exec app python deploy/docker/healthcheck.py
docker compose logs --tail=80 app
```

ARM64에서 직접 빌드하므로 해당 아키텍처의 바이너리가 설치됩니다. 의존성 충돌과 소스 빌드로 조용히 우회하지 않도록 `--only-binary=:all:`과 `pip check`를 빌드에 포함했습니다. 패키지 버전 변경은 lock 파일을 명시적으로 갱신하고 양쪽 아키텍처에서 검증한 뒤 수행합니다.

기존 데이터·모델은 자동으로 옮기지 않습니다. 처음 실행하면 비어 있는 별도 볼륨을 사용합니다. 기존 상태를 옮기려면 처리 중인 작업이 없는지 확인하고 기존 앱을 정지한 후 복사합니다. 다음은 **모델만** 가져오는 예입니다.

```bash
docker compose run --rm --user 0 \
  -v "$HOME/easylecture-service/shared/models:/import:ro" app \
  sh -c 'cp -a /import/. /var/lib/easylecture/models/ && chown -R 10001:10001 /var/lib/easylecture/models'
```

데이터를 가져올 때도 기존 앱을 멈춘 상태에서 `shared/data`를 앱 데이터 볼륨으로 복사하고 UID/GID 10001 소유권을 설정합니다. 두 앱이 같은 데이터 폴더에 동시에 쓰게 하지 않습니다.

## ngrok 공개 연결

로컬 검증이 끝난 뒤 설정합니다. 현재 발급된 토큰을 재사용할 수 있습니다.

```bash
cp deploy/docker/service.env.example deploy/docker/service.env
cp deploy/docker/ngrok.env.example deploy/docker/ngrok.env
chmod 600 deploy/docker/service.env deploy/docker/ngrok.env
```

- `service.env`: `EASYLECTURE_ALLOWED_HOSTS`에 도메인만 지정합니다. `https://`는 제외합니다.
- `ngrok.env`: 기존 `NGROK_AUTHTOKEN`을 지정합니다.
- `.env`: `NGROK_URL`에 위 도메인의 전체 HTTPS URL을 지정합니다.

이미 같은 URL을 호스트 ngrok이 사용 중이면 최종 전환 시 호스트의 `easylecture-ngrok`을 정지한 후 새 ngrok을 실행합니다. 도메인 충돌을 피하려고 기존 ngrok을 자동 종료하는 스크립트는 넣지 않았습니다.

```bash
# 최종 전환 시 Jetson에서만 실행
systemctl --user stop easylecture-ngrok
docker compose --profile public up -d --wait
docker compose logs --tail=50 ngrok
```

ngrok은 컨테이너 네트워크의 `http://app:8765`로 전달합니다. 여기서 `127.0.0.1`은 앱이 아니라 ngrok 컨테이너 자신을 뜻하므로 upstream에 사용하지 않습니다. inspector는 호스트의 `127.0.0.1:14040`에만 게시합니다. Compose의 건강 상태는 앱 응답 검사이며 공개 URL 정상 연결을 대신하지 않습니다. 공개 URL에서도 목록·업로드·결과 조회를 직접 확인합니다.

문제가 있으면 ngrok 컨테이너를 멈추고 기존 호스트 서비스를 다시 시작해 공개 연결을 되돌릴 수 있습니다.

```bash
docker compose --profile public stop ngrok
systemctl --user start easylecture-ngrok
```

## Fedora의 SELinux 볼륨 라벨

ngrok 설정 파일과 GPU 검사 스크립트의 프로젝트 파일 마운트는 `:ro,z`를 사용합니다. `ro`는 컨테이너에서 읽기 전용, `z`는 SELinux에서 컨테이너 간 공유 가능한 파일 라벨을 지정합니다. 같은 설정을 검증 컨테이너와 실행 컨테이너에서 사용할 수 있습니다. 프로젝트의 해당 파일에만 적용하며 홈 디렉터리 전체나 `/etc`에 재라벨링하지 않습니다.

`container_t` 프로세스가 `user_home_t`인 `ngrok.yml` 읽기를 거절당하는 경우, `audit2allow`로 별도 정책을 만들거나 SELinux를 끄지 말고 이 마운트 옵션을 사용합니다. Compose 수정 후에는 `restart`가 아니라 컨테이너를 재생성해야 볼륨 옵션이 반영됩니다. 실제 공개 연결 전에는 다음처럼 설정 읽기만 검사할 수 있습니다.

```bash
docker compose --profile public run --rm --no-deps ngrok config check --config=/etc/ngrok.yml
```

GPU 검사 구성의 `/etc/nv_tegra_release`는 Jetson의 호스트 파일이며 재라벨링하지 않습니다. GPU 검사는 해당 파일이 있는 Jetson에서 수행합니다.

## GPU 환경 검사

컨테이너화와 GPU 활성화는 별개입니다. JetPack과 호환되는 이미지 후보를 확인한 뒤 digest로 지정합니다. 앱 요구사항이 Python 3.11 이상이므로 Python 3.8만 들어 있는 JetPack 이미지에 앱을 그대로 설치하지 않습니다. 베이스 이미지의 Python을 임의 교체하면 NVIDIA가 제공한 PyTorch 바인딩도 맞지 않을 수 있습니다.

```bash
# Jetson에서, 검증할 이미지의 실제 이름과 digest로 치환
export EASYLECTURE_GPU_IMAGE='registry/verified-jetson-image@sha256:실제_digest'
docker compose -f compose.gpu-check.yaml run --rm gpu-check
```

검사는 호스트 L4T 버전, 컨테이너 Python 3.11+, PyTorch CUDA 가용성, 실제 GPU 행렬곱과 convolution을 확인합니다. 네트워크와 기존 앱·ngrok·데이터 볼륨을 사용하지 않습니다. 이 검사를 통과해도 OCR·YOLO 모델의 추론 성공을 뜻하지 않습니다. 다음으로 실제 모델 추론과 같은 영상의 CPU/GPU 결과·시간을 비교한 뒤 앱용 GPU 이미지를 고정해야 합니다. 이 저장소는 아직 검증된 JetPack 5 GPU 앱 이미지를 제공하지 않습니다.

## 운영과 기록

앱 프로세스는 UID/GID 10001로 실행합니다. 이미지 파일시스템은 읽기 전용이고 `/tmp`와 데이터·모델 볼륨에 씁니다. Basic 인증을 켜도 healthcheck는 해당 인증을 사용합니다.

처리 중 배포는 피합니다. `docker compose up`으로 앱을 교체하면 작업 자동 재개를 보장하지 않습니다. 종료 유예는 24시간이며 이보다 긴 작업은 강제 종료될 수 있습니다. 모델 준비와 업로드 도중에도 교체하지 않습니다.

`docker compose down`은 컨테이너·네트워크를 정리하며 볼륨은 유지합니다. `down -v`는 데이터·모델 볼륨도 삭제하므로 일반 배포에는 사용하지 않습니다.

Python과 ngrok 이미지는 digest로 고정했지만 OS 패키지는 빌드 시점 Debian 저장소에서 설치합니다. 바이트 단위 동일 재빌드를 보장하지 않습니다. 실제 설치 목록은 이미지의 `/opt/easylecture/build-info/{python,os}-packages.txt`에 남습니다. 재배포 재현성이 필요하면 검증을 마친 완성 이미지를 레지스트리 digest로 보관해 사용합니다.

검증 결과와 실제 확인 범위는 이 문서 아래에 기록합니다.

## 이번 검증 결과

2026-11-16, 로컬 Fedora AMD64 Docker Engine 29.9.3 / Compose 5.7.0에서 확인했습니다.

- CPU 이미지 빌드와 `pip check` 통과
- Compose 앱을 UID 10001·읽기 전용 루트·named volume으로 실행하고 healthy 확인
- 컨테이너 안에서 영문 OCR 모델 다운로드 성공
- 1280×720·10fps·6초 인쇄체 합성 영상을 HTTP로 업로드하여 판서 1개, 영문 OCR 완료, FFmpeg 재생 사본 조회 확인
- 앱 컨테이너 재시작 후 동일 작업·OCR·재생 파일 조회 성공
- Basic 인증을 켠 별도 임시 컨테이너에서 healthcheck 성공
- ngrok 고정 이미지에서 버전 3.39.13과 설정 검증 성공. 최초 `:ro` 마운트는 Fedora SELinux가 거절했으며 `:ro,z`로 수정한 후 설정 읽기가 통과했습니다. 별도 SELinux 정책은 추가하지 않았습니다.
- Python·ngrok 이미지 manifest의 AMD64/ARM64 지원과 lock 파일의 37개 패키지에 대한 Python 3.11 ARM64 wheel 다운로드 성공

ARM64 wheel 존재 확인은 Jetson에서의 실제 실행을 대신하지 않습니다. Jetson 컨테이너 실행·GPU 실행·실제 ngrok 공개 연결 전환은 이번 검증에 포함하지 않았으며 기존 Jetson 서비스를 변경하지 않았습니다.

재현용 업로드 검사: `.venv/bin/python scripts/smoke_docker.py --base-url http://127.0.0.1:18765 --ocr`. 출력된 job ID를 재시작 후 `--job JOB_ID`로 지정하면 영속 결과를 다시 확인할 수 있습니다. 실제 강의의 정확도나 처리 성능 수치로 사용하지 않습니다.
