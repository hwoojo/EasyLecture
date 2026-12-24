# EasyLecture

강의 영상에서 칠판·화이트보드 판서 구간을 추출하고 가려진 부분을 보완한 뒤, OCR 텍스트와 음성 전사를 원본 영상 시점과 함께 확인할 수 있는 로컬 웹 앱입니다.

**2026 세종대학교 AI로봇학과 학술제** 제출을 위해 개발한 프로젝트입니다. 추가 기능 개발 계획은 없지만, 로컬 환경이나 Docker에서 바로 설치해 사용할 수 있도록 정리해 두었습니다.

## 주요 기능

- **판서 구간 추출**: OpenCV 변화 분석으로 필기가 완성되거나 지워지기 직전의 대표 프레임을 페이지 단위로 정리합니다. 선택적으로 YOLO26n-seg 사람 분할이나 FCN-LectureNet V34 심층 모드(`--analysis-mode deep`)를 사용할 수 있습니다.
- **가림 영역 복원**: 교수자 등으로 칠판 일부가 가려진 경우, 같은 판서 상태의 다른 시점 관측 프레임에서 실제로 보였던 영역만 합성해 보완합니다. 합성 근거와 원본 프레임을 함께 저장합니다.
- **로컬 판서 OCR**: RapidOCR ONNX 모델로 영문 및 한글·영문 텍스트와 영역 크롭을 추출합니다. 수식의 LaTeX 변환은 포함하지 않습니다.
- **음성 전사 및 원본 연동**: SRT/VTT/JSON 자막을 입력하거나 `faster-whisper`로 로컬 음성 전사를 실행할 수 있으며, 웹 뷰어에서 각 판서와 전사문을 원본 영상 시점과 바로 대조할 수 있습니다.
- **Jetson Orin NX GPU 가속 및 배포(선택)**: 기본은 로컬 CPU 실행입니다. Jetson Orin NX(JetPack 5.1.3) 환경에서는 TensorRT 기반 사람 분할·OCR 서비스와 CUDA Whisper 컨테이너를 연결해 병렬로 처리할 수 있습니다.

## 빠른 시작

### 요구 사항

- Python 3.11 이상
- FFmpeg 및 `ffprobe` (브라우저 재생용 H.264/AAC 사본 생성 시 `libx264`, AAC 인코더 필요)
- Bash 셸 (Linux, macOS 또는 Windows WSL)

### 설치 및 실행

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[ocr]'
easylecture ocr-models --language en   # 한글·영문 모델은 --language ko
./serve.sh
```

앱은 `http://127.0.0.1:8765`에서 열립니다. `--port 8888`로 포트를 바꾸거나 `--no-browser`로 브라우저 자동 열기를 끌 수 있으며, 종료는 실행한 터미널에서 `Ctrl+C`입니다. 내려받은 모델 가중치(`models/`)와 업로드·분석 결과(`data/`)는 Git에서 제외되며 각자 로컬에 생성됩니다.

### 웹 화면 사용 흐름

1. **강의 등록**: 지원 영상(`.mp4`, `.mkv`, `.mov`, `.webm`, `.avi`, `.mts`, `.m4v`)과 선택 자막(`.srt`, `.vtt`, `.json`)을 올리고 OCR 언어(영문 / 한글·영문 / 생략)를 선택합니다.
2. **판서 확인**: 분석이 끝나면 페이지별 최종 판서와 원본 프레임을 전환해 비교하고, 추출된 OCR 텍스트를 확인·복사할 수 있습니다.
3. **영상·전사 연동**: 전사문을 검색하거나 항목을 눌러 원본 영상의 해당 시점으로 바로 이동합니다.
4. **정리 및 복원**: 필요 없는 판서나 강의는 삭제한 뒤 휴지통·삭제한 판서 목록에서 복원하거나 영구 삭제할 수 있습니다.

## 선택 기능 및 CLI

### Whisper 음성 전사

```bash
python -m pip install -e '.[stt]'

# CLI 첫 실행 시 모델 자동 다운로드 허용
easylecture process lecture.mp4 --out data/my-lecture \
  --model base --language ko --allow-download

# 웹 UI에서 쓰려면 모델을 미리 내려받기 (웹은 로컬 모델만 읽음)
python -c "from faster_whisper.utils import download_model; download_model('base', output_dir='models/whisper/base')"
```

웹 화면의 분석 설정에서는 `models/whisper/<이름>/`에 저장된 모델(예: `base`, `small`)만 오프라인으로 사용합니다. CLI에서는 `--model /path/to/ctranslate2-model`처럼 로컬 CTranslate2 모델 폴더를 직접 지정할 수도 있습니다.

### 선택 분석 옵션 (YOLO 사람 분할 / LectureNet 심층 모드)

- **YOLO26n-seg 사람 분할**: `python -m pip install -e '.[person]'` 후 가중치 경로를 `EASYLECTURE_PERSON_MODEL`에 지정하면 판서 선택·복원 시 사람 마스크로 활용할 수 있습니다.
- **LectureNet 심층 모드**: `python -m pip install -e '.[deep]'` 후 `easylecture lecturenet-model`로 가중치를 내려받고, CLI에 `--analysis-mode deep`을 넘겨 실행합니다.

### 주요 CLI 명령

```bash
# 자막과 함께 판서 추출·복원·OCR 실행
easylecture process lecture.mp4 --out data/my-lecture \
  --subtitles lecture.srt --board auto --ocr ko

# 기존 분석 결과에 OCR만 추가
easylecture ocr data/my-lecture --language en

# CLI 분석 결과를 웹 뷰어에서 열기
easylecture serve --record data/my-lecture
```

기본 관측 간격은 0.5초이며 `--sample-seconds`, `--roi x,y,w,h`(0-1 비율), `--ocr off`, `--analysis-mode deep` 등의 옵션을 지원합니다. 전체 CLI 옵션과 결과 파일 구조는 [사용 안내](docs/USER_GUIDE.md)에 정리되어 있습니다.

### Docker 및 Jetson 실행

로컬에서 CPU 컨테이너로 실행한 뒤, OCR 모델을 볼륨에 한 번 내려받아 사용합니다.

```bash
cp .env.example .env
docker compose up -d --build --wait app
docker compose run --rm app easylecture ocr-models --language en   # 한글·영문은 --language ko
```

기본 접속 주소는 `http://127.0.0.1:18765`입니다. Jetson 배포와 GPU 서비스 구성은 [Docker 실행과 Jetson 배포](docs/DOCKER_DEPLOY.md), [Jetson 시연 서버 배포](docs/JETSON_DEPLOY.md), [Jetson Orin NX GPU 추론](docs/JETSON_GPU.md), [Whisper CUDA와 병렬 처리](docs/WHISPER_GPU_PARALLEL.md)를 참고하세요.

## 주요 환경 변수

| 변수 | 용도 | 기본값 / 비고 |
| --- | --- | --- |
| `EASYLECTURE_OCR_MODELS` | RapidOCR ONNX 모델 디렉터리 | `models/ocr` |
| `EASYLECTURE_WHISPER_MODELS` | Whisper CTranslate2 모델 디렉터리 | `models/whisper` |
| `EASYLECTURE_PERSON_MODEL` | 로컬 YOLO26n-seg 가중치 파일 경로 | 선택 (`EASYLECTURE_PERSON_URL` 미사용 시) |
| `EASYLECTURE_LECTURENET_MODEL` | FCN-LectureNet V34 가중치 파일 경로 | `models/segmentation/lecturenet_v34.dat` |
| `EASYLECTURE_ALLOWED_HOSTS` | 외부 접속 허용 호스트(쉼표 구분) | `localhost`, `127.0.0.1`, `[::1]` |
| `EASYLECTURE_AUTH_USER` / `EASYLECTURE_AUTH_PASSWORD` | 선택 HTTP Basic 인증 계정 | 두 값을 함께 설정할 때만 활성화 |

## 저장소 구조

```text
easylecture/    영상 분석, 판서 추출·복원, OCR, 전사, 로컬 웹 서버 및 UI
deploy/         Docker, systemd, Jetson TensorRT·Whisper GPU 서비스 구성
scripts/        평가, 진단, 실험 실행 및 Jetson 배포 스크립트
tests/          단위 및 시스템 테스트
docs/           사용 안내, 아키텍처, 배포 문서 및 실험 기록 아카이브
experiments/    학술제 개발 과정의 정량·정성 실험 결과 로그 및 JSON
```

## 테스트

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

고정 의존성 목록은 `requirements-lock.txt`, `requirements-ocr-lock.txt`, `deploy/docker/requirements-cpu.lock`에 있습니다.

## 문서

- [전체 문서 목록](docs/README.md)
- [사용 안내와 CLI 옵션](docs/USER_GUIDE.md)
- [아키텍처와 데이터 계약](docs/ARCHITECTURE.md)
- [Docker 실행과 Jetson 배포](docs/DOCKER_DEPLOY.md)
- [제3자 구성 요소와 라이선스](THIRD_PARTY.md)

## 알려진 한계

- 고정 카메라 환경을 기준으로 설계되어 큰 카메라 이동·줌, 강한 반사광, 저대비 필기, 복잡한 배경에서는 판서 경계 분리나 가림 복원 품질이 떨어질 수 있습니다.
- 수식 인식 및 LaTeX 변환은 지원하지 않습니다.
- 단일 사용자 로컬·소규모 시연 환경을 전제로 하며, 멀티 유저 계정 시스템과 서버 재시작 후 중단된 작업의 자동 재개는 구현하지 않았습니다.

## 라이선스

애플리케이션 코드는 [MIT License](LICENSE)를 따릅니다. 외부 라이브러리, 모델 가중치, 실험 데이터셋(MIT OCW, AccessMath 등)의 출처와 라이선스는 [THIRD_PARTY.md](THIRD_PARTY.md)를 참고하세요.
