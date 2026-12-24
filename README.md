# EasyLecture

강의 영상을 분석해 판서가 완성되는 흐름을 기록하고, 각 결과를 원본 영상과 확인하는 로컬 웹 앱입니다. 누적 판서를 구간별로 정리하고(A), 같은 판서 상태의 여러 관측에서 가려진 부분을 보완하며(B), 판서 이미지에서 문자를 인식합니다(C). A/B와 OCR은 CPU에서 로컬로 실행합니다.

현재 버전은 **V1.1**입니다. A/B/C(OCR)와 선택 기능으로 음성 전사 및 자막 입력을 제공합니다.

## V1.1 변경 내역 · 심층 모드 추가

강의 등록에서 **빠른 모드 · OpenCV** 또는 **심층 모드 · LectureNet**을 선택할 수 있습니다. 기본값은 빠른 모드입니다. 심층 모드는 공개 FCN-LectureNet V34로 필기 획을 감지해 A의 대표 원본 선택과 B의 관측 기반 복원에 사용합니다. 처리 시간은 영상 해상도와 프레임 수에 따라 늘어납니다.

심층 모드를 사용하려면 저장소의 가상환경에서 모델을 한 번 준비합니다. 아래 CPU PyTorch 설치 명령은 Linux/WSL용입니다. macOS에서는 `.[deep]` 설치가 PyTorch도 설치합니다.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[deep]'
easylecture lecturenet-model
easylecture process lecture.mp4 --out data/my-lecture-deep --analysis-mode deep --ocr off
```

웹에서는 실행 환경을 설치한 뒤 강의 등록 화면에서 **LectureNet 모델 다운로드**를 눌러 가중치를 받을 수 있습니다. 다운로드가 끝나면 심층 모드를 선택해 강의를 등록하세요. 내 강의 목록과 상세 화면에서 처리에 사용한 모드를 확인할 수 있습니다.

가중치는 `models/segmentation/lecturenet_v34.dat`에 저장됩니다. `EASYLECTURE_LECTURENET_MODEL`로 파일 위치를 바꿀 수 있습니다. [외부 영상 비교](docs/EXTERNAL_BOARD_COMPARISON.md)

## A/B/C

| 단계 | 역할 |
| --- | --- |
| **A · 판서 선택** | 한 영상에서 판서가 완성·수정·삭제되는 구간을 정리합니다. 교수자 가림이 적고 판서가 잘 보이는 원본 프레임을 골라 판서 단위로 기록합니다. 한 강의에 판서가 여러 개 생길 수 있습니다. |
| **B · 판서 복원** | A의 원본에서 가려진 부분이 중요할 때, 같은 판서 상태의 다른 시점 관측으로 보완합니다. 다른 상태의 필기는 섞지 않으며 복원 근거와 원본 프레임을 함께 보관합니다. |
| **C · OCR** | 선택된 판서 이미지에서 글자와 위치를 인식해 원본 영역과 함께 저장합니다. 영문·한글 모델을 지원합니다. 수식의 LaTeX 변환은 아직 포함하지 않습니다. |

## 빠른 시작

### 요구 사항

- Python 3.11 이상
- FFmpeg와 `ffprobe`
- Bash 셸(Linux/macOS 또는 Windows WSL)

### 설치 및 실행

저장소 루트에서 앱을 설치하고 OCR 모델을 준비합니다. 모델 파일은 저장소에 포함하지 않으며, 명령을 실행하면 `models/` 아래에 내려받습니다.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[ocr]'
easylecture ocr-models --language en
./serve.sh
```

OCR 모델 준비 명령은 네트워크에서 파일을 내려받아 `models/ocr/`에 저장합니다. `easylecture ocr-models --language ko`를 추가로 실행하면 한글 모델도 준비됩니다. 앱은 `http://127.0.0.1:8765`에서 열립니다. `./serve.sh --port 8888`로 포트를 바꿀 수 있고, `./serve.sh --no-browser`는 브라우저를 자동으로 열지 않습니다. 서버 종료는 실행한 터미널에서 `Ctrl+C`입니다.

`ffmpeg`와 `ffprobe`는 운영체제 패키지 관리자로 설치합니다. MP4V·MKV 등 브라우저에서 재생하기 어려운 영상은 H.264/AAC 사본을 만들 수 있습니다. 이때 FFmpeg 빌드에 `libx264`와 AAC 인코더가 필요합니다.

### 첫 영상 등록

웹 화면에서 영상을 등록합니다. 업로드 영상과 분석 결과는 저장소의 `data/`에 생성되며 Git에서 제외됩니다. 자막이 있으면 SRT, VTT 또는 지원되는 JSON 파일을 함께 넣을 수 있습니다. Whisper 전사를 사용하려면 아래 선택 설치를 확인하세요.

## CLI 사용

```bash
# 자막을 사용한 판서 기록
easylecture process lecture.mp4 --out data/my-lecture \
  --subtitles lecture.srt --board auto

# 기존 기록에 OCR 추가
easylecture ocr data/my-lecture --language en

# 기존 분석 결과를 웹에서 열기
easylecture serve --record data/my-lecture
```

영상 처리에는 기본적으로 0.5초 관측 간격을 사용합니다. 더 촘촘한 관측은 `--sample-seconds 0.25`, 칠판 영역 지정은 `--roi x,y,w,h`(영상 크기에 대한 0~1 비율), A/B 외에 C를 생략하려면 `--ocr off`를 사용할 수 있습니다. 전체 명령 옵션과 결과 파일 구조는 [사용 안내](docs/USER_GUIDE.md)를 참고하세요.

## 모델 다운로드

가중치 파일은 Git에서 제외합니다. 각자 필요한 모델을 내려받으면 실행한 위치와 관계없이 저장소의 `models/` 아래에 저장됩니다. 첫 다운로드에는 인터넷 연결이 필요합니다.

### OCR

영문 또는 한글·영문 모델을 직접 준비합니다. 모델은 저장소의 `models/ocr/`에 저장됩니다.

```bash
easylecture ocr-models --language en
easylecture ocr-models --language ko
```

둘 중 필요한 언어만 내려받으면 됩니다. 내려받은 모델은 로컬에서 사용하며, 저장 위치를 바꾸려면 `EASYLECTURE_OCR_MODELS`를 설정합니다.

### Whisper 음성 전사

음성 전사는 선택 기능입니다. 먼저 추가 의존성을 설치한 다음 원하는 Whisper 모델을 지정해 첫 실행에서 다운로드를 허용합니다.

```bash
python -m pip install -e '.[stt]'
easylecture process lecture.mp4 --out data/my-lecture \
  --model base --language ko --allow-download
```

이 예시는 `models/whisper/base/`에 모델을 받습니다. 웹 화면에서는 전사 설정에서 모델 이름을 입력하고 첫 다운로드를 허용하세요. 이후에는 저장된 모델을 오프라인으로 사용할 수 있습니다. 저장 위치는 `EASYLECTURE_WHISPER_MODELS`로 지정합니다. OCR 위치는 `EASYLECTURE_OCR_MODELS`로 바꿀 수 있습니다.

## 구조

```text
easylecture/       영상 분석, A/B/C 처리, 로컬 웹 서버와 화면
scripts/           평가·진단·실험 실행 도구
tests/             단위 및 시스템 테스트
docs/              사용 안내, 아키텍처, 설계·평가 보고서
experiments/       실험 결과, 비교 자료, 실행 기록
research/          OCR·관련 구현 조사 자료
models/            내려받은 모델 파일(개인별 로컬, Git 제외)과 해시 인덱스
data/              로컬 업로드·처리 결과(Git 제외)
```

일반적인 처리 흐름은 다음과 같습니다.

```text
영상 → 프레임·시간 정보 추출 → 판서 구간과 후보 분석(A)
     → 완성 판서별 원본 선택(A) → 필요할 때 관측 기반 복원(B)
     → 선택된 판서 이미지의 OCR(C) → 원본 근거와 함께 웹에서 탐색
```

핵심 코드:

- `easylecture/pipeline.py`: 단계 연결, 캐시, 진행 상태
- `easylecture/pages.py`: 누적 판서 구간과 대표 원본 선택(A)
- `easylecture/page_restore.py`: 같은 판서 상태에서의 부분 복원(B)
- `easylecture/ocr.py`: OCR 모델, 텍스트 영역, 원본 crop(C)
- `easylecture/transcript.py`: 자막과 선택적 Whisper 전사
- `easylecture/server.py`, `easylecture/static/`: 로컬 API와 웹 UI
- `easylecture/launcher.py`, `serve.sh`: 저장소 위치를 기준으로 앱 실행

## 개발

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

OCR과 음성 전사는 각각 `.[ocr]`, `.[stt]` 선택 의존성입니다. 고정된 개발 의존성 전체는 `requirements-lock.txt`와 `requirements-ocr-lock.txt`를 참고하세요.

## 문서

- [프로젝트 현황, 실험 기록, 다음 작업](docs/PROJECT_STATUS.md)
- [사용 안내와 CLI 옵션](docs/USER_GUIDE.md)
- [아키텍처와 데이터 계약](docs/ARCHITECTURE.md)
- [개발 범위와 로드맵](docs/ROADMAP.md)
- [A/B 개선 보고서와 최신 결과](docs/AB_REFINEMENT.md)
- [판서 세그멘테이션 조사와 첫 실험 목표](docs/SEGMENTATION_SURVEY.md)
- [공개 체크포인트 실행 비교](docs/SEGMENTATION_COMPARISON.md)
- [V1 OCR 구현과 실행 결과](docs/V1_OCR.md)
- [검증 기록과 남은 한계](docs/VALIDATION.md)
- [AccessMath 재현 및 비교](docs/ACCESSMATH.md)
- [첫 처리 최적화와 전후 측정](docs/FIRST_RUN_OPTIMIZATION.md)
- [제3자 구성 요소와 라이선스](THIRD_PARTY.md)

## 라이선스

프로젝트 자체의 라이선스는 아직 지정되지 않았습니다. 제3자 라이브러리와 모델의 출처·라이선스는 [THIRD_PARTY.md](THIRD_PARTY.md)에 정리되어 있습니다.

![EasyLecture 웹 뷰어](docs/viewer-desktop.png)

## Docker 실행

로컬 개발 후 Jetson에서 컨테이너를 빌드·배포하려면 [Docker 실행과 Jetson 배포](docs/DOCKER_DEPLOY.md)를 참고하세요. CPU 앱·OCR·FFmpeg와 별도 ngrok 구성을 제공하며 GPU 환경은 독립적으로 검증합니다.

## Jetson 시연 서버

Tailscale·SSH로 로컬 코드를 배포하고 ngrok HTTPS 주소로 팀원에게 공유할 수 있습니다. [설정과 배포·상태·로그 조회 안내](docs/JETSON_DEPLOY.md)를 참고하세요.

```bash
./scripts/deploy-jetson.sh deploy jetson
./scripts/deploy-jetson.sh status jetson
./scripts/deploy-jetson.sh logs jetson
```
