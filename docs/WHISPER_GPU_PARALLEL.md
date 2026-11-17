# Whisper CUDA와 병렬 처리

Whisper는 Jetson 전용 Docker 서비스에서 CUDA INT8_FLOAT16으로 실행합니다. 앱의 `EASYLECTURE_WHISPER_URL`이 해당 서비스를 선택합니다. 모델 이름·모델 파일 해시·실행 코드·CTranslate2 라이브러리 해시를 전사 캐시에 포함합니다. GPU 요청 실패는 전사 실패로 기록합니다.

## 처리 흐름

입력을 확인하고 원본 사본을 만든 뒤 음성 전사를 별도 작업으로 시작합니다. 프레임 추출·OpenCV 분석·판서 후보 검증·복원은 동시에 진행합니다. 한 페이지의 복원이 완료되면 해당 페이지의 OCR을 별도 큐에 전달합니다. OCR은 다음 페이지의 복원과 겹쳐 실행할 수 있습니다. 전사·판서·OCR 작업을 모두 수집한 뒤 자막 연결과 최종 결과를 저장합니다.

OCR 큐는 한 스레드에서 순서대로 처리해 RapidOCR 엔진을 재사용합니다. 음성 전사도 별도 한 스레드에서 요청하며 CUDA 작업은 전용 컨테이너가 수행합니다. 각 단계의 시작·종료 시각과 페이지별 OCR 배치 시각은 결과의 `timings`에 기록합니다. 전체 시간은 병렬 작업이 모두 끝난 시점까지 측정합니다.

같은 기록을 재처리할 때 복원 캐시가 적중한 페이지도 OCR 큐에 전달합니다. OCR 캐시 적중·GPU 호출 횟수를 페이지별 결과에서 합산합니다. GPU 전사는 기존 CPU 전사 캐시와 구분됩니다.

## JetPack 5 실행 환경

Orin NX의 CUDA 11.4·cuDNN 8.6에 맞춰 CTranslate2 4.4.0을 소스에서 빌드했습니다. GPU 컨테이너는 Python 3.8·faster-whisper 1.0.3을 사용하고, Python 3.11 앱은 WAV 파일을 스트리밍 전송합니다. GPU 서비스는 모델 한 개를 메모리에 재사용하며 모델을 바꿀 때 기존 객체를 해제합니다. 긴 전사 중에도 상태 조회가 응답하고 전사 요청은 순서대로 실행합니다.

빌드 설정의 CUDA·cuDNN 옵션은 [CTranslate2 빌드 정의](https://github.com/OpenNMT/CTranslate2/blob/v4.4.0/CMakeLists.txt)에, Python 3.8 지원은 [faster-whisper 1.0.3 패키지 설정](https://github.com/SYSTRAN/faster-whisper/blob/v1.0.3/setup.py)에 있습니다. 소스 참조는 `8f4d134b5a71f452a5d0f86fd1fa134a355e2547`로 고정했습니다. NVIDIA 기반 이미지는 기존 TensorRT 서비스와 같은 digest를 사용합니다.

Jetson에서 다음 명령으로 빌드합니다. 호스트 CUDA 컴파일러와 cuDNN 헤더를 임시 빌드 컨테이너에 제공하고 결과 라이브러리·Python wheel로 런타임 이미지를 생성합니다.

```bash
sudo bash deploy/whisper-gpu/build-jetson.sh
```

Compose GPU 구성의 `whisper-gpu` 서비스는 앱 모델 볼륨을 공유합니다. 준비한 Whisper 모델 폴더가 그 볼륨의 `whisper/` 아래에 있어야 합니다. 기존 호스트 앱에서 사용하는 설정은 다음과 같습니다.

```dotenv
EASYLECTURE_WHISPER_URL=http://127.0.0.1:18092
```

실제 GPU 컨테이너는 `easylecture-whisper-gpu`, 포트는 호스트 loopback `18092`, 모델 마운트는 `~/easylecture-service/shared/models/whisper:/models:ro`입니다. 새로운 모델 파일을 추가하거나 교체하면 GPU 서비스를 재시작해 파일 해시 목록을 갱신합니다.

## 검증

`tiny`, `base`, `small`, `medium`, `large-v3` 모두 직접 만든 flite 영어 합성 음성을 CUDA에서 전사했습니다. 각 모델의 응답에 `device=cuda:0`, `compute_type=int8_float16`을 확인했습니다. 이 검사는 실제 강의의 언어별 인식 정확도나 모델 간 성능 순위를 평가한 자료로 해석할 수 있는 범위가 제한됩니다.

전체 회귀 테스트 124개가 통과했습니다. 전사가 OCR 시작까지 살아 있는 상태에서 두 작업이 겹치는 검사, 첫 페이지 OCR이 다음 페이지 복원 전에 시작하는 검사, 복원 캐시 재사용, GPU 실패 재시도와 CPU/GPU 캐시 구분을 포함합니다.

## 실제 서빙 비교

앱 커밋 `d3eb22d`를 Jetson에 배포하고 `EASYLECTURE_WHISPER_URL=http://127.0.0.1:18092`를 활성화했습니다. 앱과 ngrok은 active, Whisper GPU 컨테이너는 healthy·`unless-stopped` 상태를 확인했습니다.

공개 Stanford 약 28초 판서 영상에 직접 만든 flite 영어 음성을 반복해 붙인 동일 파일로, Whisper `small`·영어·한글 OCR·0.5초 샘플링·판서 복원을 포함한 새 작업을 각 1회 실행했습니다. 강제 재생 사본 변환은 생략했습니다.

| 항목 | 기존 순차 처리·CPU 전사 | 병렬 처리·GPU 전사 |
|---|---:|---:|
| 전체 처리 | 25.228초 | 16.260초 |
| 전사 단계 | 8.184초 | 4.694초 |
| 판서 페이지 수 | 3 | 3 |

전사 단어열은 구두점·공백을 정규화해 비교했을 때 일치했습니다. 새 작업은 Whisper `cuda:0`과 OCR GPU 호출 5회·CPU 우회 0회를 기록했습니다. 두 작업 모두 공개 ngrok 결과를 확인했습니다.

새 작업의 상대 시각에서 전사는 0.028~4.723초, 판서 분석은 1.320~9.457초에 실행됐습니다. 첫 페이지 OCR은 11.247초에 시작했고 페이지 복원 전체는 16.121초에 끝났습니다. OCR 배치의 실제 처리 시간 합은 1.549초이며, 첫 배치 시작부터 마지막 배치 종료까지의 구간은 페이지 준비 대기를 포함해 5.012초입니다.

기록은 `experiments/whisper-orin/parallel-before.json`, `parallel-after.json`, `whisper-gpu-check.json`입니다. CPU 실행은 faster-whisper 1.2.1·CTranslate2 4.9.0·INT8·4스레드, GPU 실행은 faster-whisper 1.0.3·CTranslate2 4.4.0·INT8_FLOAT16입니다. 이 비교는 GPU 전사·엔진 재사용·병렬 스케줄링을 함께 적용한 서비스 전체 변경의 관측값입니다. 언어별 실제 강의 정확도와 장시간 처리 성능은 추가 측정이 필요합니다. 모델 초기화·운영체제 파일 캐시·열 상태는 통제하지 않았습니다.
