# Jetson Orin NX GPU 추론

JetPack 5.1.3 / L4T R35.5.0 / CUDA 11.4 / TensorRT 8.5.2.2에서 사람 Segmentation과 OCR 신경망을 CUDA로 실행하는 경로를 구현했습니다. 앱은 Python 3.11, GPU 서비스는 NVIDIA 컨테이너의 Python 3.8 바인딩을 사용합니다. 앱이 lossless PNG 프레임을 내부 HTTP로 전달하고 GPU 서비스가 사람 마스크를 반환합니다.

- 앱의 `EASYLECTURE_PERSON_URL`이 GPU 서비스를 선택합니다. 응답의 CUDA·TensorRT 실행 정보를 확인하고 모델·엔진 식별자를 분석 캐시에 포함합니다.
- GPU 서비스는 CUDA 메모리 전송과 TensorRT 실행을 수행합니다. 전처리·마스크 후처리, OpenCV 판서 분석·프레임 합성, OCR 문자 디코딩은 CPU에서 실행합니다. OCR 검출과 한글·영문 인식 신경망은 `EASYLECTURE_OCR_URL`로 GPU 서비스를 선택합니다.
- 외부 진단 포트는 Jetson의 loopback `18090`입니다. Compose 앱은 내부 주소 `http://person-gpu:8090`을 사용합니다.

## 실제 확인

출처는 `experiments/gpu-orin/benchmark.json`입니다. Orin NX 16GB, 기존 MAXN 전력 모드, CPU ONNX Runtime 1.32.0 4스레드, TensorRT 8.5.2.2 FP16 활성화, 모델 입력 1×3×640×640, warmup 5회 후 15회 측정했습니다. 공개 [TIB Stanford 강의](https://av.tib.eu/media/15011)의 교수 장면 3개를 반복 사용했습니다.

| 항목 | 중앙값 |
|---|---:|
| CPU ONNX 모델 실행 | 128.1ms |
| GPU TensorRT 실행과 CPU/GPU 메모리 복사 | 23.6ms |
| PNG 인코딩·HTTP·전후처리를 포함한 GPU 서비스 왕복 | 50.1ms |

CPU/GPU 마스크 IoU 최솟값은 0.9962였습니다. 모델 실행 비교 약 5.4배는 위 조건의 추론 시간 비율입니다. 전체 영상 처리 배속이나 장면 선택 정확도를 나타내지 않습니다. FP16 엔진 빌드 중 subnormal 가중치 변환 경고가 발생했으며 위의 실제 마스크 비교로 수치 차이를 확인했습니다.

GPU 검사는 Python 3.8.10에서 CUDA compute capability 8.7, CUDA runtime 11040, 실제 모델 출력 `(1,116,8400)`과 `(1,32,160,160)`을 확인했습니다. 앱 처리 결과의 `person_model.remote_person`에 TensorRT·CUDA·ONNX·엔진 식별자가 기록됩니다.

## 로컬 개발과 Jetson 배포

코드와 변환 스크립트는 로컬 저장소에서 관리합니다. ONNX는 로컬에서 내보내고, TensorRT 엔진은 대상 Jetson에서 빌드합니다.

```bash
.venv/bin/python -m pip install -r deploy/gpu/requirements-export.txt
.venv/bin/python deploy/gpu/export_person.py models/segmentation/yolo26n-seg.pt
```

현재 사용하는 모델을 유지하는 export 옵션은 static 640×640, ONNX opset 12, raw segmentation 출력입니다. 원본 `.pt`와 ONNX의 SHA-256은 export JSON에 기록합니다. 모델 파일은 소스 저장소와 별도로 Jetson의 모델 디렉터리에 전송합니다.

Jetson에서 기존 Docker 배포 폴더를 사용한다면 다음처럼 실행합니다. GPU 모델 폴더에는 `yolo26n-seg.onnx`가 있어야 합니다.

```bash
export EASYLECTURE_GPU_MODELS="$HOME/easylecture-gpu/models"
docker compose -f compose.yaml -f compose.jetson-gpu.yaml build person-gpu
docker compose -f compose.yaml -f compose.jetson-gpu.yaml up -d person-gpu
docker compose -f compose.yaml -f compose.jetson-gpu.yaml logs -f person-gpu
```

처음에는 GPU에 맞는 FP16 엔진을 빌드합니다. 이번 장비에서는 첫 빌드에 약 12분이 걸렸습니다. 엔진은 `gpu-engines` 볼륨에 보존하며 ONNX SHA-256·TensorRT 버전·GPU 아키텍처·CUDA runtime·정밀도 설정이 달라지면 다시 빌드합니다. 엔진 빌드 완료와 GPU warmup 후 `/health`가 정상 응답합니다.

검증 후 앱도 같은 Compose 구성으로 실행합니다.

```bash
docker compose -f compose.yaml -f compose.jetson-gpu.yaml up -d --wait app
```

기존 호스트 systemd 앱을 사용하는 경우에는 검증한 코드 버전을 배포하고 `service.env`에 다음 설정을 지정하면 같은 GPU 서비스를 호출할 수 있습니다.

```dotenv
EASYLECTURE_PERSON_URL=http://127.0.0.1:18090
EASYLECTURE_OCR_URL=http://127.0.0.1:18090
```

## GPU 검사와 비교

GPU 서비스의 엔진이 준비된 후 실행합니다. 기본 엔진 볼륨 이름은 `easylecture_gpu-engines`입니다. 다른 Compose project name을 사용하면 `EASYLECTURE_GPU_ENGINE_VOLUME`도 지정합니다.

```bash
docker compose -f compose.gpu-check.yaml run --rm gpu-check
```

검사는 실제 TensorRT 엔진을 로드하고 CUDA에서 실행한 뒤 출력 형태와 유한 값을 확인합니다. GPU 서비스의 Python에는 앱의 Python 3.11 요구사항을 적용하지 않습니다.

같은 Jetson CPU와 GPU를 비교하는 명령은 다음과 같습니다. 이 명령은 ONNX Runtime이 설치된 앱의 Python 환경에서 실행합니다.

```bash
python deploy/gpu/verify.py --onnx models/segmentation/yolo26n-seg.onnx \
  --images frame-one.png frame-two.png frame-three.png \
  --url http://127.0.0.1:18090 --repeats 15 --out gpu-comparison.json
```

`minimum_mask_iou`가 0.98보다 낮거나 모든 테스트 장면에서 사람이 검출되지 않으면 검증이 실패합니다. 이 임계값은 FP32/FP16 경로 간 회귀 검사용이며 모델의 장면 검출 정확도 기준과는 구별합니다.

컨테이너 기반은 NVIDIA의 [L4T TensorRT r8.5.2-runtime](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/l4t-tensorrt)이며 digest `17cd2bcc…c82246`으로 고정했습니다. 엔진 빌드·GPU 추론에 필요한 호스트 NVIDIA Container Runtime을 사용합니다.

## 현재 서빙 적용 기록

앱 코드 커밋 `3595493`을 Jetson 사용자 systemd 서비스에 배포하고 `EASYLECTURE_PERSON_URL=http://127.0.0.1:18090`을 활성화했습니다. GPU 추론은 `easylecture-person-gpu` Docker 컨테이너에서 실행합니다. GPU 엔진과 메타데이터는 현재 장비의 `~/easylecture-gpu/models`, 배포한 GPU 서비스 파일과 ONNX는 `~/easylecture-gpu/runtime`에 있습니다. 서비스는 이 경로를 각각 `/engines`, `/models`에 마운트합니다. Compose 구성은 동일 경로를 이미지·모델·엔진 볼륨으로 재현할 수 있도록 제공합니다.

실제 웹 API에 공개 강의 프레임 3개로 만든 640×360·6초 영상을 등록했습니다. 작업 `0df4fb1365e1a3e99a6ac77e`는 완료됐고 판서 결과 2개, GPU 요청 10회를 확인했습니다. 공개 ngrok URL의 결과에서도 `person_model.remote_person.device=cuda:0`와 TensorRT 엔진 SHA-256이 일치했습니다. 기록은 `experiments/gpu-orin/web-check.json`입니다. 이 영상의 처리 시간 5.566초는 해당 검증 입력의 관측값이며 일반 강의 성능으로 확장하지 않습니다.

GPU 컨테이너를 재시작한 뒤 같은 엔진 SHA-256으로 정상 기동하는 것을 확인했습니다. Docker daemon은 enabled, 컨테이너 restart policy는 `unless-stopped`로 설정했습니다. GPU 서비스 구현 코드의 SHA-256도 반환하므로 후처리 코드 변경 시 앱의 관측 캐시가 갱신됩니다.

현재 배포 경로에서 직접 GPU 검사하려면 다음 명령을 사용할 수 있습니다.

```bash
docker run --rm --runtime nvidia --network none \
  -v "$HOME/easylecture-gpu/runtime/gpucheck.py:/opt/check/gpucheck.py:ro" \
  -v /etc/nv_tegra_release:/opt/check/host-l4t:ro \
  -v "$HOME/easylecture-gpu/models:/engines:ro" \
  --entrypoint python3 easylecture-person-gpu:jetpack5 /opt/check/gpucheck.py
```

관련 로컬 회귀 테스트는 58개가 통과했습니다. 사람 가림·판서 누락·복원의 품질 평가는 GPU 활성화와 별도로 계속 필요합니다.

## OCR GPU 경로와 처리 시간 최적화

GPU 서비스에 `--ocr-models`로 앱과 동일한 OCR 모델 폴더를 전달합니다. Compose에서는 앱의 `app-models` 볼륨을 읽기 전용으로 공유합니다. 준비된 모델만 로드하므로 한글·영문 모델을 추가한 뒤에는 GPU 서비스를 다시 시작해야 합니다.

OCR 검출은 최대 1600×1600, 인식은 높이 48·배치 최대 6·폭 320~2048의 동적 입력을 지원합니다. 범위를 벗어나는 입력은 기존 CPU 세션에서 처리하고 결과의 `ocr.runtime_counts.cpu_shape_fallback_calls`에 기록합니다. GPU 통신·추론 오류는 작업 오류로 전달합니다. 인식 엔진은 문자별 전체 확률 대신 GPU에서 계산한 top-1 인덱스와 점수만 반환하며 기존 RapidOCR CTC 디코더를 유지합니다.

앱은 언어·모델 파일 상태·GPU 엔진 식별자가 같은 OCR 세션을 최대 2개 재사용합니다. 판서 분석에서 이미 계산한 OpenCV 특징을 사람 검증 단계에서도 사용합니다. 전체 화면 ROI이고 원본 너비가 분석 너비 이하이면 복원 단계에서도 같은 특징을 재사용합니다. 선택한 판서 영역에 가림이 없으면 추가 후보 프레임 정합을 생략합니다.

동일 이미지 OCR 비교는 다음 명령으로 실행합니다. 모델 초기화와 warmup 시간은 반복 추론 시간과 별도로 기록합니다.

```bash
python deploy/gpu/verify_ocr.py --models models/ocr --images board.png \
  --url http://127.0.0.1:18090 --repeats 5 --out ocr-comparison.json
```

### OCR와 전체 처리 측정

Orin NX 16GB·MAXN·JetPack 5.1.3에서 직접 만든 1280×720 합성 판서를 사용했습니다. CPU는 ONNX Runtime 4스레드, GPU OCR 검출·인식은 모두 FP32이며 TF32를 비활성화했습니다. FP16 검출에서는 수식 영역이 1픽셀 이동하며 인식 문자가 달라져 FP32를 선택했습니다.

| OCR 언어 | CPU 중앙값 | GPU 서비스 중앙값 |
|---|---:|---:|
| 한글 | 614.6ms | 175.8ms |
| 영문 | 1501.1ms | 239.8ms |

출처는 `experiments/gpu-orin/ocr-benchmark-fp32.json`입니다. 각 엔진 초기화와 1회 warmup 후 같은 이미지로 5회 반복했으며 전처리·HTTP·문자 디코딩을 포함합니다. 두 언어 모두 CPU/GPU 문자열이 일치했고 GPU 경로의 CPU 우회는 0회였습니다. 합성 판서에 대한 결과이며 수기 판서의 인식 정확도 측정은 추가로 필요합니다.

같은 판서를 6초·10fps 영상으로 만든 전체 처리 비교는 `experiments/gpu-orin/pipeline-before.json`, `pipeline-after.json`에 기록했습니다. 매번 새 영상 캐시로 3회 실행했으며 0.5초 샘플링·사람 Segmentation·판서 복원·브라우저 영상 변환·한글 OCR을 포함하고 중간 장면 진단 복원은 생략했습니다.

| 항목 | 기존 | 변경 후 |
|---|---:|---:|
| 첫 작업 전체 시간 | 14.659초 | 4.596초 |
| 3회 전체 시간 중앙값 | 13.687초 | 3.548초 |
| 판서 페이지 분석 중앙값 | 1.700초 | 0.563초 |
| 판서 복원 중앙값 | 8.891초 | 0.472초 |
| OCR 단계 중앙값 | 0.834초 | 0.246초 |

페이지 수와 인식 문자열이 동일했습니다. 변경 후 각 작업은 OCR GPU 추론 2회·CPU 우회 0회를 기록했습니다. 이 입력은 사람이 없는 정지 판서여서 가림 없는 선택 프레임의 조기 반환 효과가 큽니다. 실제 강의 길이·장면 전환·가림 빈도에 따른 전체 처리 시간은 별도 측정이 필요합니다.

공개 TIB 강의의 기존 검증 프레임 3개에서도 각 1회 warmup 후 이미지당 2회 반복했습니다. CPU/GPU 문자열은 두 언어 모두 일치했고 CPU 우회는 0회였습니다. OCR 왕복 중앙값은 한글 177.1→82.1ms, 영문 552.2→100.9ms였습니다. 출처는 `experiments/gpu-orin/ocr-public-frames.json`이며 정답 전사와의 정확도 비교는 수행하지 않았습니다.

### OCR 서빙 적용

앱 커밋 `aa8f0d8`을 Jetson에 배포하고 `EASYLECTURE_OCR_URL=http://127.0.0.1:18090`을 활성화했습니다. 기존 GPU 컨테이너에 OCR 모델 폴더도 읽기 전용으로 연결했으며 검출·한글·영문 엔진을 로드했습니다. 실제 웹 업로드 작업 `cc095274ceaa3817a98e3b26`은 위 합성 6초 영상을 4.747초에 완료했고, 사람 Segmentation 3회·OCR 검출 1회·한글 인식 1회를 GPU에서 수행했습니다. OCR CPU 우회는 0회였고 공개 ngrok 결과의 엔진 식별자도 일치했습니다. 기록은 `experiments/gpu-orin/web-ocr-check.json`입니다. 관련 전체 회귀 테스트 108개가 통과했습니다.
