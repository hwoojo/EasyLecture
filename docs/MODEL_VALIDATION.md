# 판서 검출 평가

최종 장면에 교수가 남는 문제는 이 문서의 픽셀 평가와 별개입니다. 장면 단위 평가와 Segmentation 비교는 [SCENE_VALIDATION.md](SCENE_VALIDATION.md)를 기준으로 봅니다.

웹에서는 OpenCV 기반 처리 경로를 사용합니다. LectureNet 실험 경로는 CLI에 보존하지만 웹의 모드 선택과 모델 다운로드는 제거했습니다. 원본·복원·텍스트는 기능 이름으로 표시합니다.

## 기존 출력의 오검출·미검출 진단

실행: `.venv/bin/python scripts/evaluate_frozen_ink_errors.py`
결과: `experiments/detection-errors/baseline.json`

입력은 `experiments/ab-refinement/current-evaluation`의 기존 출력이며 새 영상 추론 결과가 아닙니다. AccessMath 공식 키프레임 정답과 비교합니다. 주석의 무효 영역을 제외하고, 31×31 타원 Blackhat과 임계값 10·20·30, 위치 허용 오차 3픽셀을 사용합니다. 픽셀 수 기준이며 OCR 단어 오류나 판서 구간 분할 오류를 뜻하지 않습니다. 완성 판서에 나중에 추가된 필기가 포함될 수 있으므로 그 시점의 정답과 다를 수 있습니다.

임계값 20에서 원본·복원 결과의 수치는 동일했습니다.

| 강의 | 정답 시점 수 | 오검출 픽셀 | 미검출 픽셀 |
|---|---:|---:|---:|
| lecture01 | 3 | 10,479 | 11,718 |
| lecture02 testing | 10 | 129 | 1,680 |
| lecture06 additional | 4 | 632 | 10,586 |

이 표본에서는 미검출 픽셀이 더 많습니다. 이 결과만으로 Segmentation 필터를 기본 적용하지 않습니다. 후보를 제거하는 필터는 미검출을 늘릴 수 있습니다. 다음 검증은 실제 시연 영상에서 정답 프레임과 필기 영역을 고정하고 현재 경로를 새로 실행하여, 오검출·미검출·처리 시간을 함께 비교하는 것입니다. 오검출이 우세하면 OpenCV 후보를 Segmentation으로 검증하는 경로를 같은 입력에서 비교합니다. 임계값은 testing 정답에 맞춰 조정하지 않습니다.

## Jetson GPU 상태

장비 확인: L4T R35.5.0, CUDA 11.4 설치 경로 존재. 앱 Python 3.11의 ONNX Runtime 1.32.0은 Azure·CPU provider만 제공하므로 OCR은 CPU 실행입니다. CUDA 설치 경로가 있다는 것만으로 GPU 추론이 활성화되지는 않습니다.

공식 ONNX Runtime 빌드 안내는 JetPack 5.x에서 ONNX Runtime 1.17 이후 CUDA 11.8 이상을 요구합니다: https://onnxruntime.ai/docs/build/eps.html
JetPack 5.1.3의 기본 CUDA는 11.4.19입니다: https://developer.nvidia.com/embedded/jetpack-sdk-513

현재 OCR 의존성은 ONNX Runtime 1.23 이상입니다. 기존 장비에 임의의 GPU wheel을 덮어쓰지 않았으며 GPU 추론은 아직 구성하지 않았습니다. 호환되는 별도 런타임 또는 CUDA 업그레이드 경로를 검증한 뒤 실제 GPU provider와 모델 추론 성공을 확인해야 합니다. OpenCV 처리 전체가 CUDA 설치만으로 가속되지는 않습니다.
