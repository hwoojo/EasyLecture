# 판서 키프레임과 가림 복원을 위한 세그멘테이션 조사

2026-11-09. EasyLecture의 A(완성 판서별 원본 선택)와 B(다른 시점의 관측으로 가림 복원)를 대상으로 한다.

공개 가중치를 추가 학습 없이 실행한 결과는 [체크포인트 비교](SEGMENTATION_COMPARISON.md)에 있다.

## 문제를 나누는 기준

사람 분할 모델은 어느 픽셀을 관측에서 제외할지 알려준다. 판서가 언제 완성됐는지, 사람이 가린 뒤에 실제로 무슨 글자가 있는지는 시간에 따른 판서 관측으로 판단해야 한다. 따라서 첫 실험에서는 OpenCV 휴리스틱이 담당하던 **교수자 가림 판정**을 모델로 교체한다. 필기 신호, 페이지 경계 규칙, 정렬과 원본 합성은 공통으로 두어 모델 마스크의 효과를 분리한다. 필기 분할 모델까지 쓰는 비교는 별도 실험이다.

A의 결과는 지우거나 고치기 전까지 누적된 판서 한 상태를 대표하는 원본 프레임이다. 한 강의에서 이 결과가 여러 장 나올 수 있다. B는 A의 가림을 실제 영상에서 관측한 픽셀로 메운다. 모든 시점에 가려진 영역은 미관측으로 남기고, 지운 글자나 다음 상태의 필기를 가져오지 않는다.

## 후보 비교

| 후보 | 이 프로젝트에서의 역할 | 비교할 점 |
| --- | --- | --- |
| **MediaPipe Multiclass Selfie Segmentation** | 첫 CPU 후보. 256×256 입력에서 배경, 머리카락, 피부, 옷, 기타 인물 부위를 분류하고 배경을 제외한 범주를 사람 마스크로 합친다. | 프롬프트 없이 실행 가능하다. 원거리 교수자, 손가락과 가는 팔, 보드 가장자리에서의 누락을 먼저 본다. Google 모델과 Intel OpenVINO 실행 예제가 있다. [모델 안내](https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter) · [OpenVINO 예제](https://docs.openvino.ai/2024/notebooks/tflite-selfie-segmentation-with-output.html) |
| **PP-HumanSegV2-Lite** | MediaPipe와 비교할 두 번째 경량 인물 분할 모델. | 공식 속도 수치는 모바일 PaddleLite 조건이다. 강의 영상의 원거리·측면 인물과 이 프로젝트의 CPU 시간은 별도로 측정한다. [공식 구현 및 체크포인트](https://github.com/PaddlePaddle/PaddleSeg/blob/release/2.10/contrib/PP-HumanSeg/README.md) · [논문](https://arxiv.org/abs/2112.07146) |
| **YOLO11n-seg** | 프레임마다 사람 인스턴스를 구하는 비교 후보. 인물이 여럿일 때 칠판 ROI와 겹치는 마스크를 합칠 수 있다. | 검출을 놓친 작은 인물은 마스크도 나오지 않는다. 공식 COCO 점수와 CPU ONNX 시간은 후보 선택 자료로만 사용한다. 공식 배포는 AGPL-3.0 또는 Enterprise 조건이다. [공식 모델 문서](https://docs.ultralytics.com/models/yolo11) |
| **SAM 2.1 Hiera Tiny / SAM 3** | 경량 모델이 손·팔을 계속 놓치거나 프레임 간 마스크가 흔들릴 때 비교한다. SAM 2는 첫 프레임의 박스·점 등을 영상에 전파하고, SAM 3는 텍스트 개념을 지정할 수 있다. | SAM 2의 수동 프롬프트 결과는 자동 실행과 분리한다. 자동 비교에서는 동일한 검출기로 프롬프트를 만들고 그 비용을 포함한다. 가림 뒤 재등장, 장면 전환, 장시간 영상 메모리를 확인한다. [SAM 2 논문](https://arxiv.org/abs/2408.00714) · [SAM 2 체크포인트](https://github.com/facebookresearch/sam2/blob/main/checkpoints/download_ckpts.sh) · [SAM 3 공식 저장소](https://github.com/facebookresearch/sam3) |
| **FCN-LectureNet** | 인물 대신 필기 픽셀을 분할하는 강의 특화 비교 후보. 이진 필기 관측을 시간으로 묶어 요약 키프레임을 만드는 공개 구현이 있다. | 우리 A의 RGB 원본 선택·B의 RGB 복원과 출력이 다르다. 후속 실험에서는 이진 마스크를 A의 필기 신호로만 주입하고, 학습 영상과 평가 영상 중복을 확인한다. 논문의 LectureMath 수치는 기존 AccessMath 스냅샷 수치와 직접 비교하지 않는다. [논문](https://researchconnect.buffalo.edu/en/publications/fcn-lecturenet-extractive-summarization-of-whiteboard-and-chalkbo/) · [공개 코드와 모델 안내](https://github.com/kdavila/lecturemath/blob/master/ACCESS2021_release/README.md) |

AccessMath의 선행 구현에도 시간 구간, 키프레임, 전경 마스크를 분리해 이진 판서 요약을 만드는 사례가 있다. 생성형 영상 인페인팅인 ProPainter는 가려진 부분을 시각적으로 채우는 후보지만 필기의 실제 관측 출처를 보장할 수 없으므로 근거를 남기는 B의 비교군에서 제외한다. [AccessMath Pose 공개 구현](https://github.com/adaniefei/AccessMath_Pose) · [ProPainter 공식 저장소](https://github.com/sczhou/ProPainter)

## LectureNet 외의 대안

- **교수자 가림**은 COCO 사전학습 `yolo26n-seg.pt`의 `person` 인스턴스 마스크로 구할 수 있다. 칠판과 겹치는 사람 마스크를 합쳐 기존 A/B에 전달한다. MediaPipe와 동일한 입력에서 손·팔 누락, 필기까지 가리는 과분할, CPU 시간과 최종 A/B F1을 비교한다. 공식 배포 조건은 AGPL-3.0 또는 Enterprise다. [YOLO 인스턴스 분할](https://docs.ultralytics.com/tasks/segment) · [YOLO26 공식 문서](https://docs.ultralytics.com/models/yolo26)
- **필기 분할**은 SegFormer-B0 또는 PP-LiteSeg를 칠판 영상에 맞춰 학습하는 방식이 LectureNet의 대안이다. 글자마다 객체를 정의할 필요 없이 획 픽셀을 찾는 문제로 두고, 작은 첨자나 희미한 선을 보존할 수 있는 입력 해상도와 CPU 비용을 비교한다. 기본 COCO YOLO-seg 가중치에는 판서 획 클래스가 없다. 학습용 라벨은 평가 강의와 분리한다. [SegFormer 문서](https://huggingface.co/docs/transformers/model_doc/segformer) · [PP-LiteSeg 공식 구현](https://github.com/PaddlePaddle/PaddleSeg/blob/release/2.10/configs/pp_liteseg/README.md)

먼저 필기 검출을 고정하고 기존 가림 마스크, MediaPipe, YOLO-seg 세 가지를 비교한다. 필기 자체의 검출 누락이 남으면 가장 나았던 사람 마스크를 고정해 기존 필기 검출과 학습한 필기 분할을 비교한다.

## 첫 구현 목표

**MediaPipe 사람 마스크를 선택 가능한 A/B 실험 경로로 추가하고 기존 경로와 비교한다.** 기본은 CPU다. 모델 파일은 로컬에 내려받고 실험 메타데이터에 모델 리비전·해시, 런타임, 입력 리사이즈와 마스크 설정을 기록한다.

- 전체 프레임에서 인물을 추론하고 마스크를 원본 좌표로 되돌린 뒤 칠판 ROI와 교차시킨다. 축소된 인물이나 손에서 확률이 낮아질 수 있으므로, 경계 여유와 임계값은 개발용 영상에서 고정한다. 가려진 영역을 빈 칠판이나 지움으로 해석하지 않도록 관측에서 제외한다.
- **A**는 말기에 관측된 필기 중 가려진 비율을 후보 점수에 반영한다. 칠판 바깥에 사람이 있어도 판서 노출도가 같으면 불필요하게 감점하지 않는다. 먼저 기존 페이지 구간을 고정해 순위만 비교한 뒤, 모델 마스크로 구간까지 다시 추정해 경계 효과를 분리한다.
- **B**는 기준 프레임에서 가려진 영역과 기증 프레임에서 실제 보이는 영역을 따로 구한다. 같은 판서 구간, 정렬, 필기 보존 검사를 통과한 관측만 복사한다. 수정 픽셀의 원본 프레임·영역을 기록하고, 근거가 부족하면 A를 유지한다.
- 비교군은 기존 A/B, 모델 A + 기존 B, 기존 A + 모델 B, 모델 A/B 네 가지다. 평가용 GT와 구간 밖 참고 원본은 추론·후보 선택·복원에 넘기지 않는다. 캐시는 마스크 공급원과 모델 설정을 키에 포함한다.

## 비교 기준과 채택 조건

| 항목 | 기준선 및 측정 방법 | 첫 목표 |
| --- | --- | --- |
| 일반 강의 | 공식 스냅샷 17개. Lecture 01 part 1(training) / Lecture 02(testing) / Lecture 06 part 1(training)의 기존 A/B F1은 각각 96.75 / 99.90 / 97.54%. 기존 이진화·허용 반경·스냅샷 매칭을 유지하고 강의별 Recall/Precision/F1을 보고한다. | 개발 후 설정을 고정한 Lecture 02에서 A/B 각각 F1 하락 0.5%p 이내. 작은 수정이나 지움 직전 판서 누락과 중복 페이지를 별도로 검토한다. |
| 실제 가림 | 고정 8구간의 구간 밖 참고 원본 기준 기존 구간 A F1 63.48%, 채택 B F1 83.23%. 기존 합성/부분 복원은 7건. | 모델 B 평균 F1 86.23% 이상(+3%p), 모델 A가 기존 A보다 평균 F1 하락 없이 가시 필기를 보존. A에 있던 글자 손실이나 타 상태 필기 유입 사례 0건. |
| 마스크 | 시간대가 겹치지 않도록 사전 선정한 최소 30프레임에 수동 인물 마스크를 만든다. 인물이 없는 장면, 팔만 겹친 장면, 정지 인물, 부분 가림을 포함한다. | 보드 안에서 사람 마스크 Precision/Recall/IoU와 가린 필기 위 인물 누락을 기존 휴리스틱보다 개선하는지 확인한다. 마스크 점수와 판서 점수는 별도로 보고한다. |
| 비용 | Core Ultra 7 268V CPU, 같은 0.5초 샘플과 스레드 수, 같은 입력에서 모델 로딩·마스크 추론·전체 A/B 시간과 최대 메모리를 기록한다. 콜드/캐시 재사용은 분리한다. | 모델 추론 추가 비용은 콜드 실행 프레임당 평균 100ms 이하를 1차 목표로 둔다. |

수치는 실험 전에 정한 프로젝트 목표다. 기존 수치는 [A/B 재평가 보고서](AB_REFINEMENT.md)에서 가져왔다. 가림 8구간은 이미 알려진 진단 세트이므로, 설정 확정 후 조정에 쓰지 않은 별도 영상이나 구간에서 재확인한다. 별도 평가 자료가 확보되지 않으면 결과 범위를 명시한다. 일반 평가와 가림 평가는 합산하지 않으며, 607초 사례는 개선 경로 설명에만 사용한다.

산출물은 모델 및 실행 설정, 구간별 점수 JSON, 원본·기존 A/B·모델 A/B·가림 마스크·GT 또는 참고 원본을 나란히 보여주는 HTML이다. 가장 좋아진 사례와 악화된 사례를 함께 싣고, 판서 개선 없이 인물 잔상만 줄어든 사례도 구분한다.
