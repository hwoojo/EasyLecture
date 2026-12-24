# 공개 세그멘테이션 체크포인트 비교

2026-11-09. 공개 사전학습 가중치로 AccessMath 실제 가림 구간에서 판서 선택과 복원을 비교했다. 추가 학습과 파인튜닝은 없었다. 후보 조사와 첫 목표는 [서베이](SEGMENTATION_SURVEY.md)에 정리했다.

## 비교 조건

- AccessMath Lecture 01 part 1과 Lecture 02에서 이전에 고정한 연속 가림 4구간씩을 사용했다. 0.5초 간격으로 추출한 총 100프레임이다. 구간 선택 자체는 기존 휴리스틱에 기반하므로, 그 방식에 유리한 표본일 수 있다.
- 각 방식으로 구간 내 판서를 처음부터 다시 묶었다. 여러 페이지가 생기면 마지막 페이지를 채점하고 페이지 수를 JSON에 남겼다. 구간 밖의 덜 가린 원본과 평가 ROI는 A/B 생성이 끝난 뒤에만 읽었다. 학습 분할 전체나 공식 테스트 스냅샷의 평가는 이 실험에 포함되지 않는다.
- 동일한 기존 픽셀 채점(이진화 threshold 10, 3픽셀 허용 거리)을 참고 원본에 적용했다. 평균은 8구간의 매크로 평균이다. 기존 보고서의 B F1 83.23%는 당시의 A 근거를 고정한 재평가 수치다. 여기서는 기존 방식도 A부터 재실행해 같은 조건의 기준선을 만들었다.
- 인물 모델 실험에서는 A의 가림 마스크와 B의 기준·기증 프레임 가림 판정을 교체했다. 기존 필기 검출, 가림 마스크 여유, 경계 규칙, 정렬, 원본 픽셀 합성, 합성 후 검사는 공통이다. 기존 필기 검출 내부에서는 휴리스틱 전경을 한 차례 제외하므로, 그 전경이 필기 신호에 미치는 영향은 남아 있다. 잔상과 필기 손실을 직접 볼 수 있게 원본과 결과를 함께 남겼다.
- FCN-LectureNet V34는 기존 인물 마스크를 두고 A와 B의 입력 필기 관측을 교체했다. 합성 후 검사는 다른 실험과 같이 기존 방식으로 했다. 이 체크포인트의 연구 데이터인 LectureMath는 AccessMath의 영상들을 포함하므로 이 비교를 학습 데이터와 독립적인 평가로 해석하지 않는다. [논문과 공개 구현](https://github.com/kdavila/lecturemath/blob/245d58a20393166addacb9ece75326ef3455b16f/ACCESS2021_release/README.md)
- 실행은 Core Ultra 7 268V CPU에서 했다. 모델 시간은 첫 추론을 포함해 프레임별 마스크 호출을 잰 값이다. 같은 프레임 마스크를 B에서 재사용했다. 설치 및 가중치 로딩은 모델 시간에서 제외했다. 동시 실행 중 측정한 값이므로 단독 실행 성능의 비교에는 한계가 있다.

## 결과

| 방법 | A Recall / Precision / F1 | B Recall / Precision / F1 | 복원 채택 | 평균 모델 ms/프레임 |
| --- | ---: | ---: | ---: | ---: |
| 기존 휴리스틱 | 96.89 / 54.35 / 69.02% | 99.39 / 85.14 / 90.98% | 8/8 | — |
| MediaPipe Multiclass | 96.06 / 48.78 / 64.31% | 96.88 / 53.25 / 67.47% | 1/8 | 88.52 |
| PP-HumanSeg ONNX | 96.10 / 48.86 / 64.41% | 97.54 / 57.17 / 70.34% | 2/8 | 9.84 |
| YOLO26n-seg | 96.10 / 48.86 / 64.41% | 97.54 / 56.88 / 70.18% | 2/8 | 39.89 |
| FCN-LectureNet V34 (필기 관측) | 96.88 / 59.76 / 72.79% | 99.43 / 89.49 / 93.33% | 8/8 | 5,331.00 |

MediaPipe는 6건, PP-HumanSeg와 YOLO는 각각 5건에서 `hidden_writing_not_preserved`로 원본을 유지했다. 이 검사는 기존 필기 추출기로 합성 결과를 다시 읽어, 복구했다고 계산한 필기의 95%를 확인하는 규칙이다. 따라서 이 결과는 **모델 마스크를 기존 보호 규칙에 연결했을 때**의 결과이며, 인물 마스크 정확도 자체를 순위 매긴 값은 아니다.

Lecture 01의 330.831초 구간에서는 MediaPipe와 PP-HumanSeg 모두 같은 방식의 A에서 B로 개선했다. MediaPipe는 71.15→96.45%, PP-HumanSeg는 71.15→97.40%다. 같은 구간에서 기존 B는 99.97%였다. Lecture 01의 725.225초 구간에서는 두 모델 모두 B가 원본을 유지해 61.21%였고, 기존 방식은 99.52%였다. 구간별 이미지는 비교 HTML에 있다.

[동일 프레임 마스크 4장](../experiments/segmentation-comparison/same-frame-masks.jpg)에서 기존 전경은 교수자 외에 칠판 레일과 화면 가장자리도 포함한다. 세 모델은 교수자 윤곽에 더 가깝다. 기존 A는 전경의 시간 빈도를 가장자리 구조 제외에도 쓰므로, 사람 마스크로 교체하면 이 제외 영역도 달라질 수 있다. 인물 분할의 품질을 A/B 점수만으로 판단하기 어려운 이유다. YOLO의 Lecture 01 330.831초 구간 B는 96.40%까지 올랐지만, 이미지 하단에는 옷 일부가 남았다.

LectureNet은 필기 관측을 교체한 결과 A +3.76%p, B +2.35%p였다. Lecture 02 1880.879초에서는 A 71.06→90.94%, B 93.04→98.73%로 좋아졌다. Lecture 01 330.831초에서는 B가 99.97→99.13%로 낮아졌다. CPU에서 1080p 100프레임을 실행하는 데 555.6초가 걸렸고, 마스크 호출만 평균 5.33초였다. 영상 중복 가능성과 처리 시간을 고려해 이번 결과는 필기 모델을 별도로 시험할 근거로 남긴다.

### 기존 A를 유지하고 B에만 인물 마스크 적용

세 모델 모두 기존 A와 같은 프레임을 선택했다. A F1은 69.02%로 고정됐다.

| B 가림 마스크 | B Recall / Precision / F1 | 기존 B 대비 F1 | 복원 채택 |
| --- | ---: | ---: | ---: |
| 기존 휴리스틱 | 99.39 / 85.14 / 90.98% | 기준 | 8/8 |
| MediaPipe Multiclass | 99.39 / 84.70 / 90.69% | −0.29%p | 7/8 |
| PP-HumanSeg ONNX | 99.39 / 86.25 / 91.67% | +0.69%p | 7/8 |
| YOLO26n-seg | 99.39 / 85.00 / 90.85% | −0.13%p | 7/8 |

PP-HumanSeg가 소폭 앞섰다. Lecture 01 1035.034초에서는 84.12→87.77%, 330.831초에서는 99.97→99.05%였다. 이 8구간에서는 A에 모델을 적용할 근거가 없었다. B의 PP-HumanSeg는 추가 학습 없이 후속 검증할 후보지만, +3%p 목표에는 미치지 못했다. 차이가 작고 표본도 작으므로 새 구간에서 재현되는지 확인한 뒤 기본값 변경을 판단한다.

### Lecture 06에서 재확인

앞선 모델 비교에 쓰지 않은 Lecture 06 part 1에서 기존 구간 선정 규칙으로 가림 구간 2개를 확정했다. A F1은 두 방식 모두 95.89%였다. 기존 B는 98.22%, PP-HumanSeg B는 98.04%였다. 422.422초 구간에서는 두 방식 모두 원본을 유지했고, 619.119초 구간에서는 기존 B 98.73%, PP-HumanSeg B 98.37%였다. 앞선 8구간의 소폭 상승은 이 두 구간에서 재현되지 않았다. [추가 강의 비교 HTML](../experiments/segmentation-holdout/index.html)

## 다음 평가 범위

외부 영상의 첫 실행 결과는 [AccessMath 외부 판서 영상 비교](EXTERNAL_BOARD_COMPARISON.md)에 정리했다.

현재 구간은 모두 AccessMath에서 왔다. 다음 비교는 다른 출처의 강의를 추가하고, 같은 강의의 여러 구간을 독립 영상으로 세지 않는다. 첫 목표는 출처 3곳 이상, 강의 12편이다. 아래 조건을 영상별로 기록하고, 각 조건에 복수의 강의가 들어가도록 고른다.

| 조건 | 볼 사례 |
| --- | --- |
| 칠판과 필기 | 화이트보드, 분필 칠판, 옅은 필기, 색 마커 |
| 촬영 | 고정 카메라, 이동·줌, 원거리, 역광 또는 반사 |
| 교수자 | 정지한 사람, 손·팔만 가리는 경우, 여러 사람, 칠판과 비슷한 옷 |
| 판서 변화 | 깨끗한 원본이 잠깐 나오는 구간, 부분 지움과 재작성, 끝까지 가려진 영역 |

소수의 개발용 강의에서 설정을 정하고, 다른 출처의 평가 강의에는 같은 설정을 적용한다. 모델 가중치는 공개 체크포인트를 그대로 쓴다. 가림 구간을 고를 때 기존 휴리스틱과 모델의 점수는 보지 않고 영상에서 직접 확인한다. 가림이 없는 구간도 넣어 불필요한 복원과 페이지 누락을 확인한다.

기존 A/B, 사람 마스크를 A/B에 적용한 방식, B에만 적용한 방식을 비교한다. A는 지움 직전 판서 누락·중복과 깨끗한 원본 선택 여부를, B는 실제로 되살린 필기와 기존 필기 손실을 각각 기록한다. 참고 원본을 확보한 구간에서는 기존 픽셀 F1도 계산한다. 강의별 평균, 촬영 조건별 차이, 최악 사례, CPU 시간을 함께 보고한다. 모델의 장점은 조건이 바뀌어도 같은 설정에서 성능 저하와 실패가 줄어드는지로 판단한다.

## 재현

저장소 루트에서 실행한다. 기존 AccessMath 디코드 캐시와 고정 구간 목록이 필요하다. 각 명령의 출력 폴더는 새 경로로 지정한다. 모델 파일은 Git에서 제외되는 `models/segmentation/`에 둔다.

모델별 다운로드 URL, 파일명, SHA-256은 [체크포인트 목록](../models/segmentation/index.json)에 있다. 해당 URL에서 파일을 받아 지정된 이름으로 저장한다. 이번 실행 환경은 MediaPipe 1.2.2, ONNX Runtime 1.31.1, Ultralytics 8.4.197, CPU PyTorch 2.15.0이었다.

예를 들어 YOLO 가중치는 다음과 같이 준비한다.

```bash
mkdir -p models/segmentation
curl -fL https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt \
  -o models/segmentation/yolo26n-seg.pt
sha256sum models/segmentation/yolo26n-seg.pt
```

```bash
python -m pip install -e .
python -m pip install mediapipe==1.2.2 onnxruntime==1.31.1
python -m pip install 'ultralytics==8.4.197' 'torch==2.15.0+cpu' 'torchvision==0.29.2+cpu' --extra-index-url https://download.pytorch.org/whl/cpu
```

```bash
python scripts/compare_segmentation.py --out experiments/segmentation-comparison/baseline
python scripts/compare_segmentation.py --person mediapipe --out experiments/segmentation-comparison/mediapipe
python scripts/compare_segmentation.py --person pphumanseg --out experiments/segmentation-comparison/pphumanseg
python scripts/compare_segmentation.py --person yolo --out experiments/segmentation-comparison/yolo
python scripts/compare_segmentation.py --ink lecturenet --out experiments/segmentation-comparison/lecturenet
for model in mediapipe pphumanseg yolo; do
  python scripts/compare_segmentation.py --person "$model" --person-stage b --out "experiments/segmentation-comparison/${model}-b"
done
python scripts/segmentation_report.py experiments/segmentation-comparison
```

PP-HumanSeg는 ONNX Runtime CPU 4스레드, 192×192 입력을 사용했다. 가중치 파일명은 `human_segmentation_pphumanseg_2023mar.onnx`다. [OpenCV Zoo의 공개 체크포인트](https://github.com/opencv/opencv_zoo/tree/main/models/human_segmentation_pphumanseg).

Lecture 06은 `scripts/real_occlusion_intervals.py --record experiments/ab-refinement/unseen-lecture06 --out experiments/segmentation-holdout/frozen --max-cases 4`로 구간을 확정했다. `compare_segmentation.py`에서 같은 `--record`와 `--frozen experiments/segmentation-holdout/frozen/frozen-inputs.json`을 지정해 기본 설정과 `--person pphumanseg --person-stage b`를 각각 실행했다.

[구간별 비교 HTML](../experiments/segmentation-comparison/index.html)에서 A 원본, 마스크, B 결과, 참고 원본을 차례로 볼 수 있다. 빨간색은 사람/전경, 녹색은 학습된 필기 마스크다.
