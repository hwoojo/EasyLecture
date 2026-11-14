# Stanford 경계 진단과 별도 영상 검증

[후속 정렬·필기 관측 분리 실험](BOARD_BOUNDARY_ABLATION.md)

## 1. Stanford의 세 장

[TIB Stanford 원본](https://av.tib.eu/media/15011) 2400–2428초, 빠른 모드. [원본 흐름](../experiments/boundary-validation/stanford-source.jpg)과 [후보·A/B·필기 및 가림 마스크](../experiments/boundary-validation/stanford-a-b.jpg)를 비교했다.

| 페이지 | 대표 | 판정 |
| --- | ---: | --- |
| 1 | 2403.50초 | 카메라가 같은 녹색 도식을 드러내는 중의 부분 관측. 뒤 페이지와 겹치며 독립적인 완성 판서로 보기 어렵다. |
| 2 | 2408.51초 | 교수자의 손이 아래쪽 도식을 가린다. 3번과 같은 중심 도식이며 삭제나 새 주제로 넘어간 증거가 없다. |
| 3 | 2426.03초 | 같은 도식의 더 늦은 관측. 손과 그림자가 왼쪽/아래 일부에 남는다. 2419–2421초에는 아래쪽 도식이 더 잘 보이지만 다른 일부는 여전히 가려진다. 클립에서 판서 전체가 가림 없이 보이는 원본은 확인하지 못했다. |

2419–2421초 원본이 더 잘 보여도 일부 영역의 이야기다. A가 선택한 2426.03초의 전체 점수는 0.876(말기 목표 획 일치 89.9%, 가림 7.4%, 목표 외 검출 2.0%)이다. 2420.02초는 15위, 0.287(각각 43.3%, 24.8%, 18.0%)이었다. 같은 실제 도식이 보이는 구간인데도 말기 마스크와 좌표를 기준으로 한 점수는 크게 달랐다. 2번의 후보 풀은 2411.51초 전에 닫혀 2419–2421초를 비교할 수 없었다. 이 점수는 원본의 읽기 정확도가 아니라 내부 마스크 지표다.

## 2. 실패 원인 분리

| 단계 | 관측과 판정 |
| --- | --- |
| 카메라 이동 | 2404.50초에 배경이 약 +35px 이동했다. 변환 자체는 검출됐고 겹치는 필기의 양방향 일치는 87.3% / 94.9%였다. 다만 새 프레임의 필기 중 기존 화면 안에 있던 비율이 82.9%로 85% 기준에 못 미쳤다. 첫 경계는 이동 미검출이 아니라 새로 드러난 내용을 잃지 않으려는 병합 거부다. |
| 필기 관측·정렬 | 2414.01초에 손실로 센 픽셀을 원본에 겹치면, 일부는 남아 있는 옅은 녹색 선 옆에 빗나가 있고 일부는 손·그림자 주변에 있다. 정렬 오차와 필기/가림 마스크 불일치가 함께 보인다. 각각의 단독 기여는 이 자료로 분리하지 못했다. |
| 상태 판단 | 2411.51초부터 1,032픽셀이 사라졌다고 집계해 2414.01초에 전역 삭제를 확정했다. 원본에는 같은 도식이 남아 있다. 작은 국소 손실에 적용되는 원본 대비 확인을 전역 손실 경로는 거치지 않는다. 이 판정이 2번과 3번을 갈랐다. |

[이동·후보 점수 JSON](../experiments/boundary-validation/stanford-diagnostics.json) · [전역 손실 투표 위치 확대](../experiments/boundary-validation/stanford-global-loss.jpg)

## 3. 규칙 수정에 사용하지 않은 구간

기준선 `eaf042c`와 수정본을 같은 입력 SHA-256, ROI, 0.5초 샘플, 빠른 모드로 실행했다. 아래 세 클립의 결과로 규칙을 다시 조정하지 않았다.

| 입력 | 전 → 후 | 원본에서 확인한 것 |
| --- | ---: | --- |
| [TIB 분필 강의](https://av.tib.eu/media/33832)의 후속 1234–1344초 | 5 → 3 | 칠판 위쪽 경계에서 생긴 두 잘못된 분할이 사라졌다. 1284.44초의 작은 거짓 손실은 남았고, 마지막에 실제 판이 움직였다. 앞선 실험과 같은 강의의 다른 구간이다. [원본](../experiments/boundary-validation/physics-cont-source.jpg) · [국소 위치](../experiments/boundary-validation/physics-cont-loss-crops.jpg) |
| [TIB Konvergenz](https://av.tib.eu/media/33618) 900–934초 | 2 → 2 | 필기가 이어진다. 작은 붉은 포인터처럼 보이는 점이 사라진 것을 삭제로 세어 중복이 남았다. [국소 위치](../experiments/boundary-validation/digital-control-loss-crops.jpg) |
| AccessMath Lecture 06, 775–830초 | 1 → 1 | 같은 대표 828.05초를 선택했다. 이 구간은 이번 경계 수정에 쓰지 않았지만 강의 자체는 예전 모델 비교에 사용했다. [원본](../experiments/boundary-validation/lecture06-source.jpg) |

[전후 시각 JSON](../experiments/boundary-validation/generalization.json). 과분할 감소는 같은 강의의 후속 구간에서 재현됐다. 다른 두 영상에서는 장수가 같아 출처가 다른 영상에서도 개선된다고 결론내릴 근거는 아직 없다.

## 4. 실제 가림에서 B가 읽을 수 있는 내용을 늘렸는가

Stanford는 세 장 모두 B와 A가 픽셀 단위로 같다. 각각 `hidden_writing_not_preserved`, `unsafe_terminal_state`, `no_safe_hidden_writing_gain`으로 원본을 유지했다.

AccessMath Lecture 06의 기존 고정 실제 가림 구간 두 곳을 다시 실행했다. 깨끗한 외부 참고 프레임은 채점에만 사용했고, 구간 내 원본만 A·B에 제공했다.

| 구간 | Recall A → B | Precision A → B | F1 A → B | 시각 판정 |
| --- | ---: | ---: | ---: | --- |
| 422.42–427.43초 | 98.34 → 98.34% | 97.08 → 97.08% | 97.71 → 97.71% | 숨은 글씨를 보존하지 못해 원본 유지 |
| 619.12–627.63초 | 99.04 → 99.41% | 89.58 → 98.06% | 94.07 → 98.73% | 오른쪽에서 가렸던 식의 마지막 항과 `=0`이 읽힌다. 오른쪽에 인물 일부와 패치 경계가 남는다. |

두 번째 가림 주변만 보면, 원본 크기 1440×1080의 [1140, 365, 1400, 850] 확대 영역에서 Recall 93.94→99.10%, F1 76.45→82.47%였다. 이 영역은 시각 설명용으로 결과를 보고 선택했다. 점수는 기존 3px 허용 거리 및 threshold 10, 공식 GT 대신 보류 원본 기준이다. [회복된 식 확대](../experiments/boundary-validation/b-recovered-detail.jpg) · [전체 구간 점수](../experiments/boundary-validation/b-natural/results.json)

다음은 전역 손실을 승인하기 전에 정렬 신뢰도와 원본 획 존속을 함께 확인하고, 점/포인터가 사라져도 새 페이지가 생기지 않게 하는 것이다. Stanford에서 아직 남은 문제는 의미 해석보다 관측과 시간 판단으로 설명된다.

재현: [기존 기준선 명령](BOARD_BOUNDARY_AUDIT.md#재현)의 전후 코드에서 빠른 모드와 OCR 끔을 동일하게 사용한다. 분필 후속 구간은 분필 ROI 그대로, Konvergenz는 전자칠판 ROI 그대로, Lecture 06은 전체 ROI 화이트보드로 실행했다. B는 다음 명령으로 재실행했다.

```bash
.venv/bin/python scripts/compare_segmentation.py \
  --record experiments/ab-refinement/unseen-lecture06 \
  --frozen experiments/segmentation-holdout/frozen/frozen-inputs.json \
  --out experiments/boundary-validation/b-natural
```
