# Stanford 삭제 오판 분리 실험

[이전 진단](BOARD_BOUNDARY_VALIDATION.md)에서 Stanford의 2411.51초 경계는 정렬 오차와 필기 검출 누락이 모두 후보였다. 이번에는 고정 프레임·마스크를 다시 사용해 페이지 단계만 재실행했다. 기준 조건은 저장된 페이지 경계와 대표 프레임을 모두 재현했다.

2414.01초 전역 삭제 확정 시점에, 움직이는 손이 닿지 않는 위쪽 도식의 위치를 2408.51초 원본과 비교했다. 기존 좌표 보정 후에도 가로 **−7px**, 세로 **−2px**가 남았다. 삭제 시작 추정 시점인 2411.51초에는 **−2px**, 2413.01초에는 **−6px**로 같은 방향의 오차가 커졌다. 2414.01초의 상관계수는 0.915였다. [위치 비교 이미지](../experiments/boundary-ablation/stanford-residual.jpg) · [프레임별 위치 JSON](../experiments/boundary-ablation/stanford-residual.json)

| 변경한 조건 | Stanford 결과 | 대조군 결과 |
| --- | --- | --- |
| 없음 | 3장, 2411.51초 거짓 경계. 확정 시 손실 1,032px, 기준 460px | AccessMath 작은 수정과 넓은 지움 둘 다 보존 |
| 삭제 확인용 주변 탐색을 1→2px 또는 3px | 둘 다 3장, 거짓 경계 유지 | 2px에서 AccessMath 빠른 모드의 491초대 실제 수정 경계를 놓침. 3px에서는 해당 경계 유지 |
| 원본 대비로 살아 있는 획을 손실에서 제외 | 3장 유지. 첫 손실 1,032px 중 정확한 좌표에서 1px, ±2px까지 허용해도 3px만 존속으로 인정 | AccessMath 넓은 지움과 작은 수정 유지 |
| Stanford 위쪽 도식에서 측정한 잔여 이동만 보정 | 3→2장. 2411.51초 거짓 경계와 전역 손실 승인 모두 사라짐 | 동일 지점을 수동 지정한 Stanford 전용 진단. 다른 영상에는 적용하지 않음 |

잔여 이동 실험은 기존에 검출한 이동과 카메라 경계를 그대로 두고, 정렬된 프레임의 동일 도식 영역에서 비교한 추가 평행 이동만 적용했다. 손실 기준이나 가림 마스크 검출기는 바꾸지 않았다. 이 조건만으로 거짓 경계가 사라져 **정렬 오차가 해당 경계를 만들기에 충분한 요인**이었다고 판단한다. 필기 검출이 모든 영역에서 정확했다는 뜻은 아니다.

처음 2404.50초 화면 이동 경계는 남았다. 같은 도식의 다른 부분이 화면에 새로 들어오는 문제는 잔여 이동을 줄여도 별개다. 정렬 후 선택된 2424.52초 원본에도 손이 남았다. 이 실험은 A의 경계만 재실행했으며, 새 선택을 입력으로 B를 재실행하거나 복원 향상을 주장하지 않는다. [대표 원본 비교](../experiments/boundary-ablation/stanford-selected.jpg) · [실제 넓은 지움 대조](../experiments/boundary-ablation/wide-erase.jpg)

다른 구간을 포함한 여섯 조건의 [결과 JSON](../experiments/boundary-ablation/replay.json)에는 분필 강의의 후속 구간, 붉은 포인터가 남은 Konvergenz, AccessMath Lecture 06도 포함한다. 허용 거리 확대는 일부 분필 과분할을 줄였지만 실제 작은 수정을 놓치는 부작용이 있어 기본값 변경 근거가 부족하다.

다음 후보는 앞 프레임과의 이동을 누적하는 것 외에, 현재 프레임을 여러 구간에서 공유하는 기준 프레임에 직접 맞추고 잔차가 클 때 삭제 확정을 보류하는 방식이다. 이번 사례에서는 VLM이나 수식 의미 해석 없이 설명할 수 있었다. 자동 정렬이 다른 영상에서도 안정적인지는 아직 검증하지 않았다.

재현은 저장된 기준 관측으로 실행한다. 넓은 지움 사본은 AccessMath Lecture 01 part 1의 635초부터 52초를 640×360으로 저장하고, 빠른 모드·화이트보드·전체 ROI·0.5초 샘플·OCR 끔으로 처리했다.

```bash
.venv/bin/python experiments/boundary-ablation/measure_stanford.py
PYTHONPATH=. .venv/bin/python experiments/boundary-ablation/replay.py \
  stanford erase-deep erase-fast wide-erase physics digital lecture06
```
