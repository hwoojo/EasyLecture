# 완성 판서 경계 개선

[Stanford 잔여 사례·별도 구간·실제 가림 B 검증](BOARD_BOUNDARY_VALIDATION.md)

페이지 경계에서만 세 가지 판단을 수정했다. 빠른 모드와 심층 모드의 필기 검출기, A의 대표 점수, B의 복원 정책은 그대로다.

- 작은 획이 검출 마스크에서 사라졌다면 그 좌표의 원본 대비를 삭제 전과 이후 두 시점에서 대조한다. 해당 획이 원본에서 유지되면 삭제 경계를 만들지 않는다.
- 지움의 확인 시각과 시작 추정 시각을 구분한다. 뒤늦게 확인된 손실도 앞선 지움의 정리 구간에서 시작했다면 같은 지움으로 묶는다.
- 기존 보정 범위를 넘는 평행 이동도, 양쪽에서 보이는 필기가 정렬 후 서로 85% 이상 일치하고 프레임 밖으로 나간 필기가 적으면 같은 판서를 유지한다. 원본 이미지를 변형하지 않는다.

| 영상·모드 | 수정 전 → 후 | 영상에서 확인한 차이 |
| --- | ---: | --- |
| [분필 칠판](https://av.tib.eu/media/33832) · 빠른 | 1 → 1 | 1219.76초 원본 유지. B 부분 합성도 유지 |
| 분필 칠판 · 심층 | 3 → 1 | 가짜 삭제 경계 2개 제거. 가림이 적은 1220.28초 원본 유지. B는 숨은 필기를 보존하지 못한 합성 대신 원본 사용 |
| [전자칠판](https://av.tib.eu/media/19652) · 둘 다 | 2 → 1 | 약 33px 스크롤 전후 중복 제거. 둘 다 1831.72초 원본 |
| AccessMath 491초대 실제 지움 · 빠른 | 2 → 2 | 지우기 전 488.51초와 다시 쓴 후 511.54초 보존 |
| AccessMath 491초대 실제 지움 · 심층 | 3 → 2 | 지우는 중인 495.02초 제거. 지우기 전 487.01초와 다시 쓴 후 511.04초 보존 |
| [Stanford 2400–2428초](https://av.tib.eu/media/15011) · 빠른 | 5 → 3 | 화면 이동에서 생긴 경계를 줄였다. 화면 밖으로 나간 필기를 보존하기 위한 조건을 적용하자 유사한 판서 일부와 교수자 가림은 남았다 |

비교 이미지는 [분필](../experiments/darmstadt-boundary-v2/physics.jpg), [전자칠판](../experiments/darmstadt-boundary-v2/digital.jpg), [실제 지움](../experiments/darmstadt-boundary-v2/erase.jpg), [Stanford](../experiments/darmstadt-boundary-v2/stanford.jpg)에 있다. [경계·대표·B 기록 JSON](../experiments/darmstadt-boundary-v2/comparison.json)에서 전후를 확인할 수 있다. [기준선 보고서](BOARD_BOUNDARY_AUDIT.md)의 같은 입력·ROI·0.5초 샘플을 사용했다. 외부 영상의 페이지는 원본으로 확인했고, 기존 검출 캐시는 재사용했으므로 이번 결과를 전체 처리 시간 비교에 쓰지 않았다.

AccessMath Lecture 01의 별도 595–640초 클립에서는 빠른 모드가 수정 전후 모두 613.018초를 선택했다. 607.674초 공식 GT 한 장을 기존 3px 허용 거리와 threshold 10으로 채점한 결과, 전후 A/B 모두 Recall **99.41%**, Precision **93.55%**, F1 **96.39%**였다. 가장 가까운 샘플 F1은 **96.48%**였다. GT는 실행 후 채점에만 사용했다. [GT·A·B·최근접 원본](../experiments/darmstadt-boundary-v2/accessmath-gt-18212.jpg) · [점수 JSON](../experiments/darmstadt-boundary-v2/accessmath-gt.json)

남은 문제는 이동 후 겹치는 관측이 적거나 교수자가 오래 가리는 경우다. 짧은 간격의 서로 다른 실제 수정도 하나로 묶일 수 있다. 여기서 시간 판단 오류가 반복되면 지움·작성·가림의 시계열을 구분하는 모델을, 위치를 맞추기 어려운 동일 판서가 반복되면 사전학습 비전 인코더를 별도로 비교할 가치가 있다. 수식의 의미를 알아야 하는 사례는 이번 실험에서 다루지 않았다.

판서 구간·영상 분석·복원·채점 관련 자동 테스트 35개가 통과했다.

재실행은 [기준선 명령](BOARD_BOUNDARY_AUDIT.md#재현)의 출력 경로를 `experiments/darmstadt-boundary-v2/`로 바꿔 실행한다. Stanford 사본은 `datasets/external-boards/stanford-2400.mp4`, Lecture 01은 원본의 595초부터 45초를 자른 사본으로 둘 다 `--board whiteboard --analysis-mode fast --ocr off`를 사용했다.
