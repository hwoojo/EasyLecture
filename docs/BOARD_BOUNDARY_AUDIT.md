# 완성 판서 선택과 구간 경계 비교

이 문서는 수정 전 기준선이다. [알고리즘 수정 후 비교](BOARD_BOUNDARY_REFINEMENT.md)를 함께 볼 수 있다.

새 외부 영상 두 구간과, 실제로 지우고 다시 쓰는 기존 AccessMath 구간을 V1.1 전체 경로(`eaf042c`)로 돌렸다. 빠른 모드는 OpenCV, 심층 모드는 FCN-LectureNet V34로 필기를 관측한다. 완성 판서 경계·대표 선택·B 복원 규칙은 공통이다. 비교 단위는 사용자가 보는 완성 판서이며 내부 관측 상태는 장수에 포함하지 않는다.

| 입력과 원본 확인 | 빠른 모드 | 심층 모드 |
| --- | --- | --- |
| [TIB 33832 분필 칠판](https://av.tib.eu/media/33832) 1200–1234초. 교수자가 가렸다 비켜나며, 두 검출 영역에서 실제 삭제는 보이지 않음 | **1장**, 대표 1219.76초. 24.1초 | **3장**, 대표 1208.32 / 1218.72 / 1220.28초. 151.6초 |
| [TIB 19652 전자칠판](https://av.tib.eu/media/19652) 1800–1833.96초. 필기 누적 뒤 같은 내용이 위로 스크롤됨 | **2장**, 대표 1826.52 / 1831.72초. 14.9초 | **2장**, 대표 동일. 133.4초 |
| AccessMath Lecture 02 474–512초. 식의 둘째 줄을 지운 뒤 다시 씀 | **2장**, 대표 488.51 / 511.54초. 38.7초 | **3장**, 대표 487.01 / 495.02 / 511.04초. 266.4초 |

위 시각은 원 강의 기준이다. 처리 시간은 Core Ultra 7 268V CPU에서 신규 출력 디렉터리로 디코드부터 복원까지 실행한 한 번의 측정이며, 일부 실행이 겹쳤다. 0.5초 샘플 간격, 같은 칠판 유형·ROI를 두 모드에 주고 OCR·전사는 사용하지 않았다. 이 표는 원본의 가림과 지움 여부를 직접 대조한 구간 평가다. 외부 영상에는 공식 필기 마스크가 없어 기존 AccessMath F1과 합산하지 않았다.

- **분필 칠판:** 심층 모드는 1210.92초와 1219.76초에 삭제 경계를 만들었다. 검출된 작은 영역의 원본을 확대하면 첫 영역의 필기 획과 둘째 영역의 등호가 전후에 남아 있다. 앞의 두 심층 대표에서는 교수자가 글을 가리며, 세 번째 대표에서는 대부분의 글이 보인다. 빠른 모드의 한 장에서도 대부분의 글이 보인다. 두 모드가 한 번씩 부분 합성했으나, 이미지에서 추가로 읽을 수 있게 된 글자는 확인하지 못했다. [원본·A·B](../experiments/darmstadt-audit/physics.jpg) · [삭제 검출 위치 확대](../experiments/darmstadt-audit/physics-loss-crops.jpg)
- **전자칠판:** 1827.04초에 필기 전체가 약 33px 위로 이동한다. 이 이동은 현재 좌표 보정 범위(ROI 높이의 5% 미만, 이 입력에서 약 16px)를 벗어난다. 두 모드가 똑같이 장면 경계를 만들어 스크롤 전후 같은 수식을 두 장 남겼다. B는 모두 원본을 유지했다. [원본·A·B](../experiments/darmstadt-audit/digital.jpg)
- **AccessMath:** 빠른 모드는 491.52초에 경계를 잡아 지우기 전과 다시 쓴 후의 원본을 남겼다. 심층 모드는 493.02초와 497.52초에 경계를 잡아 지우는 중인 495.02초도 별도 판서로 남겼다. 두 모드 모두 지우기 전 식을 보존했으며 B는 모든 페이지에서 원본을 유지했다. 이 사례는 기존 개발에 사용한 구간이다. [원본·A·B](../experiments/darmstadt-audit/erase.jpg) · [지우고 다시 쓰는 과정 확대](../experiments/darmstadt-audit/erase-crops.jpg)

분필 칠판에서 부분 합성으로 달라진 곳은 원본 640×360 기준 빠른 모드 244픽셀, 심층 모드 546픽셀이다. 이는 색이 바뀐 픽셀 수다. [합성 위치를 확대한 이미지](../experiments/darmstadt-audit/physics-b-detail.jpg)에서 빠른 모드는 주로 가로 경계, 심층 모드는 이미 보이는 글자 주변이 바뀐 것을 확인할 수 있다.

빠른 모드를 기본으로 유지할 근거가 있다. 이번 세 구간에서 심층 모드는 약 6–9배 오래 걸렸고, 빠른 모드가 놓친 완성 판서를 추가로 보존한 사례는 없었다. 다음 개선은 공통 페이지 규칙에 있다. 작은 획의 경우 모델 마스크에서 반복해서 빠지더라도 원본의 획이 실제로 사라졌는지 대조하고, 지우는 중간 상태를 같은 삭제 과정으로 묶는다. 화면이 이동하면 겹치는 영역에서 필기 위치를 맞춰 판서가 이어지는지 판단한다.

## 재현

TIB 원본 영상에서 시작점 1200초 / 1800초부터 약 34초를 잘라 각각 `33832-1200.mp4` / `19652-1800.mp4`로 둔다. 이번 사본의 크기는 각각 640×360 / 640×362다. 정확한 입력 SHA-256, 모드, 경계·대표 시각, B의 원본 목록과 단계별 시간은 [summary.json](../experiments/darmstadt-audit/summary.json)에 있다.

```bash
for mode in fast deep; do
  easylecture process datasets/darmstadt/33832-1200.mp4 \
    --out "experiments/darmstadt-audit/physics-$mode" --analysis-mode "$mode" \
    --board blackboard --roi 0.02,0.01,0.96,0.89 --ocr off
  easylecture process datasets/darmstadt/19652-1800.mp4 \
    --out "experiments/darmstadt-audit/digital-$mode" --analysis-mode "$mode" \
    --board whiteboard --roi 0.02,0.08,0.92,0.9 --ocr off
done
```

AccessMath 수정 구간 사본과 비교 명령:

```bash
ffmpeg -ss 474 -i datasets/accessmath/AccessMath_Lecture_02.mp4 -t 38 -an \
  -vf scale=960:-2 -c:v libx264 -preset ultrafast datasets/darmstadt/accessmath02-474.mp4
for mode in fast deep; do
  easylecture process datasets/darmstadt/accessmath02-474.mp4 \
    --out "experiments/darmstadt-audit/erase-$mode" --analysis-mode "$mode" \
    --board whiteboard --ocr off
done
```
