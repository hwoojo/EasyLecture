# AccessMath 외부 판서 영상 비교

2026-11-09. 빠른 모드 후보는 기존 OpenCV A/B, 심층 모드 후보는 공개 FCN-LectureNet V34로 필기 관측을 교체한 A/B다. 두 방식에 같은 프레임, ROI, 판서 상태 규칙, 원본 합성 및 보호 검사를 적용했다. 추가 학습 없이 CPU에서 실행했다.

V1.1 전체 처리 경로의 완성 판서 선택과 구간 경계는 [후속 비교](BOARD_BOUNDARY_AUDIT.md)에 정리했다.

## 공개 자료 조사

| 자료 | 제공하는 내용 | 사용 방법 |
| --- | --- | --- |
| [LectureVideoDB](https://cvit.iiit.ac.in/research/projects/cvit-projects/lecturevideodb) | 칠판, 화이트보드 등을 포함한 강의 프레임과 단어 위치·전사 라벨 | 필기 관측의 외부 검증 후보. 연속 가림 복원에는 원본 영상과 시간 정보가 필요하다. |
| [SSLectures](https://zenodo.org/records/10498680) | MIT OCW·AK Lectures 자료와 MIT 주제 구간 | 외부 영상 후보를 찾는 인덱스. 판서 상태·가림 정답은 별도로 만들어야 한다. |
| [LectureMath](https://github.com/kdavila/lecturemath/blob/master/ACCESS2021_release/README.md) | 이진 판서와 시간 구간 주석 | V34의 원 연구 자료이므로 독립 평가와 분리한다. |
| [MIT OCW 18.01 Lecture 1](https://www.ocw.mit.edu/courses/18-01-single-variable-calculus-fall-2006/resources/lecture-1-derivatives/) | 분필 칠판, 교수자 이동, 카메라 줌이 있는 공개 영상 | 기존 로컬 45초 사본에서 카메라 구도가 비교적 안정적인 두 구간을 먼저 비교했다. |

## MIT OCW 파일럿

원 강의의 180초부터 저장한 480×360 사본에서, 출력 확인 전에 2.5–8.5초와 24–34초를 고정했다. 첫 구간에는 교수자가 칠판 앞에 있고 두 번째에는 대부분의 판서가 보인다. 각 구간 밖의 같은 판서 참고 프레임을 평가에만 사용했다. 밝은 분필 획은 평가 영상만 반전한 뒤 기존 허용 거리와 픽셀 채점 방식을 적용했다. 참고 원본도 같은 이진화로 처리한 대리지표이며 공식 정답 점수와 합산하지 않는다. 공개 LectureMath 목록의 제목에서 이 강의를 찾지 못했으며, V34의 전체 학습 영상과 대조할 수 있는 명세는 확인하지 못했다.

| 방식 | A F1 (구간 1 / 2) | B F1 (구간 1 / 2) | 두 구간 A/B 경과 시간 |
| --- | ---: | ---: | ---: |
| OpenCV | 99.47 / 99.98% | 99.47 / 99.98% | 0.89초 |
| LectureNet V34 | 99.59 / 99.91% | 99.59 / 99.91% | 10.24초 |

Core Ultra 7 268V에서 디코드된 프레임을 입력으로 사용했다. 모델 초기 로딩은 경과 시간에서 제외했고, 마스크 추론은 포함했다. 양쪽 모두 두 구간에서 판서를 한 장씩 골랐고 B는 두 건 모두 원본을 유지했다. 첫 구간에서 대표 시점은 7.508초와 6.507초였으며, 점수 차이는 +0.12%p였다. 두 번째 구간에서는 −0.08%p였다. 이미 잘 보이는 분필 판서 구간의 교체 이득은 작았다. 줌을 가로지르는 판서 상태 분할과 필기 가림 복원은 이 파일럿으로 평가할 수 없다.

[구간별 A/B 비교](../experiments/external-boards/index.html) · [고정 구간과 평가 원본 목록](../experiments/external-boards/mit-frozen.json)

## Stanford 화이트보드

[TIB AV-Portal의 Stanford 강의](https://av.tib.eu/media/15011)에서 원 영상 180–186초, 640×360, 0.5초 간격을 확인했다. 교수자와 그림자, 보드 프레임이 보이지만 기록할 판서는 없는 구간이다. 기대 출력은 0장이므로 F1 대신 잘못 생성한 페이지 수를 셌다. OpenCV는 2장(0.52초), LectureNet은 1장(5.04초)을 생성했다. LectureNet이 오출력을 줄였지만 빈 칠판을 정상적으로 건너뛰는 문제는 두 방식에 남았다.

원 영상 2400초부터 28초를 확보한 뒤, 클립 안의 4–15초와 20–27.5초를 고정했다. 교수자가 옅은 녹색 도식을 가리키면서 손과 그림자가 칠판에 겹친다. 두 구간에 들어가지 않는 18초 무렵 프레임의 도식 영역을 공통 평가에 사용했다. 옅은 획과 그림자 경계가 모두 이진화 결과에 영향을 주므로 F1은 참고 원본과의 픽셀 일치 지표로 읽는다.

| 방식 | A F1 (구간 1 / 2) | B F1 (구간 1 / 2) | 두 구간 A/B 경과 시간 |
| --- | ---: | ---: | ---: |
| OpenCV | 71.32 / 30.76% | 71.32 / 30.76% | 3.02초 |
| LectureNet V34 | 77.97 / 20.06% | 77.97 / 20.06% | 17.21초 |

LectureNet은 첫 구간에서 +6.65%p, 두 번째에서는 −10.70%p였다. 두 번째 구간에서 LectureNet은 녹색 획을 감지했지만 손이 도식 왼쪽을 더 가리는 원본을 골랐다. OpenCV는 같은 구간에서 부분 합성을 했으나 평가 ROI의 F1은 그대로였다. 두 방식 모두 복원이 보이는 필기를 늘렸다는 근거를 이 두 구간에서 확보하지 못했다.

## 모드 판단 기준

기존 경로를 빠른 모드 후보로 두고, LectureNet은 비용을 감수할 만한 장면을 찾는 심층 모드 후보로 둔다. 심층 모드를 제공하려면 외부 강의에서 빠른 모드가 놓친 완성 판서나 가려진 글자를 실제로 더 보존하는 사례가 반복되어야 한다. 차이가 계속 작다면 별도 모드의 가치는 속도 차이만으로 판단하기 어렵다.

## 재현

```bash
python scripts/compare_segmentation.py --record experiments/real/record --frozen experiments/external-boards/mit-frozen.json --out /tmp/mit-opencv
python scripts/compare_segmentation.py --record experiments/real/record --frozen experiments/external-boards/mit-frozen.json --ink lecturenet --out /tmp/mit-lecturenet
```

입력 사본 준비는 [기존 MIT 재현 스크립트](../scripts/real_example.sh), 체크포인트 준비는 [세그멘테이션 비교](SEGMENTATION_COMPARISON.md)를 참고한다.

Stanford 소스는 TIB 미디어 15011의 공개 스트림에서 받았다. 빈 구간용 사본은 180초부터 35초, 판서용 사본은 2400초부터 28초를 640×360으로 저장했다. 판서용 사본의 SHA-256은 `fd8f21cb19447f6caf5d27422988a41b50097ab152d7a6e7d9d838bacd150e4d`이다. `easylecture.media.extract`로 각 사본을 0.5초 간격으로 디코드했다. 동일한 기록 폴더와 `stanford-empty-frozen.json` 또는 `stanford-writing-frozen.json`을 위 명령의 `--record`, `--frozen`으로 지정해 비교할 수 있다.
