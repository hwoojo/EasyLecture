# 최종 판서 장면 검증

[현재 코드로 수행한 OpenCV·YOLO 5개 영상 비교](SCENE_UTILITY.md)에서 장면별 효용과 악화 사례를 확인할 수 있습니다.

## 평가 단위

최종 선택 장면 한 개를 한 사례로 봅니다. 교수가 판서를 가리는 장면, 누락된 판서, 불필요한 중복 장면을 별도로 기록합니다. 앞선 `MODEL_VALIDATION.md`의 필기 픽셀 수로 이 문제의 개선 여부를 판단하지 않습니다.

## 실제 장면 확인

검토 입력은 저장된 OpenCV 선택 결과입니다. Darmstadt의 physics·erase·digital 짧은 클립에서 선택 장면 5개, Stanford writing의 고정 구간 2개를 확인했습니다. 장면 이미지는 이번 작업에서 직접 시각 검토했습니다. 독립 평가자가 만든 정답은 아닙니다.

| 표본 | 선택 장면 수 | 사람이 필기를 가리는 것으로 확인한 장면 |
|---|---:|---:|
| Darmstadt 3개 클립 | 5 | 0 |
| Stanford writing 2개 구간 | 2 | 2 |

Darmstadt physics와 erase 일부 장면에는 화면 가장자리의 손이 있지만 이를 필기 가림으로 세지 않았습니다. erase 마지막 장면의 지워진 필기·내용 완전성은 별도 검토 대상입니다. 디지털 판서 2개가 유사해 보이지만, 이 검토에서는 중복 정답을 확정하지 않았습니다.

Stanford의 선택 시점 13.5135초·25.5255초에는 교수의 몸·팔이 판서 일부를 가립니다. YOLO26n-seg가 감지한 사람 영역은 설정된 판서 ROI의 약 20.7%·18.7%였습니다. 이 비율은 모델의 보조 관측값이며 장면 오류율의 정의가 아닙니다. Stanford ROI는 화면 전체이므로 실제 칠판 경계를 주석으로 더 좁힐 필요도 있습니다.

## Segmentation 적용 비교

동일 Stanford 고정 구간을 `compare_segmentation.py --person yolo --person-stage a`로 재실행했습니다. OpenCV 필기 관측은 유지하고 사람 가림 관측을 Segmentation으로 바꿨습니다. 시각 검토상 두 출력 모두 판서를 가리는 사람이 남았습니다. 이 2개 구간에서는 잘못 선택한 가림 장면이 2개 → 2개로, 해결되지 않았습니다. Segmentation이 사람을 찾는 것과 적절한 장면을 선택하는 것은 별개였습니다.

기존 OpenCV가 내용 동등하다고 판단한 후보만 재검증하면 Stanford 두 구간 모두 후보가 한 개뿐입니다. 따라서 단순 순위 변경으로는 대체할 수 없습니다. 0~약 28초의 2초 간격 타임라인 검토에서도 사람이 계속 등장합니다. 사람 없는 동일 내용 프레임이 반드시 존재한다고 가정할 수 없습니다. 정확한 미검출·중복률에는 전체 구간의 판서 상태 정답과 후보별 가림 주석이 필요하며 아직 산출하지 않았습니다.

## 추가한 검증 로직

`easylecture/scene_validation.py`는 후보별 사람 마스크를 받아 선택 후 검증합니다.

- 기존 선택 장면의 사람 비율이 낮으면 유지합니다.
- 가림 후보를 바꿀 때는 별도로 내용 동등성이 확인된 후보만 허용합니다.
- 대체 후보가 모두 가려지면 기존 판서를 삭제하지 않고 `review_required`로 남깁니다.
- 판서 ROI 내 사람 비율 1%는 실험용 검토 기준입니다. 필기와 실제로 겹치는지에 대한 정답 기준이나 운영 임계값으로 검증되지 않았습니다.

이 검토 로직은 실험 스크립트에 연결했습니다. 이후 앱에는 아래 재탐색·합성 경로까지 연결했으며, 현재 Jetson 활성화 기록은 [GPU 서빙 문서](JETSON_GPU.md)에 있습니다. 가림 플래그만으로 전체 정확도가 개선됐다고 보고하지 않습니다. 사람 마스크는 그림자까지 모두 검출하지 못하며 흐림·지워진 필기·중복 장면 검증도 별도로 필요합니다.

추가한 경로는 사람을 제외한 여러 시점의 필기 관측으로 후보를 검증합니다. 후보별 실제 가림 여부에 대한 추가 정답 검토는 필요합니다. 깨끗한 후보가 없는 경우에는 추가 문맥 탐색 또는 복원을 평가하고, 없던 필기를 생성하거나 판서 자체를 삭제하지 않습니다.

## 재현과 산출물

- `scripts/audit_scene_selection.py`: 선택 장면·동등 후보의 사람 마스크와 검토 이미지 생성
- `experiments/scene-selection/darmstadt/audit.json`: 5개 선택 장면과 후보별 관측
- `experiments/scene-selection/stanford-writing/audit.json`: 2개 선택 장면과 검증 결과
- `experiments/scene-selection/stanford-timeline.jpg`: Stanford 2초 간격 관측 이미지
- `experiments/scene-selection/stanford-yolo/results.json`: Segmentation을 선택기에 넣은 재실행 결과
- 각 audit JSON의 `review_image`: 사람이 빨간색으로 표시된 실제 장면

모델은 저장소의 `models/segmentation/yolo26n-seg.pt`, Ultralytics 8.4.197, CPU, 입력 크기 640, confidence 0.25입니다. 가중치 SHA-256은 audit JSON에 기록합니다. 첫 검토·후보 제한 8개에 대한 결과이며 전체 강의 일반화 수치가 아닙니다.

## 재탐색 후 프레임 합성 경로

`easylecture/scene_recovery.py`를 앱의 판서 복원 경로에 연결했습니다. `EASYLECTURE_PERSON_MODEL`이 설정된 경우 실행하며, 미설정이면 기존 경로를 사용합니다. 현재는 이 절의 선택적 앱 연결까지 구현한 상태입니다.

1. 사람 마스크를 판서 관측·후보 생성 단계에도 반영하고, 같은 누적 판서 구간의 후보를 다시 탐색합니다. 확인된 삭제 경계를 넘지 않으며 최대 48개를 가까운 시점과 구간 전체에 분산해 검사합니다.
2. YOLO 사람 마스크에 OpenCV의 가림·그림자 추정을 합칩니다. 사람을 제외한 분산된 판서 특징점으로 좌표를 정렬합니다. 정렬 증거가 부족하거나 공통 노출 필기가 다른 후보는 사용하지 않습니다.
3. 깨끗한 같은 내용의 단일 장면이 있으면 그 장면을 제공합니다.
4. 없으면 두 개의 서로 다른 관측이 일치하는 영역만 복사해 판서를 합성합니다. 반복 관측된 필기를 이전의 빈 장면으로 덮지 않습니다.
5. 끝까지 관측되지 않은 영역은 결과에서 회색으로 표시합니다. 원본을 유지한 별도 이미지와 미관측 마스크도 보존하며, 회색은 복원된 배경이나 필기가 아닙니다.

원본 좌표의 donor·witness 픽셀 출처, 좌표 변환, 제외 사유를 NPZ·JSON에 기록합니다. 새로운 필기 생성이나 inpainting은 하지 않습니다. 원본·합성·미관측 영역을 분리해 검토할 수 있습니다.

### 실행 환경

로컬: `python -m pip install -e '.[ocr,person]'`

앱 실행 환경에 `EASYLECTURE_PERSON_MODEL=/절대/경로/yolo26n-seg.pt`를 지정합니다. Jetson에 적용하려면 모델을 공유 모델 폴더에 준비하고 `service.env`에 이 경로를 지정한 뒤 `JETSON_EXTRAS=ocr,person`으로 배포해야 합니다. 이 절의 초기 검증은 로컬 CPU에서 수행했습니다. 현재 Jetson의 TensorRT CUDA 활성화 기록은 [GPU 서빙 문서](JETSON_GPU.md)에 있습니다.

### 실제 재실행 결과

`datasets/external-boards/stanford-2400.mp4` 약 28초를 앱의 `process` 경로로 새로 처리했습니다. 판서 결과 3개 모두 부분 복원이었으며, 두 개는 복사할 증거가 부족했고 한 개는 일부 프레임 합성이 수행됐습니다. 교수 제거·전체 판서 복원 성공으로 보고하지 않습니다. 전체 구간에 반복해서 가려지는 영역과 후보 정렬·내용 검증 실패가 남아 있습니다.

산출물: `experiments/scene-selection/stanford-application/manifest.json`. 별도 고정 구간 비교: `experiments/scene-selection/stanford-recovery-tolerant/index.html`. 이 비교에는 시각 검토한 동일 필기 구간 0~28초의 추가 후보를 사용했으며, 이전 고정 구간의 픽셀 점수와 직접 비교하지 않습니다.

장면 단위 평가는 여전히 필요합니다. 세 개의 판서 중 중복·불완전한 장면이 있는지, 회색으로 표시한 미관측 영역에 중요한 필기가 있는지 별도 검토해야 합니다. 현재 연결 경로의 품질 문제는 [효용 검증](SCENE_UTILITY.md)에 기록했습니다.

연결·회귀 검증: `tests/test_scene_recovery.py`, `test_scene_validation.py`, `test_board_pages.py`, `test_page_restore.py`, `test_ocr.py`, `test_hosting.py`, `test_deploy_jetson.py`에서 53개 테스트가 통과했습니다. 실제 영상의 완전 복원 성공을 의미하지 않습니다.
