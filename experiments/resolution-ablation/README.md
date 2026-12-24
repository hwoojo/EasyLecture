# 분석 해상도의 영향

같은 원본에서 추출한 첫 300초의 600개 프레임을 사용했다. AccessMath lecture01과 lecture06 자료에서 분석 폭만 640, 480, 320으로 바꾸고 analyze와 build_pages를 실행했다. 원본 영상의 압축률과 다른 설정은 고정했다. 실행 코드는 최적화 커밋 e1e8989이며 파일 해시는 results.json에 기록했다.

| 자료 | 폭 640 | 폭 480 | 폭 320 |
| --- | ---: | ---: | ---: |
| lecture01 | 1개 | 2개 | 4개 |
| lecture06 | 2개 | 1개 | 1개 |

이 값은 출력 페이지 수다. 같은 원본에서 해상도가 바뀌자 페이지 수가 양방향으로 변했다. 페이지 수 감소만으로 품질 향상을 판정할 수 없다. 분석 해상도에 대한 민감성이 확인됐으며, 낮은 입력 해상도와 압축 노이즈가 결합한 실제 영상의 영향은 추가 평가가 필요하다. 전체 필기 누락률과 정답 페이지 수는 이 실험에서 측정하지 않았다.

원본 프레임은 experiments/ab-refinement/accepted의 lecture01과 lecture06-additional manifest를 사용했다. time < 300인 프레임을 고정하고 Config.analysis_width만 변경했다. capture_opencv_observations로 analyze의 관측을 저장한 뒤 같은 관측으로 build_pages를 실행했다. 이 자료는 기존 개발 자료이며 새로운 일반화 평가 자료로 취급하지 않는다.
