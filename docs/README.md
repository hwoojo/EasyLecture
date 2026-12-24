# 문서 목록

2026 세종대학교 AI로봇학과 학술제 제출용 EasyLecture 개발 과정에서 작성한 사용·설계·배포 문서와 실험 기록 아카이브입니다.

## 사용 및 아키텍처

- [사용 안내와 CLI 옵션](USER_GUIDE.md)
- [아키텍처와 데이터 계약](ARCHITECTURE.md)
- [프로젝트 현황과 실험 기록](PROJECT_STATUS.md)
- [단계별 개발 범위](ROADMAP.md)
- [검증 기록](VALIDATION.md)

## 배포 및 Jetson GPU

- [Docker 실행과 Jetson 배포](DOCKER_DEPLOY.md)
- [Jetson 시연 서버 배포 (호스트 systemd)](JETSON_DEPLOY.md)
- [Jetson Orin NX GPU 추론 (TensorRT 사람 분할·OCR)](JETSON_GPU.md)
- [Whisper CUDA와 병렬 처리](WHISPER_GPU_PARALLEL.md)
- [Jetson Whisper 모델 확인 기록](WHISPER_MODELS.md)

## 판서 분석·복원·경계 개선 기록

- [누적 판서 선택 설계](BOARD_PAGES.md)
- [관측 기반 부분 복원 설계](PAGE_RESTORATION.md)
- [품질 개선 원인 분석](QUALITY_IMPROVEMENT.md)
- [A/B 개선 보고서](AB_REFINEMENT.md)
- [판서 경계 오류 감사](BOARD_BOUNDARY_AUDIT.md)
- [판서 경계 개선 전후 비교](BOARD_BOUNDARY_REFINEMENT.md)
- [판서 경계 별도 구간 검증](BOARD_BOUNDARY_VALIDATION.md)
- [판서 경계 정렬 분리 실험](BOARD_BOUNDARY_ABLATION.md)
- [관측 합성 튜닝](COMPOSITION_TUNING.md)
- [첫 처리 최적화와 전후 측정](FIRST_RUN_OPTIMIZATION.md)

## 장면 검증 및 모델 비교

- [AccessMath 재현 및 비교](ACCESSMATH.md)
- [외부 영상 비교](EXTERNAL_BOARD_COMPARISON.md)
- [판서 세그멘테이션 조사](SEGMENTATION_SURVEY.md)
- [공개 체크포인트 실행 비교](SEGMENTATION_COMPARISON.md)
- [모델 검증 기록](MODEL_VALIDATION.md)
- [장면 선택 검증](SCENE_VALIDATION.md)
- [장면 보조 검증](SCENE_SECONDARY_VERIFICATION.md)
- [OpenCV + YOLO 장면 효용 평가](SCENE_UTILITY.md)

## OCR 및 관련 연구 조사

- [V1 OCR 구현과 실행 결과](V1_OCR.md)
- [OCR 모델 및 후보 조사](C_SURVEY.md)
- [손필기 OCR 조사](HANDWRITING_OCR_SURVEY.md)
- [관련 저장소 코드 조사](RESEARCH.md)
