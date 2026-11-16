# Jetson Whisper 모델

서비스의 모델 이름은 `tiny`, `base`, `small`, `medium`, `large-v3`입니다. 공유 위치는 Jetson의 `~/easylecture-service/shared/models/whisper`이며 앱은 `EASYLECTURE_WHISPER_MODELS` 설정으로 이 폴더를 사용합니다.

웹의 분석 설정에서 ‘Whisper 모델’에 이름을 입력합니다. 음성 언어는 `ko`, `en` 또는 자동 감지를 사용합니다. 준비된 모델은 로컬 파일로 읽습니다.

초기 설치 검증은 Orin NX CPU INT8·4스레드에서 수행했습니다. [현재 CUDA 실행·병렬 처리 구성](WHISPER_GPU_PARALLEL.md)을 별도로 제공합니다. 각 모델을 별도 프로세스에서 로드하고 1초 무음 파형을 VAD 없이 추론해 실행 호환성을 검사합니다. 검증 입력이 1초 무음이므로 언어별 인식 정확도와 실제 강의 처리 시간은 추가 측정이 필요합니다.

`base` 모델은 FFmpeg flite로 만든 영어 합성 음성을 실제 웹 작업으로 처리했습니다. 기대 문장과 결과가 `This is a speech recognition test for the lecture service.`로 일치했고, 공개 ngrok의 전사 결과도 확인했습니다. 기록은 `experiments/whisper-orin/web-check.json`입니다.

기본 Jetson 배포 패키지에 `stt`를 포함하도록 설정해 이후 배포에서도 Whisper 실행 패키지가 설치됩니다. 배포·모델 경로 회귀 테스트 8개가 통과했습니다.

2026-11-16에 5개 모델의 설치·로드·추론 검증을 완료했습니다. 실행 패키지는 faster-whisper 1.2.1·CTranslate2 4.9.0이며 모델별 파일 크기와 SHA-256은 `experiments/whisper-orin/installed.json`에 기록했습니다.
