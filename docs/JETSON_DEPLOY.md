# Jetson 시연 서버 배포

이 문서는 기존 호스트 Python·사용자 systemd 배포 방식입니다. 컨테이너 구성은 [Docker 실행과 Jetson 배포](DOCKER_DEPLOY.md)를 참고하세요.

로컬에서 코드 수정·검증·커밋 후 SSH로 배포합니다. Jetson의 사용자 systemd 서비스가 앱과 ngrok을 실행합니다. 공개 ngrok 주소를 공유하면 팀원이 브라우저로 접속할 수 있습니다. 기본 구성에는 로그인 절차가 없으며, 주소를 아는 사람은 영상 열람·등록·삭제 기능을 사용할 수 있습니다. 필요할 때만 아래 선택 인증을 켭니다.

## Jetson 최초 준비

Tailscale로 접속 가능한 SSH 별칭을 예시에서 `jetson`으로 사용합니다. `user@Tailscale-IP`도 가능합니다. SSH 키 인증과 호스트 키 확인은 미리 완료하세요.

배포·상태·로그 조회의 기본 연결은 모두 **Tailscale을 통한 일반 SSH**입니다. 예를 들어 `ssh user@100.x.x.x`로 접속한다면 `./scripts/deploy-jetson.sh deploy user@100.x.x.x`로 배포합니다. ngrok은 웹 화면 공유에만 사용합니다. Tailscale 전용 SSH 기능을 따로 활성화할 필요는 없습니다.

로컬 `~/.ssh/config`에 별칭을 등록하면 매번 주소를 입력하지 않아도 됩니다.

```sshconfig
Host jetson
    HostName 100.x.x.x
    User your-user
    IdentityFile ~/.ssh/id_ed25519
```

실제 Tailscale IP·사용자·키 경로로 바꾼 뒤 `ssh jetson`으로 연결을 확인합니다. 이미 별칭이 있다면 그대로 사용하세요.

Jetson에는 다음이 필요합니다.

- Python 3.11 이상과 해당 버전의 venv 모듈
- FFmpeg, ffprobe, Bash, tar, flock, systemd 사용자 세션
- Jetson 아키텍처에 맞는 ngrok v3 실행 파일과 계정에서 할당한 HTTPS 도메인
- Python 패키지와 모델을 받을 인터넷 연결

ngrok은 [공식 Linux 설치 안내](https://ngrok.com/download/linux)를 따릅니다. 수동 다운로드 시 Jetson의 `uname -m`을 확인하고 ARM64 빌드를 선택하세요. 도메인과 토큰은 ngrok 대시보드에서 확인합니다. 설정 예시는 [ngrok v3 구성 문서](https://ngrok.com/docs/gateway/agent/config/v3)를 기준으로 합니다.

SSH 종료·재부팅 후에도 사용자 서비스를 실행하려면 Jetson에서 한 번 실행합니다.

```bash
sudo loginctl enable-linger "$USER"
systemctl --user show-environment
```

Jetson OS의 기본 Python이 3.11 미만이면 먼저 별도 Python을 준비하세요. 이 스크립트는 JetPack, CUDA, OS Python을 변경하지 않습니다. 기본 설치는 OCR을 포함한 CPU 실행이며, Jetson에서 GPU가 필요한 심층 모드는 JetPack·Python에 맞는 PyTorch 설치를 별도로 확인해야 합니다.

Snap으로 설치한 ngrok이 `cannot locate "matchpathcon" executable` 경고 뒤에 `Valid configuration file`을 출력하고 종료 코드가 0이면 설정 검증은 통과한 상태입니다. 이 경우 배포가 이어지지 않으면 `command -v ffmpeg ffprobe python3.11`로 필수 도구도 확인하세요. FFmpeg·ffprobe는 `sudo apt-get install ffmpeg`로 설치하며, 다른 Python 경로를 사용하면 배포 시 `JETSON_PYTHON`을 지정합니다.

`matchpathcon`만 설치해도 Snap ngrok이 `cannot create SELinux context from context string kernel`로 실패할 수 있습니다. 이 오류가 발생한 장비에서는 SELinux 설정을 변경하는 대신 위 공식 다운로드 안내의 ARM64 실행 파일을 설치하고 `command -v ngrok`이 해당 파일을 가리키는지 확인하세요. 사용자 경로인 `~/.local/bin`에 설치했다면 SSH 비대화형 셸의 PATH에도 포함되어야 합니다.

## 첫 배포

배포 스크립트는 **커밋된 코드만** 전송합니다. `easylecture/`, `pyproject.toml`, `deploy/`, 배포 스크립트에 미커밋 변경이 있으면 중단합니다. 검토한 변경을 커밋한 후 로컬에서 실행합니다.

```bash
./scripts/deploy-jetson.sh deploy jetson
```

처음에는 Jetson에 설정 예시 두 개를 생성하고 편집 안내와 함께 중단합니다. Jetson에서 파일을 편집합니다.

```bash
nano ~/.config/easylecture/service.env
nano ~/.config/easylecture/ngrok.yml
```

- `service.env`: `EASYLECTURE_ALLOWED_HOSTS`에 도메인만 입력합니다. 예: `my-demo.ngrok-free.app`.
- `ngrok.yml`: `authtoken`과 HTTPS `url`을 입력합니다. 두 파일의 도메인을 같게 설정하세요.
- Host 헤더 재작성은 설정하지 않습니다. 브라우저 Origin과 Host가 일치해야 업로드·삭제가 동작합니다.
- `service.env`는 `KEY=value` 또는 `KEY="value with spaces"` 형식입니다. 셸 명령·변수 치환은 지원하지 않습니다. 토큰·설정 파일은 Jetson에만 두며 저장소에 커밋하지 않습니다.

같은 배포 명령을 다시 실행하면 버전별 가상환경을 만들고 앱·ngrok 서비스를 시작합니다. 앱의 배포 버전과 실제 ngrok 공개 주소 응답을 확인한 뒤 완료합니다. 패키지 설치 실패 시 기존 앱 서비스는 유지됩니다. 앱 준비 확인 실패 시 이전 배포가 있으면 복귀를 시도합니다. ngrok 연결만 실패하면 앱은 실행 상태로 남으므로 로그를 확인하세요.

Python 실행 파일이나 선택 기능을 바꾸려면 로컬 명령에 지정합니다.

```bash
JETSON_PYTHON=/usr/bin/python3.12 JETSON_EXTRAS=none ./scripts/deploy-jetson.sh deploy jetson
```

`JETSON_EXTRAS` 기본값은 `ocr,stt`입니다. OCR과 Whisper 실행 패키지를 함께 설치합니다. `none`, `deep`, `stt`, `ocr,deep`, `ocr,stt`, `ocr,deep,stt`도 지원합니다. `deep` 설치만으로 Jetson GPU용 PyTorch 호환성이 보장되지는 않습니다.

## 모델 준비

OCR 가중치는 코드 배포와 별개입니다. 첫 시연 전에 Jetson에서 실행합니다.

```bash
export EASYLECTURE_OCR_MODELS="$HOME/easylecture-service/shared/models/ocr"
~/easylecture-service/current/.venv/bin/easylecture ocr-models --language en
~/easylecture-service/current/.venv/bin/easylecture ocr-models --language ko
```

영문 또는 한글 중 사용할 언어만 준비하면 됩니다. 심층 모드는 `EASYLECTURE_LECTURENET_MODEL`을 `~/easylecture-service/shared/models/segmentation/lecturenet_v34.dat`의 절대 경로로 설정한 뒤 `easylecture lecturenet-model`을 실행합니다. 서비스는 같은 모델 위치를 사용합니다.

## 수정 후 재배포와 추적

```bash
./scripts/deploy-jetson.sh deploy jetson
./scripts/deploy-jetson.sh status jetson
./scripts/deploy-jetson.sh logs jetson
```

`status`는 앱·ngrok 상태, 사용 가능한 버전, 현재 커밋·배포 ID·아카이브 SHA-256·Python 코드 해시, 작업 상태, 활성 ngrok 주소를 보여줍니다. `logs`는 두 서비스의 journal을 계속 표시합니다. Ctrl+C는 로그 조회만 종료합니다. 배포 기록은 Jetson의 `~/easylecture-service/deployments.log`, 설치된 패키지 버전은 각 배포 폴더의 `installed-packages.txt`에 남습니다. journal 보존 기간은 Jetson의 journald 설정을 따릅니다. ngrok은 접속 주소를 제공하며 배포 이력·앱 로그의 저장소 역할은 하지 않습니다.

처리 중이거나 대기 중인 강의가 있으면 배포를 중단합니다. 확인 직후 새 요청이 들어오는 경우에는 서비스 종료가 해당 처리가 끝나기를 기다릴 수 있습니다. 모델 다운로드나 업로드 도중의 재배포는 피하세요. 재부팅·전원 손실 이후 작업 자동 재개는 현재 앱에서 지원하지 않습니다.

이전 버전으로 복귀하려면 `status`에 나온 ID를 사용합니다.

```bash
./scripts/deploy-jetson.sh rollback jetson 20261114T120000Z-0123456789ab
```

복귀는 코드와 버전별 가상환경을 바꿉니다. 영상·결과·모델·사용자 설정은 공유 폴더에 유지되므로 데이터 형식 변경을 되돌리지는 않습니다. 배포 폴더는 자동 삭제하지 않으므로 Jetson 디스크 용량에 맞춰 오래된 버전을 정리하세요.

```text
~/easylecture-service/
  current -> releases/<배포 ID>
  releases/<배포 ID>/        코드·가상환경·deployment.json·설치 패키지 목록
  shared/data/              업로드·분석 결과
  shared/models/            모델 가중치
  deployments.log           활성화 기록
~/.config/easylecture/
  service.env               허용 도메인·선택 인증
  ngrok.yml                 ngrok 토큰·고정 HTTPS 주소
```

## 선택 인증

필요할 때 Jetson의 `service.env`에 두 줄을 함께 추가합니다.

```dotenv
EASYLECTURE_AUTH_USER=team
EASYLECTURE_AUTH_PASSWORD=your-demo-password
```

Jetson에서 `systemctl --user restart easylecture`로 반영합니다. 브라우저 기본 로그인 창을 사용하며 별도 계정 DB는 없습니다. 인증을 켜면 로컬 API와 SSH 터널 접속에도 같은 인증이 필요합니다. 끄려면 두 줄을 모두 제거하고 재시작합니다.

## 로컬 검증 범위

저장소 테스트는 허용 호스트, ngrok 주소의 동일 출처 변경 요청, 선택 인증, 배포 메타데이터, 스크립트 흐름을 검증합니다. 실제 ARM 패키지 설치, Jetson 사용자 systemd, ngrok 계정·공개 연결은 장비 설정 후 첫 배포에서 확인해야 합니다. 업로드 가능 크기·트래픽·시간 제한은 사용하는 ngrok 계정 조건을 확인하세요.
