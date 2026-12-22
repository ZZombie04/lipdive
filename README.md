# LipDive

소리 내지 않고 입모양으로 말하면, 웹캠이 읽어 ChatGPT 스카이다이브에 바로 지시합니다. 한국어 전용입니다.

[홍보 페이지](https://zzombie04.github.io/lipdive/) · [설치 파일 받기](https://github.com/ZZombie04/lipdive/releases/latest/download/LipDive-Setup.exe)

![LipDive 실행 화면](docs/run.png)

## 지금 상태: 0.9 시험판

| | |
|---|---|
| 확인함 | 새 폴더 설치, 한글 경로 설치, 덮어 설치, 제거, 개인 학습, 영상에서 시험용 입력창까지 전체 흐름 |
| 확인하는 중 | 실제 스카이다이브로 보내기, 소리 내지 않는 입모양에서의 정확도, 엔비디아 그래픽 |

## 필요한 것

- Windows 10(2004) 이상 64비트, 웹캠, 디스크 여유 8GB
- 스카이다이브가 들어 있는 ChatGPT 데스크톱 앱과 로그인
- 인텔 Arc 또는 엔비디아 그래픽을 권합니다. 없으면 CPU로 돌아가며 느립니다.

## 설치

1. `LipDive-Setup.exe`를 내려받아 실행합니다. 관리자 권한 없이 내 계정에만 설치됩니다.
2. 서명이 없는 프로그램이라 Windows가 "PC 보호" 창을 띄웁니다. `추가 정보` → `실행`을 누릅니다. 받은 파일이 맞는지는 릴리스의 `SHA256SUMS.txt`로 확인할 수 있습니다.
3. 구성 요소와 한국어 입모양 모델(290MB)을 원래 배포처에서 받아 설치합니다.

지울 때는 Windows 설정의 `설치된 앱`에서 LipDive를 제거합니다.

## 쓰는 법

1. **연습**: 화면의 문장을 소리 없이 말합니다. 단추 없이 한마디씩 자동으로 잘립니다. 40문장 한 바퀴를 마치고 `익히기`를 누릅니다. 두세 바퀴를 하면 더 정확해집니다.
2. **실행**: `연결`을 누르고 Windows 확인 창에서 승인한 뒤 `듣기 시작`을 누릅니다(`Ctrl+Alt+L`).
3. 입모양으로 지시합니다. 확신이 높으면 바로 보내고, 아니면 문장을 보여 줍니다. **끄덕이면 보내고 고개를 저으면 취소**합니다.
4. "멈춰", "그만"이라고 하면 스카이다이브 작업을 멈춥니다.

자주 쓰는 지시는 `commands.json`에서 바꿉니다. 설치 폴더(`%LOCALAPPDATA%\Programs\LipDive`)에 이 파일을 복사해 두면 그것을 먼저 씁니다.

## 정확도

- 입모양만으로는 "봄·몸·폼"처럼 똑같아 보이는 말이 많습니다. 그래서 등록된 지시를 먼저 견주고, 문맥과 내 연습 녹화를 함께 봅니다.
- 등록된 지시(136개)는 후보가 정해져 있어 유리합니다. **처음 해 보는 자유 문장은 아직 자주 틀립니다.** 바탕이 되는 공개 모델의 글자 오류율은 소리 내어 말하는 영상에서 약 27%입니다.
- 소리 내지 않을 때의 입모양은 사람마다 다릅니다. 연습 결과 화면에 학습에 쓰지 않은 녹화로 잰 내 정확도가 나옵니다.
- 연습을 마치고 시험 정확도가 95%를 넘는 구간이 확인되기 전에는 무엇이든 묻고 나서 보냅니다.

## 반응 속도

입을 다문 뒤 스카이다이브 입력칸에 전송될 때까지 약 0.75초입니다(멈춤 확인 0.28초, 판단 0.33초, 전송 0.14초).
인텔 Core Ultra 7 258V(Arc 140V)에서 말하는 영상을 웹캠 자리에 넣고 시험용 입력창으로 잰 중앙값이며, 등록된 지시 기준입니다. 자유 문장은 1초쯤 더 걸립니다.

## 안전

- 보내기·삭제·결제·제출처럼 되돌리기 어려운 말이 들어간 지시는 확신이 높아도 늘 확인을 받습니다.
- 스카이다이브는 높은 권한으로 실행되어 일반 프로그램의 입력을 받지 않습니다. 그래서 작은 연결 프로그램 하나만 Windows 확인을 거쳐 관리자 권한으로 실행합니다. 이 프로그램이 할 수 있는 일은 상태 보기, 글 넣기, 보내기, 지우기, 멈추기뿐이며 LipDive가 끝나면 함께 끝납니다. 코드는 [`bridge/LipDiveBridge.cs`](bridge/LipDiveBridge.cs) 한 파일입니다.
- 스카이다이브 입력칸에 직접 쓰던 글이 있으면 덮어쓰지 않습니다.

## 개인정보

- 웹캠 영상은 이 PC 안에서만 처리합니다. 인식한 지시 문장만 스카이다이브로 갑니다.
- 연습할 때 찍은 얼굴 아래쪽 영상은 `data` 폴더에만 저장됩니다. 제거할 때 함께 지울 수 있습니다.
- 사용 기록을 모으지 않습니다. 인터넷은 설치할 때만 씁니다.

## 개발

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv torch==2.16.0+xpu --index-url https://download.pytorch.org/whl/xpu
uv pip install --python .venv --require-hashes -r requirements.lock
uv pip install --python .venv pytest
```

모델 파일은 `models/olkavs/multiview_lip.pt`에 둡니다(받는 곳은 [NOTICE.md](NOTICE.md)).

```powershell
.venv\Scripts\python installer\build.py --test   # 시험용 입력창 만들기
.venv\Scripts\python -m pytest tests             # 시험
.venv\Scripts\python -m lipdive                  # 실행
.venv\Scripts\python installer\build.py          # 설치 파일 만들기
```

## 라이선스

코드는 [MIT](LICENSE)입니다. 모델 가중치는 이 저장소에 없고 별도 조건을 따릅니다([NOTICE.md](NOTICE.md)).
스카이다이브와 ChatGPT는 OpenAI의 제품이며, LipDive는 OpenAI와 관계없는 개인 프로젝트입니다.

만든 사람 [AI리치쌤](https://joo.is/AI%EB%A6%AC%EC%B9%98%EC%8C%A4)
