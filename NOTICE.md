# 다른 저작물 고지

LipDive의 코드는 MIT 라이선스입니다. 아래 저작물은 각자의 조건을 따릅니다.

## 한국어 입모양 모델 가중치 (이 저장소에 없음)

설치할 때 원래 배포처(OLKAVS, https://github.com/IIP-Sogang/olkavs-avspeech)에서 `multiview_lip.pt`를 직접 받습니다.
배포처는 스크립트를 MIT로 공개한다고 밝혔지만 가중치의 이용 조건은 따로 적어 두지 않았습니다.
연구와 개인 사용이 아닌 용도로 쓰려면 배포처에 확인해 주세요. 이 저장소의 MIT 라이선스는 가중치에 적용되지 않습니다.

## 신경망 구조

`lipdive/vsr.py`는 위 가중치를 읽을 수 있도록 층의 이름과 구조를 맞춘 구현입니다. 원 스크립트의 고지는 다음과 같습니다.

- OLKAVS Scripts, MIT License
- Conformer 부분: Copyright (c) 2021, Soohwan Kim. Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0). 바꾼 점: 실행에 필요한 층만 다시 작성

## 설치할 때 받는 구성 요소

PyTorch(BSD-3-Clause), MediaPipe(Apache-2.0), OpenCV(Apache-2.0), Qt for Python(LGPL-3.0), Kiwi(LGPL-3.0), NumPy(BSD-3-Clause), uv(MIT/Apache-2.0), CPython(PSF).
전체 목록과 버전은 `requirements.lock`에 있습니다.

스카이다이브와 ChatGPT는 OpenAI의 제품입니다. LipDive는 OpenAI와 관계없는 개인 프로젝트입니다.
