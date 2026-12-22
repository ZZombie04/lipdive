"""OLKAVS 공개 예시 두 편을 ChatGPT 로그인으로 검사한다. --send를 붙일 때만 최대 4회 전송한다."""
import argparse
from hashlib import sha256
from pathlib import Path
import tempfile
import time

import torch

from benchmark import ROOT, read
from lipdive import astra, engine

# 원본의 정면 시점을 자른다. 사용자의 개인 녹화를 잘못 보내지 않도록 두 파일을 모두 먼저 확인한다.
SAMPLES = [
    ("156a699ea57ffe70421be0288ca9f8488448cc450f1a015f0c26012e2b2126c4", "그때 되게 한여름이어서 되게 뜨거웠거든요"),
    ("7987c398bca67d1f8ea90566160f8ea30b692642d14729f8a3f787ba6cd4aa27", "그래서 도서관엘 다시 들어갔어요 공부하기 위해서"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="sample_0.gif와 sample_1.gif가 있는 폴더")
    parser.add_argument("--send", action="store_true", help="입 주변 사진, 발화 길이와 벌림 변화, 세 후보를 전송합니다")
    parser.add_argument("--raw", action="store_true", help="진단용으로 PC가 모두 보류한 경우에도 Astra 응답을 검사합니다")
    parser.add_argument("--reverse", action="store_true", help="후보를 역순으로 비교합니다")
    args = parser.parse_args()
    paths = [args.folder / f"sample_{i}.gif" for i in range(len(SAMPLES))]
    for path, (digest, _) in zip(paths, SAMPLES):
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            parser.error(f"OLKAVS 공개 예시 원본이 필요합니다. {path.name}")
    options = [[SAMPLES[1][1], SAMPLES[0][1], "첫 번째 메일 열어서 요약해 줘"],
               ["이거 요약해 줘", "메일 보내 줘", "크롬 열어 줘"]]
    print(astra.MODEL, "ChatGPT · Codex" if args.send else "전송하지 않음")
    torch.set_num_threads(3)
    with tempfile.TemporaryDirectory() as tmp:
        local = engine.Engine(commands=engine.Commands(ROOT / "commands.json"), personal=Path(tmp))
    for path, (_, transcript) in zip(paths, SAMPLES):
        take = read(path)
        _, _, lp = local._encode(*take)
        for texts in options:
            if args.reverse:
                texts = texts[::-1]
            _, _, supported = local.support(lp, texts)
            print("PC에서 허용한 번호", [i + 1 for i, ok in enumerate(supported) if ok])
            expected = texts.index(transcript) + 1 if transcript in texts else 0
            print(path.name, "기대 번호", expected, end=" ", flush=True)
            if not any(supported) and not args.raw:
                print("해당 후보 없음 · 전송 생략")
                continue
            if not args.send:
                print("사진", len(astra.sheet(*take)), "bytes")
                continue
            start = time.perf_counter()
            try:
                answer = astra.review(take, texts)
            except astra.ReviewError as error:
                parser.error(str(error))
            accepted = answer is not None and supported[answer]
            print("응답", 0 if answer is None else answer + 1, "최종 추천", answer + 1 if accepted else 0,
                  f"{time.perf_counter() - start:.1f}초", flush=True)


if __name__ == "__main__":
    main()
