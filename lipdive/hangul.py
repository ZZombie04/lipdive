"""한글 자모와 입모양.

모델은 자모 번호로 답하고, 입모양이 겹치는 말을 가리는 데에는 입모양 부류(비짐)를 쓴다.
"""
from __future__ import annotations

import re
from functools import lru_cache

CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONG = "ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"
SOS, EOS, UNK, SPACE = 1, 2, 3, 4
CHO0, JUNG0, JONG0 = 5, 24, 45  # 번호표에서 각 묶음이 시작하는 자리
VOCAB = 72


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^가-힣 ]", " ", text)).strip()


def encode(text: str) -> list[int]:
    out: list[int] = []
    for ch in clean(text):
        if ch == " ":
            out.append(SPACE)
            continue
        c = ord(ch) - 0xAC00
        out += [CHO0 + c // 588, JUNG0 + c % 588 // 28]
        if c % 28:
            out.append(JONG0 + c % 28 - 1)
    return out


def decode(ids) -> str:
    """자모 번호를 글자로 모은다. 짝이 맞지 않는 자모는 버린다."""
    out, cho, jung = [], None, None

    def flush(jong=0):
        nonlocal cho, jung
        if cho is not None and jung is not None:
            out.append(chr(0xAC00 + cho * 588 + jung * 28 + jong))
        cho = jung = None

    for i in ids:
        if CHO0 <= i < JUNG0:
            flush()
            cho = i - CHO0
        elif JUNG0 <= i < JONG0:
            if cho is not None and jung is None:
                jung = i - JUNG0
            else:
                flush()
        elif JONG0 <= i < VOCAB:
            flush(i - JONG0 + 1)
        elif i == SPACE:
            flush()
            out.append(" ")
    flush()
    return re.sub(r" +", " ", "".join(out)).strip()


# ── 입모양 부류 ────────────────────────────────────────────────
# B 입술 닿음 · D 혀끝 · S 이가 보임 · G 겉으로 거의 보이지 않음
_CHO_V = {**dict.fromkeys("ㅁㅂㅃㅍ", "B"), **dict.fromkeys("ㄴㄷㄸㅌㄹ", "D"),
          **dict.fromkeys("ㅅㅆㅈㅉㅊ", "S"), **dict.fromkeys("ㄱㄲㅋㅎㅇ", "G")}
_JUNG_V = {"ㅏ": "a", "ㅑ": "a", "ㅓ": "v", "ㅕ": "v", "ㅗ": "o", "ㅛ": "o", "ㅜ": "u", "ㅠ": "u", "ㅡ": "e", "ㅣ": "i",
           "ㅐ": "A", "ㅔ": "A", "ㅒ": "A", "ㅖ": "A", "ㅘ": "oa", "ㅝ": "uv", "ㅚ": "uA", "ㅙ": "uA", "ㅞ": "uA",
           "ㅟ": "ui", "ㅢ": "ei"}
# 겹받침은 (남는 소리, 다음 모음으로 넘어가는 소리)
_SPLIT = {"ㄳ": "ㄱㅅ", "ㄵ": "ㄴㅈ", "ㄶ": "ㄴㅎ", "ㄺ": "ㄹㄱ", "ㄻ": "ㄹㅁ", "ㄼ": "ㄹㅂ", "ㄽ": "ㄹㅅ", "ㄾ": "ㄹㅌ",
          "ㄿ": "ㄹㅍ", "ㅀ": "ㄹㅎ", "ㅄ": "ㅂㅅ"}


@lru_cache(maxsize=65536)
def visemes(text: str) -> str:
    """소리 나는 대로 입모양 부류를 늘어놓는다. 받침은 입술이 닿는 것만 남고 나머지는 겉에서 보이지 않는다."""
    s = clean(text).replace(" ", "")
    syl = [((ord(c) - 0xAC00) // 588, (ord(c) - 0xAC00) % 588 // 28, (ord(c) - 0xAC00) % 28) for c in s]
    out, carry = [], ""
    for n, (c, v, f) in enumerate(syl):
        cho = carry or CHO[c]
        carry = ""
        out.append(_CHO_V[cho] + _JUNG_V[JUNG[v]])
        if not f:
            continue
        j = JONG[f - 1]
        nxt = CHO[syl[n + 1][0]] if n + 1 < len(syl) else ""
        keep = j
        if nxt == "ㅇ" and j != "ㅇ":  # 이어 읽기
            if j in _SPLIT:
                keep, carry = _SPLIT[j]
            else:
                keep, carry = "", j
            if carry == "ㅎ":
                carry = ""
        if any(x in "ㅁㅂㅍ" for x in _SPLIT.get(keep, keep)) and keep != "ㄼ":
            out.append("B")
    return "".join(out)


_NEAR = {frozenset(p): 0.45 for p in ("DS", "DG", "SG", "ou", "ei", "eu", "va", "vA", "Aa", "Ai", "vo")}


def distance(a: str, b: str) -> float:
    """두 말의 입모양 거리(0이면 겉으로 구별되지 않음). 긴 쪽 길이로 나눈 값."""
    x, y = visemes(a), visemes(b)
    if not x or not y:
        return 1.0
    prev = [0.6 * j for j in range(len(y) + 1)]
    for i, p in enumerate(x, 1):
        cur = [0.6 * i]
        for j, q in enumerate(y, 1):
            sub = 0.0 if p == q else _NEAR.get(frozenset((p, q)), 1.0)
            cur.append(min(prev[j] + 0.6, cur[-1] + 0.6, prev[j - 1] + sub))
        prev = cur
    return prev[-1] / max(len(x), len(y))
