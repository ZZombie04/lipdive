"""우리말로 자연스러운 정도. 입모양이 같은 후보 가운데 "밖을 답장이 열어 줘" 같은 말을 뒤로 보낸다."""
from __future__ import annotations

import ctypes
import sys

import numpy as np


def roomy(gb: float = 11.0) -> bool:
    """언어 자료가 메모리를 0.6GB 쓰므로 넉넉한 PC 에서만 켠다."""
    if sys.platform != "win32":
        return True

    class S(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong), *((n, ctypes.c_ulonglong) for n in ("total", "free", "tp", "fp", "tv", "fv", "fx"))]

    s = S(size=ctypes.sizeof(S))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.total >= gb * 2 ** 30


class Natural:
    def __init__(self):
        self.kiwi, self.memo = None, {}
        if roomy():
            from kiwipiepy import Kiwi
            self.kiwi = Kiwi(num_workers=1)

    def score(self, texts: list[str]) -> np.ndarray:
        """문장마다의 로그 확률. 켜지 않은 PC 에서는 모두 0."""
        if self.kiwi is None:
            return np.zeros(len(texts))
        new = [t for t in dict.fromkeys(texts) if t not in self.memo]
        if len(self.memo) > 50000:
            self.memo, new = {}, list(dict.fromkeys(texts))
        for t, r in zip(new, self.kiwi.analyze(new, top_n=1) if new else ()):
            self.memo[t] = r[0][1]
        return np.array([self.memo[t] for t in texts])
