"""연습 녹화와 직접 견주기. 같은 사람이 같은 말을 다시 하면 입의 움직임도 닮는다.

신경망이 헷갈려도, 전에 연습한 지시라면 움직임의 모양으로 알아본다. 말 빠르기 차이는 시간축을 늘이고 줄여 맞춘다.
"""
from __future__ import annotations

import numpy as np

from .face import GEOM

# 머리 움직임에 덜 흔들리고 입의 모양을 잘 드러내는 값만 쓴다.
_USE = [GEOM.index(n) for n in ("open", "in_w", "out_h", "out_w", "area", "round", "up_z", "lo_z", "jaw", "dark", "teeth")]
FPS_CUT = 2     # 초당 15장으로 줄여 견준다. 정확도는 같고 네 배 빠르다.


def trim(geom: np.ndarray) -> np.ndarray:
    """앞뒤로 입을 다물고 있던 부분을 뺀다."""
    if len(geom) < 8:
        return geom
    e = np.abs(np.diff(geom[:, :4], axis=0)).sum(1)
    on = np.where(e > max(e.max() * 0.12, 0.004))[0]
    return geom[max(0, on[0] - 1): on[-1] + 2] if len(on) > 4 else geom


def distances(q: np.ndarray, bank: np.ndarray, size: np.ndarray, slope: float = 0.3) -> np.ndarray:
    """q: (n, D), bank: (K, M, D), size: 각 길이. 시간축을 맞춘 거리 K 개를 한꺼번에 구한다."""
    n, (K, M) = len(q), bank.shape[:2]
    # 긴 녹화가 쌓여도 (K, n, M, D) 크기의 차이 배열을 만들지 않는다.
    if K > 128:
        return np.concatenate([distances(q, bank[i:i+128], size[i:i+128], slope) for i in range(0, K, 128)])
    cost = q @ bank.transpose(0, 2, 1)
    cost *= -2
    cost += (q * q).sum(-1)[None, :, None]
    cost += (bank * bank).sum(-1)[:, None, :]
    np.sqrt(np.maximum(cost, 0, out=cost), out=cost)
    d = np.full((K, n + 1, M + 1), 1e9)
    d[:, 0, 0] = 0
    for s in range(2, n + M + 1):               # 대각선 하나를 한 번에
        i = np.arange(max(1, s - M), min(n, s - 1) + 1)
        j = s - i
        c = cost[:, i - 1, j - 1]
        d[:, i, j] = c + np.minimum(d[:, i - 1, j - 1], np.minimum(d[:, i - 1, j], d[:, i, j - 1]) + slope * c)
    return d[np.arange(K), n, size] / (n + size)


class Memory:
    def __init__(self, items: list[tuple[str, np.ndarray]]):
        """items: (문장, 입 둘레 값 (T, 14))"""
        g = [trim(x)[:, _USE] for _, x in items]
        a = np.concatenate(g)
        self.mu, self.sd = a.mean(0), a.std(0) + 1e-6
        self.texts = [t for t, _ in items]
        f = [self._feat(x) for x in g]
        self.size = np.array([len(x) for x in f])
        self.bank = np.zeros((len(f), self.size.max(), f[0].shape[1]), dtype=np.float32)
        for k, x in enumerate(f):
            self.bank[k, : len(x)] = x

    def _feat(self, g: np.ndarray) -> np.ndarray:
        z = (g - self.mu) / self.sd
        z = z - z.mean(0)
        return np.hstack([z, 2 * np.gradient(z, axis=0)])[::FPS_CUT]

    def match(self, geom: np.ndarray, skip: int | None = None) -> dict[str, float]:
        """문장마다 닮은 정도. 0 은 여느 문장만큼, 클수록 닮았다. skip: 자기 자신을 빼고 볼 때."""
        g = trim(geom)
        if len(g) < 6:
            return {}
        d = distances(self._feat(g[:, _USE]), self.bank, self.size)
        if skip is not None:
            d[skip] = np.inf
        ok = d[np.isfinite(d)]
        if len(ok) < 6:
            return {}
        mid = np.median(ok)
        unit = max(1e-6, mid - np.percentile(ok, 16))
        out: dict[str, float] = {}
        for t, x in zip(self.texts, d):
            if np.isfinite(x):
                out[t] = max(out.get(t, -9.0), float((mid - x) / unit))
        return out
