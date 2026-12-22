"""입이 움직이기 시작하고 멈추는 때를 찾는다. 단추를 누르지 않아도 한마디가 잘린다."""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .face import GEOM, LipFrame

_USE = [GEOM.index(n) for n in ("open", "in_w", "out_h", "out_w", "up_z", "lo_z", "jaw")]
_W = np.array([1.6, 1.0, 1.0, 1.0, 0.5, 0.5, 0.8], np.float32)


class Segmenter:
    """push() 는 (사건, 장면들) 을 돌려준다. 사건: None | 'start' | 'speaking' | 'pause' | 'again' | 'end' | 'drop'

    pause 는 입이 잠깐 멈춘 때로, 해독을 미리 시작하라는 신호다. again 은 멈춘 줄 알았는데 말이 이어진 때다.
    """

    def __init__(self, end_s=0.55, pause_s=0.16, pre=10, post=7, min_s=0.4, max_s=8.0, max_yaw=25.0):
        self.end_s, self.pause_s, self.pre, self.post = end_s, pause_s, pre, post
        self.min_s, self.max_s, self.max_yaw = min_s, max_s, max_yaw
        self.floor = 0.006      # 가만히 있을 때의 떨림(사람·조명마다 달라 계속 고쳐 잡는다)
        self.reset()

    def reset(self):
        self.ring: deque[LipFrame] = deque(maxlen=self.pre)
        self.g = None
        self._times = deque(maxlen=4)
        self.hist: deque[np.ndarray] = deque(maxlen=4)
        self.hot: deque[bool] = deque(maxlen=5)
        self.quiet: deque[float] = deque(maxlen=90)
        self.seg: list[LipFrame] | None = None
        self.last_move = 0.0
        self.paused = self.rest = False
        self.energy = 0.0
        self.lost = 0

    def _motion(self, f: LipFrame) -> float:
        v = f.geom[_USE] * _W
        self.g = v if self.g is None else 0.55 * v + 0.45 * self.g
        self.hist.append(self.g.copy())
        if len(self.hist) < 4:
            return 0.0
        dt = max(f.t - self._t3, 1e-3) if hasattr(self, "_t3") else 0.1
        return float(np.linalg.norm(self.hist[-1] - self.hist[0])) * min(0.1 / dt, 2.0)

    def push(self, f: LipFrame):
        if self._times and f.t - self._times[-1] > 0.35:
            active = self.seg is not None
            self.reset()
            if active:
                return "drop", []
        if not f.found or abs(f.yaw) > self.max_yaw:
            self.lost += 1
            if self.seg is not None and self.lost > 8:   # 얼굴을 돌리면 하던 말은 버린다.
                self.reset()
                return "drop", []
            return None, []
        self.lost = 0
        self._times.append(f.t)
        self._t3 = self._times[0]
        e = self.energy = self._motion(f)
        hi, lo = max(0.030, self.floor * 4.0), max(0.017, self.floor * 2.3)

        if self.seg is None:
            self.ring.append(f)
            self.quiet.append(e)
            if len(self.quiet) >= 30:
                self.floor = 0.97 * self.floor + 0.03 * float(np.percentile(self.quiet, 40))
                self.floor = min(self.floor, 0.02)
            self.hot.append(e > hi)
            if sum(self.hot) >= 3:
                self.seg, self.paused, self.rest, self.last_move = list(self.ring), False, False, f.t
                self.hot.clear()
                return "start", self.seg
            return None, []

        self.seg.append(f)
        if e > lo:
            self.last_move, self.paused = f.t, False
        if self.rest and e > hi:
            self.rest = False
            return "again", self.seg
        still = f.t - self.last_move
        if still >= self.end_s or f.t - self.seg[0].t >= self.max_s:
            seg, self.seg = self.seg, None
            self.ring.clear()
            self.quiet.clear()
            keep = [x for x in seg if x.t <= self.last_move + self.post / 30]
            moved = self.last_move - seg[min(self.pre, len(seg) - 1)].t
            return ("end", keep) if moved >= self.min_s - 0.15 else ("drop", [])
        if still >= self.pause_s and not self.paused:
            self.paused = self.rest = True
            return "pause", [x for x in self.seg if x.t <= self.last_move + self.post / 30]
        return "speaking", self.seg


def quality(frames: list[LipFrame]) -> str:
    """재촬영으로 해결할 수 있는 문제만 차단한다. 약한 입 움직임 자체는 거르지 않는다."""
    if len(frames) < 6:
        return "입모양을 조금 더 길게 보여 주세요"
    if np.median([f.face_px for f in frames]) < 60:
        return "카메라에 조금 더 가까이 와 주세요"
    if np.median([f.light for f in frames]) < 35:
        return "얼굴 앞쪽을 더 밝혀 주세요"
    if np.max(np.diff([f.t for f in frames])) > 0.2:
        return "영상이 끊겼어요. 한 번 더 말해 주세요"
    return ""


def resample(frames: list[LipFrame], fps: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """어두우면 웹캠 속도가 떨어진다. 시각을 기준으로 초당 30장에 맞춘다."""
    t = np.array([f.t for f in frames])
    n = max(2, int(round((t[-1] - t[0]) * fps)) + 1)
    at = np.linspace(t[0], t[-1], n)
    j = np.clip(np.searchsorted(t, at), 1, len(t) - 1)
    w = np.clip((at - t[j - 1]) / np.maximum(t[j] - t[j - 1], 1e-6), 0, 1)
    crops, geoms = [], []
    for a, b in zip(j, w):
        if b < 0.15 or b > 0.85:
            k = a - 1 if b < 0.5 else a
            crops.append(frames[k].crop)
        else:
            crops.append(cv2.addWeighted(frames[a - 1].crop, 1 - b, frames[a].crop, b, 0))
        geoms.append(frames[a - 1].geom * (1 - b) + frames[a].geom * b)
    return np.stack(crops), np.stack(geoms).astype(np.float32)


class HeadGesture:
    """끄덕임은 'yes', 가로젓기는 'no'."""

    def __init__(self, window=1.3, amp=5.0):
        self.window, self.amp = window, amp
        self.h: deque[tuple[float, float, float]] = deque()

    def reset(self):
        self.h.clear()

    @staticmethod
    def _swings(x: np.ndarray, amp: float) -> int:
        n, ref, way = 0, x[0], 0
        for v in x[1:]:
            if way >= 0 and v < ref - amp:
                n, ref, way = n + 1, v, -1
            elif way <= 0 and v > ref + amp:
                n, ref, way = n + 1, v, 1
            elif (way > 0 and v > ref) or (way < 0 and v < ref):
                ref = v
        return n

    def push(self, f: LipFrame) -> str | None:
        if not f.found:
            self.reset()
            return None
        self.h.append((f.t, f.pitch, f.yaw))
        while self.h and f.t - self.h[0][0] > self.window:
            self.h.popleft()
        if len(self.h) < 10:
            return None
        a = np.array(self.h)
        p, y = a[:, 1], a[:, 2]
        rp, ry = np.ptp(p), np.ptp(y)
        if rp > 1.4 * ry and self._swings(p, self.amp) >= 2:
            self.reset()
            return "yes"
        if ry > 1.4 * rp and self._swings(y, self.amp * 1.4) >= 2:
            self.reset()
            return "no"
        return None
