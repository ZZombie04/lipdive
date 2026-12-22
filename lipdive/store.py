"""연습 녹화 보관. 얼굴 아래쪽(코~턱)만 저장하며 이 PC 밖으로 보내지 않는다."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HOME = ROOT.parent if (ROOT / ".installed").exists() else ROOT   # 설치본은 프로그램(app)과 모델·녹화를 따로 둔다.
DATA = HOME / "data"
RAW = 144          # 저장 크기
LONGEST = 160      # 모델에 넣는 가장 긴 장면 수
RAW_SCALE = 1.5    # 저장할 때의 배율(두 눈 바깥 끝 거리의 배수). 인식할 때 더 좁게 다시 자른다.


def recrop(clip: np.ndarray, scale: float, dx=0.0, dy=0.0, rot=0.0, flip=False, size=96) -> np.ndarray:
    """저장본(RAW_SCALE)에서 원하는 배율로 다시 자른다."""
    h = clip.shape[1]
    side = h * scale / RAW_SCALE
    m = cv2.getRotationMatrix2D((h / 2 + dx * side, h / 2 + dy * side), rot, size / side)
    m[:, 2] += size / 2 - np.array([h / 2 + dx * side, h / 2 + dy * side])
    out = np.stack([cv2.warpAffine(f, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for f in clip])
    return out[:, :, ::-1].copy() if flip else out


def stretch(clip: np.ndarray, r: float) -> np.ndarray:
    """길이를 r 배로. 1 보다 작으면 빨리 말한 것처럼 된다."""
    n = max(8, int(round(len(clip) * r)))
    return clip[np.clip(np.round(np.linspace(0, len(clip) - 1, n)).astype(int), 0, len(clip) - 1)]


def spoken(geom: np.ndarray | None, n: int) -> tuple[int, int]:
    """실제로 말한 구간. 앞뒤로 입을 다물고 있는 장면이 남으면 모델이 엉뚱한 말을 지어낸다."""
    if geom is None or n < 16:
        return 0, n
    e = np.abs(np.diff(geom[:, :4], axis=0)).sum(1)
    on = np.where(e > max(np.percentile(e, 95) * 0.35, 0.004))[0]
    return (int(on[0]), int(on[-1])) if len(on) > 4 and on[-1] - on[0] >= 8 else (0, n)


def speak(clip: np.ndarray, geom: np.ndarray | None) -> np.ndarray:
    """말한 구간만 잘라 바탕 모델이 배운 말의 빠르기로 맞춘다.

    짧은 말일수록 앞뒤로 입을 벌리고 다무는 시간의 몫이 크다. 그래서 길이에서 일정한 만큼을 뺀 값에 맞춘다.
    """
    a, b = spoken(geom, len(clip))
    c = clip[a:b]
    return stretch(c, float(np.clip(0.95 * (len(c) - 10), 12, min(LONGEST, 1.15 * len(c)))) / len(c))


@dataclass
class Clip:
    path: Path
    text: str
    take: int

    def geometry(self) -> np.ndarray:
        """실행할 때는 영상 전체를 JPEG에서 풀 필요가 없다."""
        with np.load(self.path, allow_pickle=False) as z:
            return z["geom"]

    def load(self) -> tuple[np.ndarray, np.ndarray]:
        with np.load(self.path, allow_pickle=False) as z:
            buf, off, geom = z["buf"], z["off"], z["geom"]
        frames = [cv2.imdecode(buf[a:b], cv2.IMREAD_COLOR) for a, b in zip(off[:-1], off[1:])]
        return np.stack(frames), geom


class Store:
    def __init__(self, root: Path = DATA):
        self.dir = Path(root) / "clips"
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, text: str, clip: np.ndarray, geom: np.ndarray) -> Clip:
        enc = [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].ravel() for f in clip]
        off = np.cumsum([0, *map(len, enc)])
        take = sum(c.text == text for c in self.all())
        n = int(time.time() * 1000)
        while (self.dir / f"{n}.npz").exists():     # 같은 순간에 저장해도 앞의 녹화를 덮어쓰지 않는다.
            n += 1
        p = self.dir / f"{n}.npz"
        np.savez(p, buf=np.concatenate(enc), off=off, geom=geom)
        p.with_suffix(".json").write_text(json.dumps({"text": text, "take": take}, ensure_ascii=False), "utf-8")
        return Clip(p, text, take)

    def all(self) -> list[Clip]:
        out = []
        for j in sorted(self.dir.glob("*.json")):
            p = j.with_suffix(".npz")
            if p.exists():
                d = json.loads(j.read_text("utf-8"))
                out.append(Clip(p, d["text"], d["take"]))
        return out

    def remove(self, c: Clip):
        c.path.unlink(missing_ok=True)
        c.path.with_suffix(".json").unlink(missing_ok=True)
