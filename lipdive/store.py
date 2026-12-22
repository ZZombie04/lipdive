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


@dataclass
class Clip:
    path: Path
    text: str
    take: int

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
