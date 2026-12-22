"""웹캠 장면에서 입 둘레 영상과 입모양 수치를 뽑는다. 얼굴 전체 영상은 밖으로 내보내지 않는다."""
from __future__ import annotations

import math
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
GEOM = ("open", "in_w", "out_h", "out_w", "area", "round", "up_z", "lo_z", "up_t", "lo_t", "jaw", "corner", "dark", "teeth")


@dataclass
class LipFrame:
    t: float
    found: bool = False
    crop: np.ndarray | None = None          # (size, size, 3) BGR
    geom: np.ndarray | None = None          # GEOM 순서의 수치
    yaw: float = 0.0
    pitch: float = 0.0
    face_px: float = 0.0                    # 두 눈 바깥 끝 사이 거리(픽셀)
    light: float = 0.0
    box: tuple = field(default_factory=tuple)  # 화면 표시용 입 상자


def _mediapipe(spare: Path | None = None):
    """MediaPipe 는 경로에 한글이 있으면 제 파일을 열지 못한다(사용자 이름이 한글인 PC).

    그때는 얼굴 찾기에 필요한 파일(5MB)만 영문 경로인 공용 폴더에 두고 그곳을 알려 준다.
    """
    import mediapipe as mp
    from mediapipe.python import solution_base as sb
    here = Path(mp.__file__).resolve().parent
    if spare is None and str(here).isascii():
        return mp
    root = (spare or Path(os.environ.get("ProgramData", "C:/ProgramData")) / "LipDive") / "mediapipe"
    for n in ("face_landmark", "face_detection"):
        for f in (here / "modules" / n).glob("*.*"):
            to = root / "modules" / n / f.name
            if not to.exists() or to.stat().st_size != f.stat().st_size:
                to.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, to)
    sb.__file__ = str(root / "python" / "solution_base.py")
    return mp


class FaceTracker:
    """scale 은 자르는 폭을 '두 눈 바깥 끝 거리'의 배수로 나타낸 값."""

    def __init__(self, scale: float = 1.5, smooth: float = 0.6, size: int = 144):
        mp = _mediapipe()
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.scale, self.smooth, self.size = scale, smooth, size
        self.reset()

    def reset(self):
        self._c = self._s = self._a = None

    def close(self):
        self.mesh.close()

    def __call__(self, bgr: np.ndarray, t: float) -> LipFrame:
        h, w = bgr.shape[:2]
        k = min(1.0, 640 / w)
        small = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else bgr
        res = self.mesh.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            self.reset()
            return LipFrame(t)
        p = np.array([(q.x * w, q.y * h, q.z * w) for q in res.multi_face_landmarks[0].landmark], np.float32)

        eye = p[263] - p[33]
        iod = float(np.linalg.norm(eye))
        ang = math.atan2(eye[1], eye[0])
        c = p[OUTER, :2].mean(0)
        a = self.smooth
        self._c = c if self._c is None else a * c + (1 - a) * self._c
        self._s = iod if self._s is None else 0.1 * iod + 0.9 * self._s   # 크기는 천천히: 입을 벌려도 배율이 흔들리지 않게
        self._a = ang if self._a is None else 0.3 * ang + 0.7 * self._a

        side, n = self._s * self.scale, self.size
        m = cv2.getRotationMatrix2D((float(self._c[0]), float(self._c[1])), math.degrees(self._a), n / side)
        m[:, 2] += n / 2 - self._c
        src = bgr
        if side > n * 2:  # 크게 줄일 때 생기는 물결무늬를 막는다.
            src = cv2.GaussianBlur(bgr, (0, 0), side / n * 0.35)
        crop = cv2.warpAffine(src, m, (n, n), flags=cv2.INTER_LINEAR if side > n else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        geom, yaw, pitch = self._geometry(p, iod, crop, m)
        x, y = self._c
        return LipFrame(t, True, crop, geom, yaw, pitch, iod, float(crop.mean()),
                        (x - side / 2, y - side / 2, side, math.degrees(self._a)))

    @staticmethod
    def _geometry(p, iod, crop, m):
        # 머리 방향의 축을 눈과 콧등으로 만든 뒤 그 좌표계로 옮긴다. 턱은 말할 때 움직이므로 기준으로 쓰지 않는다.
        ex = (p[263] - p[33]) / iod
        down = p[2] - p[168]
        down = down - ex * float(down @ ex)
        ey = down / (np.linalg.norm(down) + 1e-6)
        ez = np.cross(ex, ey)
        q = (p - p[168]) @ np.stack([ex, ey, ez]).T / iod
        d = lambda i, j: float(np.linalg.norm(q[i] - q[j]))
        inner = q[INNER, :2]
        nx = np.roll(inner, -1, 0)
        area = 0.5 * abs(float((inner[:, 0] * nx[:, 1] - nx[:, 0] * inner[:, 1]).sum()))
        per = float(np.linalg.norm(inner - nx, axis=1).sum()) + 1e-6
        # 입안의 어두운 정도와 이가 보이는 정도
        pts = (p[INNER, :2] @ m[:, :2].T + m[:, 2]).astype(np.int32)
        mask = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        dark = teeth = 0.0
        if area > 0.004 and mask.any():
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            v, s = hsv[..., 2][mask > 0].astype(float), hsv[..., 1][mask > 0].astype(float)
            ref = float(hsv[..., 2].mean()) + 1e-6
            dark, teeth = float((v < 0.55 * ref).mean()), float(((v > 0.95 * ref) & (s < 95)).mean())
        g = np.array([d(13, 14), d(78, 308), d(0, 17), d(61, 291), area, 4 * math.pi * area / per ** 2,
                      q[0, 2], q[17, 2], d(0, 13), d(14, 17), d(2, 152),
                      float(q[[61, 291], 1].mean() - q[13, 1]), dark, teeth], np.float32)
        yaw = math.degrees(math.atan2(float(ex[2]), float(np.hypot(ex[0], ex[1]))))
        pitch = math.degrees(math.atan2(float(ey[2]), float(np.hypot(ey[0], ey[1]))))
        return g, yaw, pitch
