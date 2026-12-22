"""OLKAVS 저장소의 공개 예시 GIF에서 정면 부분을 읽어 해독 시간만 잰다. 영상과 문장은 저장하지 않는다."""
import argparse
import inspect
from pathlib import Path
import sys
import time
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageSequence
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lipdive import __version__, engine, face, segment, vsr


def read(path):
    tracker = face.FaceTracker()
    frames = []
    try:
        with Image.open(path) as image:
            if image.size != (480, 270):
                raise ValueError("OLKAVS의 480×270 다중 시점 GIF가 필요합니다")
            t = 0
            for frame in ImageSequence.Iterator(image):
                view = np.asarray(frame.convert("RGB"))[90:180, 160:320, ::-1]
                f = tracker(cv2.resize(view, (1280, 720), interpolation=cv2.INTER_CUBIC), t)
                if f.found:
                    frames.append(f)
                t += frame.info.get("duration", 40) / 1000
    finally:
        tracker.close()
    if len(frames) < 6:
        raise ValueError("정면 얼굴을 찾지 못했습니다")
    return segment.resample(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, nargs="+")
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    commands = engine.Commands(ROOT / "commands.json")
    with tempfile.TemporaryDirectory() as tmp:
        model = engine.Engine(net=vsr.load(engine.BASE), commands=commands, personal=Path(tmp))
    print(__version__, torch.__version__, model.dev, len(commands.texts), "commands", flush=True)
    modes = [{"quick": False}, {"quick": True}] if "quick" in inspect.signature(model.final).parameters else [{}]
    for path in args.samples:
        raw, geom = read(path)
        for mode in modes:
            times = []
            for i in range(3 + args.repeat):
                start = time.perf_counter()
                result = model.final(raw, geom, **mode)
                if i >= 3:
                    times.append((time.perf_counter() - start) * 1000)
            label = "빠른" if mode.get("quick") else "일반"
            print(path.name, len(raw), "frames", label, result.action, "ms p50/p90", *np.round(np.percentile(times, [50, 90]), 1), flush=True)


if __name__ == "__main__":
    main()
