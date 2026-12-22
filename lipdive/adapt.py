"""연습 녹화로 모델을 한 사람의 입모양에 맞춘다.

영상 앞단은 그대로 두고, 뒤쪽 층에 작은 보정층(LoRA)만 붙여 학습한다. 녹화 몇 분으로도 과하게 외우지 않게 하기 위해서다.
효과는 학습에 쓰지 않은 녹화로만 잰다. 나아지지 않으면 저장하지 않는다.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import decode as D
from . import hangul as H
from . import vsr
from .store import recrop

RANK, ALPHA = 16, 32
STRETCH = 1.15   # 말 빠르기를 바꿔 볼 때 가장 길게 늘이는 비율


class LoRA(nn.Module):
    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(RANK, base.in_features, device=base.weight.device) / math.sqrt(RANK))
        self.B = nn.Parameter(torch.zeros(base.out_features, RANK, device=base.weight.device))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * (ALPHA / RANK)


def _targets(net):
    return [(n, m) for n, m in net.encoder.back.named_modules() if isinstance(m, vsr.Lin) and "pos_proj" not in n]


def wrap(net) -> dict[str, nn.Parameter]:
    for p in net.parameters():
        p.requires_grad_(False)
    out = {}
    for n, m in _targets(net):
        m.linear = LoRA(m.linear)
        out[n + ".A"], out[n + ".B"] = m.linear.A, m.linear.B
    for n in ("weight", "bias"):
        p = getattr(net.decoder.ctcdecoder.fc, n)
        out["ctc." + n] = p.requires_grad_(True)
    return out


def snapshot(params) -> dict[str, torch.Tensor]:
    return {k: v.detach().float().cpu().clone() for k, v in params.items()}


def apply_adapter(net, state: dict[str, torch.Tensor]):
    """보정값을 원래 층에 더해 넣는다. 실행 속도는 처음과 같다."""
    with torch.no_grad():
        for n, m in _targets(net):
            w = m.linear.weight
            w += (state[n + ".B"] @ state[n + ".A"] * (ALPHA / RANK)).to(w)
        fc = net.decoder.ctcdecoder.fc
        fc.weight.copy_(state["ctc.weight"].to(fc.weight))
        fc.bias.copy_(state["ctc.bias"].to(fc.bias))
    return net


def cer(hyp: str, ref: str) -> float:
    a, b = hyp.replace(" ", ""), ref.replace(" ", "")
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1] / max(1, len(b))


def split(texts: list[str]) -> tuple[list[int], list[int], list[int]]:
    """학습 / 새 녹화(같은 문장) / 처음 보는 문장."""
    groups: dict[str, list[int]] = {}
    for i, t in enumerate(texts):
        groups.setdefault(t, []).append(i)
    names = sorted(groups)
    unseen = set(names[4::8]) if len(names) >= 16 else set()
    tr, new, un = [], [], []
    for t in names:
        ix = groups[t]
        if t in unseen:
            un += ix
        elif len(ix) >= 2:
            tr += ix[:-1]
            new.append(ix[-1])
        else:
            tr += ix
    return tr, new, un


def _stretch(clip: np.ndarray, r: float) -> np.ndarray:
    n = max(8, int(round(len(clip) * r)))
    return clip[np.clip(np.round(np.linspace(0, len(clip) - 1, n)).astype(int), 0, len(clip) - 1)]


def _augment(clip, scale, rng):
    c = recrop(_stretch(clip, rng.uniform(0.88, STRETCH)), scale * rng.uniform(0.9, 1.1), rng.uniform(-.05, .05), rng.uniform(-.05, .05),
               rng.uniform(-5, 5), rng.random() < 0.5)
    g, b = rng.uniform(0.8, 1.25), rng.uniform(-14, 14)
    return np.clip((c / 255.0) ** g * 255 + b, 0, 255).astype(np.uint8)


SIZES = (64, 96, 128, 192, 256, 384)   # 길이 종류를 고정한다. 새 크기마다 GPU 가 준비를 다시 하기 때문이다.


def _size(n: int) -> int:
    return next((s for s in SIZES if n <= s), math.ceil(n / 64) * 64)


@torch.inference_mode()
def _front(net, clips, dev, tick=lambda f: None, T=0):
    """앞단 특징은 학습 중에 변하지 않으므로 한 번만 계산한다."""
    T = max([T, *(_size(len(c)) for c in clips)]) if T else 0
    out = []
    for n, c in enumerate(clips):
        x = F.pad(vsr.normalize(c), (0, 0, 0, 0, 0, (T or _size(len(c))) - len(c)))[None]
        out.append(net.encoder.front(x.to(dev))[0, : len(c)].cpu().clone())
        tick((n + 1) / len(clips))
    return out


def _batch(fs, dev, T=0):
    T = T or _size(max(map(len, fs)))
    x = torch.stack([F.pad(f, (0, 0, 0, T - len(f))) for f in fs]).to(dev)
    mask = torch.arange(T)[None] >= torch.tensor([len(f) for f in fs])[:, None]
    return x, mask.to(dev)


def _encode(net, fs, dev, T=0):
    x, m = _batch(fs, dev, T)
    return net.medium(net.encoder.back(net.encoder.projection(x), m)), m


@torch.inference_mode()
def _probs(net, feats, dev, T, B):
    """늘 같은 크기(B x T)로 묶어 계산한다. 모자란 자리는 앞의 것으로 채운다."""
    out = []
    for i in range(0, len(feats), B):
        fs = feats[i:i + B]
        h, _ = _encode(net, fs + [fs[0]] * (B - len(fs)), dev, T)
        lp = net.ctc(h).float().cpu()
        out += [lp[k, : len(f)] for k, f in enumerate(fs)]
    return out


def _eval(net, feats, texts, idx, dev, T, B):
    if not idx:
        return None
    lps = _probs(net, [feats[i] for i in idx], dev, T, B)
    return float(np.mean([cer(D.greedy(lp.numpy()), texts[i]) for lp, i in zip(lps, idx)]))


@torch.inference_mode()
def best_scale(net, clips, texts, dev, T, B, scales=(0.7, 0.85, 1.0, 1.15, 1.3), limit=24) -> float:
    """이 웹캠과 얼굴에 맞는 자르기 배율을 정답이 가장 잘 나오는 값으로 고른다."""
    pick = list(range(len(clips)))
    random.Random(0).shuffle(pick)
    pick = pick[:limit]
    sc = []
    for s in scales:
        lps = _probs(net, _front(net, [recrop(clips[i], s) for i in pick], dev, T=T), dev, T, B)
        sc.append(np.mean([D.ctc_scores(lp, [texts[i]])[0] / len(lp) for lp, i in zip(lps, pick)]))
    return scales[int(np.argmax(sc))]


def train(items: list[tuple[str, np.ndarray]], net, out: Path, steps=240, lr=2e-4, variants=4, frames=768,
          seed=0, progress=lambda f, s: None) -> dict:
    dev = next(net.parameters()).device
    rng = random.Random(seed)
    torch.manual_seed(seed)
    texts, clips = [H.clean(t) for t, _ in items], [c for _, c in items]
    tr, new, un = split(texts)
    if len(tr) < 8:
        raise ValueError("연습 녹화가 부족합니다")
    net.eval()
    # GPU 는 처음 보는 크기마다 준비에 10초 넘게 쓴다. 그래서 길이·묶음·글자 수를 처음부터 끝까지 하나로 고정한다.
    T = _size(math.ceil(max(map(len, clips)) * STRETCH))
    B = max(2, frames // T)
    L = math.ceil((max(len(H.encode(t)) for t in texts) + 1) / 16) * 16
    progress(0.02, "입 둘레 맞추는 중")
    scale = best_scale(net, [clips[i] for i in tr], [texts[i] for i in tr], dev, T, B)
    progress(0.12, "영상 읽는 중")
    plain = _front(net, [recrop(c, scale) for c in clips], dev, T=T)
    pool = [(plain[i], texts[i]) for i in tr]
    for v in range(variants):
        fs = _front(net, [_augment(clips[i], scale, rng) for i in tr], dev,
                    lambda f, v=v: progress(0.12 + 0.28 * (v + f) / variants, "영상 읽는 중"), T=T)
        pool += [(f, texts[i]) for f, i in zip(fs, tr)]

    held = new + un
    before = {"new": _eval(net, plain, texts, new, dev, T, B), "unseen": _eval(net, plain, texts, un, dev, T, B)}
    start = best = _eval(net, plain, texts, held, dev, T, B) if held else None
    params = wrap(net)
    lora = [p for k, p in params.items() if not k.startswith("ctc.")]
    opt = torch.optim.AdamW([{"params": lora, "lr": lr}, {"params": [params["ctc.weight"], params["ctc.bias"]], "lr": lr * 0.5}], weight_decay=0.01, foreach=False)
    keep, ctc = None, nn.CTCLoss(blank=D.BLANK, zero_infinity=True)
    for st in range(1, steps + 1):
        for g, base in zip(opt.param_groups, (lr, lr * 0.5)):
            g["lr"] = base * min(1.0, st / 20) * (0.5 + 0.5 * math.cos(math.pi * st / steps))
        fs, ys = [], []
        for f, t in rng.choices(pool, k=B):
            f = f.clone()
            for _ in range(2):   # 몇 장을 가려 한 장면에만 기대지 않게 한다.
                w = rng.randint(0, max(1, len(f) // 12))
                a = rng.randint(0, len(f) - w)
                f[a:a + w] = 0
            fs.append(f)
            ys.append(H.encode(t))
        h, m = _encode(net, fs, dev, T)
        lp = net.ctc(h).float().cpu().transpose(0, 1)
        l1 = ctc(lp, torch.tensor(sum(ys, [])), torch.tensor([len(f) for f in fs]), torch.tensor([len(y) for y in ys]))
        inp = torch.tensor([[H.SOS, *y] + [0] * (L - 1 - len(y)) for y in ys], device=dev)
        tgt = torch.tensor([[*y, H.EOS] + [0] * (L - 1 - len(y)) for y in ys], device=dev)
        l2 = F.nll_loss(net.att(h, inp, m).flatten(0, 1), tgt.flatten(), ignore_index=0)
        loss = 0.5 * l1.to(dev) + 0.5 * l2
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(params.values()), 5.0)
        opt.step()
        progress(0.4 + 0.55 * st / steps, "입모양 익히는 중")
        if held and (st % 40 == 0 or st == steps):
            c = _eval(net, plain, texts, held, dev, T, B)
            if c < best - 1e-6:
                best, keep = c, snapshot(params)
    if not held:
        keep = snapshot(params)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {"clips": len(items), "train": len(tr), "scale": scale, "before": before, "held_before": start, "held_after": best, "adopted": keep is not None}
    if keep is not None:
        torch.save(keep, out / "adapter.pt")
        fresh = apply_adapter(vsr.load(_base(), dev), keep)
        rep["after"] = {"new": _eval(fresh, plain, texts, new, dev, T, B), "unseen": _eval(fresh, plain, texts, un, dev, T, B)}
    (out / "weights.json").write_text(json.dumps({"scale": scale}), "utf-8")
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), "utf-8")
    progress(1.0, "끝")
    return rep


def _base():
    from .engine import BASE
    return BASE


def calibrate(engine, items: list[tuple[str, np.ndarray]], out: Path, target=0.95) -> dict:
    """묻지 않고 보내도 되는 기준을 정한다. 학습에 쓰지 않은 녹화에서 target 이상 맞는 지점."""
    texts = [H.clean(t) for t, _ in items]
    tr, new, un = split(texts)
    engine.build_memory([items[i] for i in tr])
    rows = []
    for i in new + un:
        enc = engine._encode(items[i][1])
        ranked, _, _ = engine.score(items[i][1], enc=enc)
        if ranked:
            lp = enc[1]
            rows.append((ranked[0][1], ranked[0][0] == texts[i], any(t == texts[i] for t, _ in ranked[:3]),
                         engine._fit(lp, ranked[0][0]), engine._fit(lp, texts[i])))
    engine.build_memory(items)
    rep = {"n": len(rows), "top1": None, "top3": None, "auto": 1.01, "fit": engine.w.fit}
    if rows:
        rep["top1"], rep["top3"] = float(np.mean([r[1] for r in rows])), float(np.mean([r[2] for r in rows]))
        rep["fit"] = round(float(np.percentile([r[4] for r in rows], 10)) - 0.1, 3)   # 정답 열 가운데 아홉이 통과하는 선
    if len(rows) >= 15:     # 표본이 적으면 바로 보내기를 켜지 않는다.
        for th in np.arange(0.4, 1.0, 0.02):
            hit = [r[1] for r in rows if r[0] >= th and r[3] >= rep["fit"]]
            if len(hit) >= 8 and np.mean(hit) >= target:
                rep["auto"], rep["coverage"] = round(float(th), 2), len(hit) / len(rows)
                break
    engine.w.auto, engine.w.fit = rep["auto"], rep["fit"]
    f = Path(out) / "weights.json"
    d = json.loads(f.read_text("utf-8")) if f.exists() else {}
    d.update(auto=rep["auto"], fit=rep["fit"])
    f.write_text(json.dumps(d), "utf-8")
    return rep
