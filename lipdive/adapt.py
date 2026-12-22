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
from .store import recrop, stretch

RANK, ALPHA = 16, 32
STRETCH = 1.18   # 말 빠르기를 바꿔 볼 때 가장 길게 늘이는 비율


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


def folds(texts: list[str], k: int = 4, seed: int = 0) -> list[int]:
    """녹화마다 어느 조에서 시험할지. 같은 문장을 여러 번 찍었으면 서로 다른 조로 보낸다."""
    groups: dict[str, list[int]] = {}
    for i, t in enumerate(texts):
        groups.setdefault(t, []).append(i)
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    out, at = [0] * len(texts), 0
    for t in names:
        for i in groups[t]:
            out[i] = at % k
            at += 1
    return out


NATURAL = 6.0    # 바탕 모델이 배운 말의 빠르기(글자 하나에 장면 몇 장)


def pace_of(items) -> float:
    """이 사람의 말 빠르기. 소리 없이 또박또박 말하면 느려진다."""
    r = [len(c) / max(1, len(t.replace(" ", ""))) for t, c in items]
    return round(float(np.clip(np.median(r) / NATURAL, 1.0, 1.8)), 2)


def _augment(clip, scale, rng):
    c = recrop(stretch(clip, rng.uniform(0.85, STRETCH)), scale * rng.uniform(0.87, 1.13), rng.uniform(-.05, .05), rng.uniform(-.05, .05),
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


@torch.inference_mode()
def best_scale(net, clips, texts, dev, T, B, scales=(0.9, 1.1, 1.3), limit=24) -> float:
    """이 웹캠과 얼굴에 맞는 자르기 배율. 정답이 다른 문장보다 앞서는 정도로 고른다.

    정답의 점수만 보면 아무 말에나 후한 배율이 뽑힌다. 반드시 다른 문장과 견주어야 한다.
    """
    pick = list(range(len(clips)))
    random.Random(0).shuffle(pick)
    pick, pool = pick[:limit], sorted(set(texts))
    size, sc = np.array([len(H.encode(t)) for t in pool]), []
    for s in scales:
        lps = _probs(net, _front(net, [recrop(clips[i], s) for i in pick], dev, T=T), dev, T, B)
        rank = []
        for lp, i in zip(lps, pick):
            z = D.ctc_scores(lp, pool) + 0.35 * size
            rank.append(1 / (1 + int((z > z[pool.index(texts[i])]).sum())))
        sc.append(np.mean(rank) + (0.02 if s == 1.1 else 0))      # 비슷하면 기본값
    return scales[int(np.argmax(sc))]


def _fit(net, params, pool, dev, T, B, L, steps, lr, seed, tick=lambda f: None):
    """pool: (앞단 특징, 문장). 뒤쪽 보정층과 자모 층만 고친다."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    lora = [p for k, p in params.items() if not k.startswith("ctc.")]
    opt = torch.optim.AdamW([{"params": lora, "lr": lr}, {"params": [params["ctc.weight"], params["ctc.bias"]], "lr": lr * 0.5}], weight_decay=0.01, foreach=False)
    ctc = nn.CTCLoss(blank=D.BLANK, zero_infinity=True)
    for st in range(1, steps + 1):
        for g, base in zip(opt.param_groups, (lr, lr * 0.5)):
            g["lr"] = base * min(1.0, st / 20) * (0.5 + 0.5 * math.cos(math.pi * st / steps))
        fs, ys = [], []
        for f, t in rng.choices(pool, k=B):
            f = f.clone()
            for _ in range(2):   # 몇 장을 가려 한 장면에만 기대지 않게 한다.
                w = rng.randint(0, max(1, len(f) // 10))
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
        opt.zero_grad()
        (0.5 * l1.to(dev) + 0.5 * l2).backward()
        nn.utils.clip_grad_norm_(list(params.values()), 5.0)
        opt.step()
        tick(st / steps)


@torch.inference_mode()
def _examine(net, judge, feats, geoms, spans, texts, idx, memory, dev, T) -> list[dict]:
    """학습에 쓰지 않은 녹화를 실제 판단과 똑같은 방법으로 채점한다."""
    rows = []
    for i in idx:
        h, m = _encode(net, [feats[i]], dev, T)
        n = len(feats[i])
        lp = net.ctc(h)[0, :n].float().cpu()
        att = judge.attend(net, h, m) if dev.type != "cpu" else None
        mem = memory.match(geoms[i]) if memory else {}
        rows.append({"text": texts[i], "parts": judge.parts(h[:, :n].float().cpu(), lp, att, mem, spans[i]), "command": texts[i] in judge.cmd.known,
                     "practiced": bool(memory) and texts[i] in memory.texts, "fit": judge._fit(lp, texts[i])})
    return rows


def _scores(q, w) -> np.ndarray:
    """자유 문장을 받지 않을 때는 등록된 지시끼리만 겨룬다."""
    t = q["parts"].total(w)
    return t if w.free else np.where(q["parts"].known > 0, t, -1e9)


def _prob(q, w) -> np.ndarray:
    t = _scores(q, w)
    p = np.exp((t - t.max()) / w.temp)
    return p / p.sum()


def _measure(rows, w) -> dict:
    def one(rs):
        if not rs:
            return None
        r = []
        for q in rs:
            t = _scores(q, w)
            ix = q["parts"].texts.index(q["text"]) if q["text"] in q["parts"].texts else None
            r.append(99 if ix is None else 1 + int((t > t[ix]).sum()))
        r = np.array(r)
        return {"n": len(r), "top1": float((r == 1).mean()), "top3": float((r <= 3).mean()), "mrr": float((1 / r).mean())}
    c = [q for q in rows if q["command"]]
    return {"command": one(c), "practiced": one([q for q in c if q["practiced"]]), "unseen": one([q for q in c if not q["practiced"]]),
            "free": one([q for q in rows if not q["command"]])}


def tune(rows, w) -> dict:
    """확신의 눈금과, 묻지 않고 보내도 되는 기준을 정한다. rows 는 모두 학습에 쓰지 않은 녹화의 결과.

    목록에 없는 말(자유 문장)도 섞어 잰다. 그런 말을 지시로 착각하지 않는 선이어야 하기 때문이다.
    """
    from dataclasses import replace

    free = _measure(rows, replace(w, free=True))["free"]
    w = replace(w, free=bool(free and free["n"] >= 10 and free["top1"] >= 0.5))
    mine = [q for q in rows if q["command"] or w.free]

    def cost(x):
        c = 0.0
        for q in mine:
            p = _prob(q, x)
            c -= math.log(max(1e-3, p[q["parts"].texts.index(q["text"])] if q["text"] in q["parts"].texts else 0.0))
        return c / max(1, len(mine))

    mems = (0.75, 1.5, 2.5, 4.0) if sum(q["practiced"] for q in rows) >= 8 else (w.memory,)
    grid = [replace(w, memory=m, temp=t) for m in mems for t in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)]
    best = min(grid, key=cost)
    out = {"memory": best.memory, "temp": best.temp, "free": w.free, "auto": 1.01, "coverage": 0.0,
           "fit": round(float(np.percentile([q["fit"] for q in rows], 5)) - 0.5, 3)}
    done = []
    for q in rows:
        p = _prob(q, best)
        k = int(np.argmax(p))
        done.append((float(p[k]), q["parts"].texts[k] == q["text"]))
    for th in np.arange(0.5, 1.0, 0.02):
        hit = [ok for p, ok in done if p >= th]
        if len(hit) >= 20 and np.mean(hit) >= 0.95:      # 스무 번 넘게 재서 95% 이상 맞을 때만 켠다.
            out["auto"], out["coverage"] = round(float(th), 2), len(hit) / len(done)
            break
    return out


def train(items, net, out: Path, judge, steps=120, lr=3e-4, variants=6, frames=768, k=4, seed=0, progress=lambda f, s: None) -> dict:
    """items: (문장, 토막, 입 둘레 값). judge: 지금 쓰는 Engine(후보 모으기와 채점을 맡는다).

    k 조로 나눠 모든 녹화를 '학습에 쓰지 않은 채' 한 번씩 시험하고, 끝으로 전부를 써서 다시 익힌다.
    """
    from dataclasses import replace
    from .engine import VERSION, Weights
    from .memory import Memory
    dev = next(net.parameters()).device
    rng = random.Random(seed)
    if len(items) < 16:
        raise ValueError("연습 녹화가 부족합니다")
    texts, geoms, spans = [H.clean(t) for t, _, _ in items], [g for _, _, g in items], [len(c) for _, c, _ in items]
    net.eval()
    pace = pace_of([(t, c) for t, c, _ in items])
    clips = [stretch(c, 1 / pace) for _, c, _ in items]
    # GPU 는 처음 보는 크기마다 준비에 10초 넘게 쓴다. 그래서 길이·묶음·글자 수를 처음부터 끝까지 하나로 고정한다.
    T = _size(math.ceil(max(map(len, clips)) * STRETCH))
    B = max(2, frames // T)
    L = math.ceil((max(len(H.encode(t)) for t in texts) + 1) / 16) * 16
    progress(0.01, "입 둘레 맞추는 중")
    scale = best_scale(net, clips, texts, dev, T, B)
    plain = _front(net, [recrop(c, scale) for c in clips], dev, T=T)
    more = []
    for v in range(variants):
        more.append(_front(net, [_augment(c, scale, rng) for c in clips], dev, lambda f, v=v: progress(0.06 + 0.16 * (v + f) / variants, "영상 읽는 중"), T=T))
    pool = lambda ix: [(fs[i], texts[i]) for fs in (plain, *more) for i in ix]

    params = wrap(net)
    init = snapshot(params)
    slope, start = np.polyfit([len(t.replace(" ", "")) for t in texts], spans, 1)      # 이 사람이 말하는 길이
    beat = {"beat": 2.0, "beat0": round(float(start), 1), "beat1": round(float(slope), 2)} if start > 0 and slope > 1 else {}
    base = replace(Weights(), scale=scale, pace=pace, **beat)
    where, rows, first = folds(texts, k, seed), [], []
    total, step = (k + 1.25) * steps, [0.0]

    def tick(scope, name):
        return lambda f: progress(0.24 + 0.74 * (step[0] + f * scope) / total, name)

    for j in range(k):
        te, tr = [i for i, x in enumerate(where) if x == j], [i for i, x in enumerate(where) if x != j]
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(init[n].to(p))
        mem = Memory([(texts[i], geoms[i]) for i in tr])
        first += _examine(net, judge, plain, geoms, spans, texts, te, None, dev, T)
        _fit(net, params, pool(tr), dev, T, B, L, steps, lr, seed + j, tick(steps, f"시험하며 익히는 중 {j + 1}/{k}"))
        step[0] += steps
        rows += _examine(net, judge, plain, geoms, spans, texts, te, mem, dev, T)
    w = tune(rows, base)
    before, after = _measure(first, base), _measure(rows, replace(base, memory=w["memory"], temp=w["temp"], free=w["free"]))
    good = bool(not after["command"] or after["command"]["mrr"] >= before["command"]["mrr"])
    rep = {"version": VERSION, "clips": len(items), "scale": scale, "pace": pace, "before": before, "after": after, "adopted": good, **{x: w[x] for x in ("free", "auto", "coverage")}}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if good:
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(init[n].to(p))
        _fit(net, params, pool(range(len(items))), dev, T, B, L, int(steps * 1.25), lr, seed, tick(steps * 1.25, "모두 모아 익히는 중"))
        torch.save(snapshot(params), out / "adapter.pt")
        (out / "weights.json").write_text(json.dumps({"version": VERSION, "scale": scale, "pace": pace, **beat, **{x: w[x] for x in ("memory", "temp", "free", "auto", "fit")}}), "utf-8")
        (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), "utf-8")
    progress(1.0, "끝")
    return rep
