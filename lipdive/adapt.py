"""연습 녹화로 모델을 한 사람의 입모양에 맞춘다.

영상 앞단은 마지막 묶음만 조금 고치고, 뒤쪽 층에는 작은 보정층(LoRA)만 붙여 학습한다. 녹화 몇 분으로도 과하게 외우지 않게 하기 위해서다.
한 녹화를 크기·빠르기·밝기·흐림을 바꿔 여러 벌로 늘려 쓴다.
효과는 학습에 쓰지 않은 녹화로만 잰다. 절반의 문장은 아예 한 번도 배우지 않은 채 시험해, 처음 하는 말에도 통하는지 본다.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import decode as D
from . import hangul as H
from . import vsr
from .store import recrop, speak, spoken, stretch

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
    for n, p in _plain(net):
        out[n] = p.requires_grad_(True)
    return out


def _plain(net):
    """보정층 없이 값을 바로 고치는 층: 자모 층, 영상 앞단의 마지막 묶음, 그 뒤의 이음 층"""
    for name, m in (("ctc", net.decoder.ctcdecoder.fc), ("front", net.encoder.front.conv5), ("proj", net.encoder.projection)):
        for n, p in m.named_parameters():
            yield f"{name}.{n}", p


def snapshot(params) -> dict[str, torch.Tensor]:
    return {k: v.detach().float().cpu().clone() for k, v in params.items()}


def apply_adapter(net, state: dict[str, torch.Tensor]):
    """보정값을 원래 층에 더해 넣는다. 실행 속도는 처음과 같다."""
    with torch.no_grad():
        for n, m in _targets(net):
            w = m.linear.weight
            w += (state[n + ".B"] @ state[n + ".A"] * (ALPHA / RANK)).to(w)
        for n, p in _plain(net):
            p.copy_(state[n].to(p))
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
    """녹화마다 어느 조에서 시험할지.

    문장의 절반은 모든 녹화를 한 조에 모아 '한 번도 배우지 않은 말'로 시험하고, 나머지는 흩어 '연습한 말'로 시험한다.
    """
    groups: dict[str, list[int]] = {}
    for i, t in enumerate(texts):
        groups.setdefault(t, []).append(i)
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    out, size = [0] * len(texts), [0] * k
    for n, t in enumerate(names):
        new = size.index(min(size))
        for m, i in enumerate(groups[t]):
            j = new if n % 2 == 0 else (new + m) % k
            out[i] = j
            size[j] += 1
    return out


def _augment(clip, scale, rng):
    c = recrop(stretch(clip, rng.uniform(0.85, STRETCH)), scale * rng.uniform(0.87, 1.13), rng.uniform(-.05, .05), rng.uniform(-.05, .05),
               rng.uniform(-5, 5), rng.random() < 0.5)
    g, b = rng.uniform(0.8, 1.25), rng.uniform(-14, 14)
    c = (c / 255.0) ** g * 255 + b
    s = rng.random()
    if s < 0.3:                                   # 초점이 흐린 화면
        k = rng.choice((3, 5))
        c = np.stack([cv2.GaussianBlur(x, (k, k), 0) for x in c])
    elif s < 0.6:                                 # 어두운 곳의 자글거림
        c = c + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 8), c.shape)
    if rng.random() < 0.5:                        # 한쪽에서 드는 빛
        light = np.linspace(-1, 1, c.shape[1]) * rng.uniform(-25, 25)
        c = c + (light[None, :, None, None] if rng.random() < 0.5 else light[None, None, :, None])
    return np.clip(c, 0, 255).astype(np.uint8)


SIZES = (64, 96, 128, 192, 256, 384)   # 길이 종류를 고정한다. 새 크기마다 GPU 가 준비를 다시 하기 때문이다.


def _size(n: int) -> int:
    return next((s for s in SIZES if n <= s), math.ceil(n / 64) * 64)


@torch.inference_mode()
def _front(net, clips, dev, tick=lambda f: None, T=0):
    """영상 앞단의 앞부분은 학습 중에 변하지 않으므로 한 번만 계산한다. 토막마다 (T, 256, 6, 6)."""
    T = max([T, *(_size(len(c)) for c in clips)]) if T else 0
    out = []
    for n, c in enumerate(clips):
        x = F.pad(vsr.normalize(c), (0, 0, 0, 0, 0, (T or _size(len(c))) - len(c)))[None]
        out.append(net.encoder.front.low(x.to(dev))[0, : len(c)].half().cpu().clone())
        tick((n + 1) / len(clips))
    return out


def _batch(fs, dev, T=0):
    T = T or _size(max(map(len, fs)))
    x = torch.stack([torch.cat([f, f.new_zeros(T - len(f), *f.shape[1:])]) for f in fs]).to(dev).float()
    mask = torch.arange(T)[None] >= torch.tensor([len(f) for f in fs])[:, None]
    return x, mask.to(dev)


def _encode(net, fs, dev, T=0):
    x, m = _batch(fs, dev, T)
    return net.medium(net.encoder.back(net.encoder.projection(net.encoder.front.high(x)), m)), m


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
    """pool: (앞단 특징, 문장). wrap 이 고른 층만 고친다."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    part = lambda *names: [p for k, p in params.items() if k.split(".")[0] in names]
    plain = part("ctc", "front", "proj")
    rates = [(lr, [p for p in params.values() if not any(p is q for q in plain)]), (lr / 2, part("ctc")), (lr / 3, part("front", "proj"))]
    opt = torch.optim.AdamW([{"params": p, "lr": r} for r, p in rates], weight_decay=0.01, foreach=False)
    ctc = nn.CTCLoss(blank=D.BLANK, zero_infinity=True)
    for st in range(1, steps + 1):
        for g, (base, _) in zip(opt.param_groups, rates):
            g["lr"] = base * min(1.0, st / 20) * (0.5 + 0.5 * math.cos(math.pi * st / steps))
        fs, ys = [], []
        while len(fs) < B:
            f, t = rng.choice(pool)
            if len(f) > T or len(H.encode(t)) >= L:
                continue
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
def _look(net, feats, dev, T):
    """녹화마다의 특징과 자모 확률"""
    out = []
    for f in feats:
        h, m = _encode(net, [f], dev, T)
        out.append((h, m, net.ctc(h)[0, : len(f)].float().cpu()))
    return out


def _blind(seen) -> torch.Tensor:
    """이 사람 입모양의 평균 특징. 무슨 말인지 알 수 없는 상태를 뜻한다."""
    return torch.cat([h[0, : len(lp)].float().cpu() for h, _, lp in seen]).mean(0)


def _examine(eyes, w, seen, geoms, spans, texts, idx, memory, taught) -> list[dict]:
    """학습에 쓰지 않은 녹화를 실제 판단과 똑같은 방법으로 채점한다. seen: idx 순서의 특징, taught: 이번에 배운 문장들"""
    g, rows = eyes.engine.grammar, []
    for i, (h, m, lp) in zip(idx, seen):
        mem = memory.match(geoms[i]) if memory else {}
        rows.append({"target": texts[i], "text": g.plain(texts[i]), "parts": eyes.judge(h, m, lp, mem, spans[i], w), "command": g.accepts(texts[i]) > 0,
                     "practiced": texts[i] in taught, "fit": eyes.engine._fit(lp, texts[i])})
    return rows


def _place(q, w) -> int:
    """정답이 몇 번째 후보인지"""
    return next((n for n, (name, _, _) in enumerate(q["parts"].order(w), 1) if name == q["text"]), 999)


def _measure(rows, w) -> dict:
    def one(rs):
        if not rs:
            return None
        r = np.array([_place(q, w) for q in rs])
        return {"n": len(r), "top1": float((r == 1).mean()), "top3": float((r <= 3).mean()), "mrr": float((1 / r).mean())}
    c = [q for q in rows if q["command"]]
    return {"command": one(c), "practiced": one([q for q in c if q["practiced"]]), "unseen": one([q for q in c if not q["practiced"]])}


def review(rows, w, limit=12):
    """한 번이라도 틀린 지시를 고른다. 세 후보 안에도 없던 문장을 먼저 연습한다."""
    errors = {}
    for q in rows:
        if q["command"]:
            rank = _place(q, w)
            if rank > 1:
                t = q["target"]
                errors[t] = errors.get(t, 0) + min(rank - 1, 3)
    return sorted(errors, key=lambda t: (-errors[t], t))[:limit]


def tune(rows, w) -> dict:
    """확신의 눈금과, 묻지 않고 보내도 되는 기준을 정한다. rows 는 모두 학습에 쓰지 않은 녹화의 결과.

    지시가 아닌 말도 섞어 잰다. 그런 말을 지시로 착각하지 않는 선이어야 하기 때문이다.
    """
    from dataclasses import replace

    mine = [q for q in rows if q["command"]]

    def cost(x):
        return -sum(math.log(max(1e-3, next((p for n, _, p in q["parts"].order(x) if n == q["text"]), 0.0))) for q in mine) / max(1, len(mine))

    mems = (0.75, 1.5, 2.5, 4.0) if sum(q["practiced"] for q in rows) >= 8 else (w.memory,)
    best = min((replace(w, memory=m, temp=t) for m in mems for t in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)), key=cost)
    out = {"memory": best.memory, "temp": best.temp, "auto": 1.01, "coverage": 0.0, "fit": round(float(np.percentile([q["fit"] for q in rows], 5)) - 0.5, 3)}
    done = []
    for q in rows:
        name, _, p = q["parts"].order(best)[0]
        done.append((p, q["command"] and name == q["text"]))
    for th in np.arange(0.5, 1.0, 0.02):
        hit = [ok for p, ok in done if p >= th]
        if len(hit) >= 20 and np.mean(hit) >= 0.95:      # 스무 번 넘게 재서 95% 이상 맞을 때만 켠다.
            out["auto"], out["coverage"] = round(float(th), 2), len(hit) / len(done)
            break
    return out


def train(items, net, out: Path, judge, steps=120, lr=3e-4, frames=768, k=4, seed=0, progress=lambda f, s: None) -> dict:
    """items: (문장, 토막, 입 둘레 값). judge: 지금 쓰는 Engine(후보 모으기와 채점을 맡는다).

    k 조로 나눠 모든 녹화를 '학습에 쓰지 않은 채' 한 번씩 시험하고, 끝으로 전부를 써서 다시 익힌다.
    """
    from dataclasses import replace
    from .engine import VERSION, Eyes, Weights
    from .memory import Memory
    dev = next(net.parameters()).device
    rng = random.Random(seed)
    if len(items) < 16:
        raise ValueError("연습 녹화가 부족합니다")
    texts, geoms, spans = [H.clean(t) for t, _, _ in items], [g for _, _, g in items], [float(np.diff(spoken(g, len(c)))[0]) for _, c, g in items]
    if len(set(texts)) < k:
        raise ValueError(f"서로 다른 문장을 {k}개 이상 연습해 주세요")
    judge.grammar.show(())   # 직전에 보던 창의 이름이 시험에 끼어들지 않도록 한다.
    torch.manual_seed(seed)
    net.eval()
    clips = [speak(c, g) for _, c, g in items]
    # GPU 는 처음 보는 크기마다 준비에 10초 넘게 쓴다. 그래서 길이·묶음·글자 수를 처음부터 끝까지 하나로 고정한다.
    T = _size(math.ceil(max(map(len, clips)) * STRETCH))
    B = max(2, frames // T)
    L = max(48, math.ceil((max(len(H.encode(t)) for t in texts) + 1) / 16) * 16)
    progress(0.01, "입 둘레 맞추는 중")
    scale = best_scale(net, clips, texts, dev, T, B)
    plain = _front(net, [recrop(c, scale) for c in clips], dev, T=T)
    # 변형을 많이 둘수록 외우지 않는다. 녹화가 많으면 메모리에 맞춰 줄인다(특징 1.4GB 안팎).
    variants = int(np.clip(75000 / max(1, sum(map(len, clips))), 3, 12))
    more = []
    for v in range(variants):
        more.append(_front(net, [_augment(c, scale, rng) for c in clips], dev, lambda f, v=v: progress(0.04 + 0.12 * (v + f) / variants, "영상 읽는 중"), T=T))

    baseline = Eyes(judge, net)
    params = wrap(net)
    init = snapshot(params)
    slope, start = np.polyfit([len(t.replace(" ", "")) for t in texts], spans, 1)      # 이 사람이 말하는 길이
    beat = {"beat": 0.8, "beat0": round(float(start), 1), "beat1": round(float(slope), 2)} if start > 0 and slope > 1 else {}
    base = replace(Weights(), habit=judge.w.habit, natural=judge.w.natural, scale=scale, **beat)
    where, rows, first = folds(texts, k, seed), [], []
    total, at = (k + 1) * (steps + 40), [0.0]

    def tick(scope, name):
        return lambda f: progress(0.16 + 0.83 * (at[0] + f * scope) / total, name)

    def learn(tr, seed, name):
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(init[n].to(p))
        _fit(net, params, [(fs[i], texts[i]) for fs in (plain, *more) for i in tr], dev, T, B, L, steps, lr, seed, tick(steps, name))
        at[0] += steps

    for j in range(k):
        te, tr = [i for i, x in enumerate(where) if x == j], [i for i, x in enumerate(where) if x != j]
        name = f"시험하며 익히는 중 {j + 1}/{k}"
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(init[n].to(p))
        mine = [plain[i] for i in te]
        seen = _look(net, mine, dev, T)
        first += _examine(baseline, base, seen, geoms, spans, texts, te, None, {texts[i] for i in tr})
        learn(tr, seed + j, name)
        blind = _blind(_look(net, [plain[i] for i in tr], dev, T))
        rows += _examine(Eyes(judge, net, blind), base, _look(net, mine, dev, T), geoms, spans, texts, te, Memory([(texts[i], geoms[i]) for i in tr]), {texts[i] for i in tr})
        at[0] += 40
    w = tune(rows, base)
    calibrated = replace(base, memory=w["memory"], temp=w["temp"])
    before, after = _measure(first, base), _measure(rows, calibrated)
    good = bool(after["command"] and after["command"]["mrr"] >= before["command"]["mrr"])
    rep = {"version": VERSION, "clips": len(items), "scale": scale, "before": before, "after": after, "adopted": good, "review": review(rows, calibrated), **{x: w[x] for x in ("auto", "coverage")}}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if good:
        learn(range(len(items)), seed, "모두 모아 익히는 중")
        torch.save({**snapshot(params), "blind": _blind(_look(net, plain, dev, T))}, out / "adapter.pt")
        (out / "weights.json").write_text(json.dumps({"version": VERSION, "commands": judge.cmd.texts, "scale": scale, **beat, **{x: w[x] for x in ("memory", "temp", "auto", "fit")}}), "utf-8")
        (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), "utf-8")
    progress(1.0, "끝")
    return rep
