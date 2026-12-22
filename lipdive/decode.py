"""자모 확률을 문장 후보로 바꾼다.

두 갈래로 후보를 모은다.
  1) 열린 해독: 자모를 자유롭게 이어 문장을 만든다.
  2) 후보 채점: 자주 쓰는 지시문을 입모양과 직접 맞춰 본다. 열린 해독이 흔들려도 잘 버틴다.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from . import hangul as H

BLANK = 0
NEG = -1e30


def _lse(a, b):
    m = max(a, b)
    return m if m < -1e20 else m + math.log1p(math.exp(-abs(a - b)))


def greedy(logp: np.ndarray) -> str:
    ids = logp.argmax(1)
    return H.decode([int(i) for n, i in enumerate(ids) if i != BLANK and (n == 0 or i != ids[n - 1])])


def _allowed(prev: int | None) -> np.ndarray:
    """앞 자모 뒤에 올 수 있는 자모. 한글 글자 짜임(초성→중성→종성)을 지킨다."""
    ok = np.zeros(H.VOCAB, bool)
    if prev is None or prev == H.SPACE:
        ok[H.CHO0:H.JUNG0] = True
    elif prev < H.JUNG0:
        ok[H.JUNG0:H.JONG0] = True
    elif prev < H.JONG0:
        ok[H.CHO0:H.JUNG0] = ok[H.JONG0:H.VOCAB] = True
        ok[H.SPACE] = True
    else:
        ok[H.CHO0:H.JUNG0] = True
        ok[H.SPACE] = True
    return ok


_ALLOW = {p: _allowed(p) for p in [None, *range(4, H.VOCAB)]}


def beam(logp: np.ndarray, width: int = 24, top: int = 14, bonus: float = 0.35) -> list[tuple[str, float]]:
    """한글 짜임을 지키는 CTC 앞머리 탐색. (문장, CTC 로그 확률) 목록."""
    beams: dict[tuple, tuple[float, float]] = {(): (0.0, NEG)}
    for f in logp:
        cand = [int(i) for i in np.argpartition(-f, top)[:top] if i >= H.SPACE]
        new: dict[tuple, list[float]] = {}

        def add(k, b, nb):
            e = new.setdefault(k, [NEG, NEG])
            if b > NEG:
                e[0] = _lse(e[0], b)
            if nb > NEG:
                e[1] = _lse(e[1], nb)

        for pre, (pb, pn) in beams.items():
            tot = _lse(pb, pn)
            last = pre[-1] if pre else None
            add(pre, tot + f[BLANK], NEG)
            if last is not None:
                add(pre, NEG, pn + f[last])
            ok = _ALLOW[last]
            for c in cand:
                if c == last:
                    if ok[c]:
                        add(pre + (c,), NEG, pb + f[c])
                elif ok[c]:
                    add(pre + (c,), NEG, tot + f[c])
        beams = dict(sorted(((k, (v[0], v[1])) for k, v in new.items()),
                            key=lambda kv: -(_lse(*kv[1]) + bonus * len(kv[0])))[:width])
    out: dict[str, float] = {}
    for k, v in beams.items():
        s = H.decode(k)
        if s:
            out[s] = _lse(out.get(s, NEG), _lse(*v))
    return sorted(out.items(), key=lambda x: -x[1])


def ctc_scores(logp: torch.Tensor, texts: list[str]) -> np.ndarray:
    """문장마다 이 입모양에서 나올 로그 확률. 여러 문장을 한꺼번에 계산한다."""
    if not texts:
        return np.zeros(0)
    logp = logp.detach().float().cpu()
    seqs = [H.encode(t) for t in texts]
    n = max(map(len, seqs))
    B, T = len(seqs), logp.size(0)
    lab = torch.full((B, 2 * n + 1), BLANK)
    for b, s in enumerate(seqs):
        lab[b, 1:2 * len(s):2] = torch.tensor(s)
    skip = torch.zeros(B, 2 * n + 1, dtype=torch.bool)
    skip[:, 3::2] = lab[:, 3::2] != lab[:, 1:-2:2]
    a = torch.full((B, 2 * n + 1), NEG)
    a[:, 0], a[:, 1] = logp[0, BLANK], logp[0, lab[:, 1]]
    lo = torch.full((B, 1), NEG)
    for t in range(1, T):
        s1 = torch.cat([lo, a[:, :-1]], 1)
        s2 = torch.cat([lo, lo, a[:, :-2]], 1).masked_fill(~skip, NEG)
        a = torch.logsumexp(torch.stack([a, s1, s2]), 0) + logp[t][lab]
    end = torch.tensor([2 * len(s) for s in seqs])
    r = torch.arange(B)
    return torch.logaddexp(a[r, end], a[r, (end - 1).clamp(min=0)]).numpy()


class Speech:
    """주의집중 해독기. 말의 흐름을 안다. 한 자모씩 이어 갈 때 앞 계산을 다시 쓰므로 CPU 로도 빠르다."""

    def __init__(self, net):
        import copy
        self.emb = copy.deepcopy(net.embedder).cpu().eval()
        self.dec = copy.deepcopy(net.decoder.attdecoder).cpu().eval()
        self.layers = self.dec.decoder.layers
        self.h = self.layers[0].self_attn.num_heads

    def _split(self, x):
        return x.view(x.size(0), x.size(1), self.h, -1).transpose(1, 2)

    def _proj(self, m, x, which):
        d = m.embed_dim
        return self._split(F.linear(x, m.in_proj_weight[which * d:(which + 1) * d], m.in_proj_bias[which * d:(which + 1) * d]))

    def _join(self, m, q, k, v, mask=None):
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return m.out_proj(y.transpose(1, 2).flatten(2))

    @torch.inference_mode()
    def begin(self, feat: torch.Tensor):
        """feat: (1, T, D) CPU"""
        self.mem = [(self._proj(l.multihead_attn, feat, 1), self._proj(l.multihead_attn, feat, 2)) for l in self.layers]
        self.past = [None] * len(self.layers)

    @torch.inference_mode()
    def step(self, tokens: list[int], parents: list[int] | None) -> np.ndarray:
        x = self.emb.weight.t()[torch.tensor(tokens)][:, None] + self.emb.bias
        ix = None if parents is None else torch.tensor(parents)
        for n, l in enumerate(self.layers):
            k, v = self._proj(l.self_attn, x, 1), self._proj(l.self_attn, x, 2)
            if self.past[n] is not None:
                k, v = torch.cat([self.past[n][0][ix], k], 2), torch.cat([self.past[n][1][ix], v], 2)
            self.past[n] = (k, v)
            x = l.norm1(x + self._join(l.self_attn, self._proj(l.self_attn, x, 0), k, v))
            mk, mv = self.mem[n]
            b = x.size(0)
            x = l.norm2(x + self._join(l.multihead_attn, self._proj(l.multihead_attn, x, 0), mk.expand(b, -1, -1, -1), mv.expand(b, -1, -1, -1)))
            x = l.norm3(x + l.linear2(F.relu(l.linear1(x))))
        return F.log_softmax(self.dec.fc(x[:, 0]), -1).numpy()

    @torch.inference_mode()
    def score(self, feat: torch.Tensor, texts: list[str]) -> np.ndarray:
        """문장마다의 로그 확률."""
        if not texts:
            return np.zeros(0)
        seqs = [H.encode(t) for t in texts]
        n = max(map(len, seqs)) + 1
        inp, tgt = torch.zeros(len(seqs), n, dtype=torch.long), torch.zeros(len(seqs), n, dtype=torch.long)
        for b, s in enumerate(seqs):
            inp[b, : len(s) + 1] = torch.tensor([H.SOS, *s])
            tgt[b, : len(s) + 1] = torch.tensor([*s, H.EOS])
        x = self.emb.weight.t()[inp] + self.emb.bias
        causal = torch.ones(n, n, dtype=torch.bool).tril()
        for l in self.layers:
            q, k, v = (self._proj(l.self_attn, x, i) for i in range(3))
            x = l.norm1(x + self._join(l.self_attn, q, k, v, causal))
            mk, mv = self._proj(l.multihead_attn, feat, 1), self._proj(l.multihead_attn, feat, 2)
            b = x.size(0)
            x = l.norm2(x + self._join(l.multihead_attn, self._proj(l.multihead_attn, x, 0), mk.expand(b, -1, -1, -1), mv.expand(b, -1, -1, -1)))
            x = l.norm3(x + l.linear2(F.relu(l.linear1(x))))
        lp = F.log_softmax(self.dec.fc(x), -1)
        return lp.gather(2, tgt[..., None])[..., 0].masked_fill(tgt == 0, 0).sum(1).numpy()


def joint(speech: Speech, feat: torch.Tensor, lp: np.ndarray, width=8, wc=0.25, top=8, maxlen=80, stop=None) -> list[tuple[str, float]]:
    """입모양의 순서(CTC)와 말의 흐름(주의집중)을 함께 보는 문장 탐색. stop() 이 참이면 그 자리에서 멈춘다."""
    T, blank = lp.shape[0], lp[:, BLANK]
    speech.begin(feat)
    ids: list[tuple] = [()]
    sa = np.zeros(1)
    rn, rb = np.full((1, T), NEG), np.cumsum(blank)[None]
    parents, done = None, {}
    for step in range(min(maxlen, T)):
        al = speech.step([h[-1] if h else H.SOS for h in ids], parents)
        tot = np.logaddexp(rn, rb)
        if step:
            for b, h in enumerate(ids):
                done[h] = wc * tot[b, -1] + (1 - wc) * (sa[b] + al[b, H.EOS])
        hs, cs = [], []
        for b, h in enumerate(ids):
            c = np.where(_ALLOW[h[-1] if h else None])[0]
            c = c[np.argpartition(-al[b, c], min(top, len(c) - 1))[:top]]
            hs += [b] * len(c)
            cs += c.tolist()
        hs, cs = np.array(hs), np.array(cs)
        last = np.array([h[-1] if h else -1 for h in ids])
        phi = np.where((cs == last[hs])[:, None], rb[hs], tot[hs])
        em = lp[:, cs].T
        pn, pb = np.full((len(cs), T), NEG), np.full((len(cs), T), NEG)
        if step == 0:
            pn[:, 0] = em[:, 0]
        psi = pn[:, 0].copy()
        for t in range(1, T):
            pn[:, t] = np.logaddexp(pn[:, t - 1], phi[:, t - 1]) + em[:, t]
            pb[:, t] = np.logaddexp(pb[:, t - 1], pn[:, t - 1]) + blank[t]
            psi = np.logaddexp(psi, phi[:, t - 1] + em[:, t])
        nsa = sa[hs] + al[hs, cs]
        total = wc * psi + (1 - wc) * nsa
        o = np.argsort(-total)[:width]
        ids = [ids[hs[i]] + (int(cs[i]),) for i in o]
        sa, rn, rb, parents = nsa[o], pn[o], pb[o], hs[o].tolist()
        if done and max(done.values()) > total[o[0]] + 1.0:
            break
        if stop and stop():
            break
    out: dict[str, float] = {}
    for h, v in done.items():
        t = H.decode(h)
        if t:
            out[t] = max(out.get(t, NEG), float(v))
    return sorted(out.items(), key=lambda x: -x[1])


class Walker:
    """지시의 짜임(Grammar)을 따라가며 입모양에 맞는 문장을 찾는다.

    해독기는 입모양이 흐릿하면 평소 버릇대로 말을 지어낸다. 그래서 아무것도 보여 주지 않았을 때의 점수를 함께 재서
    그만큼 덜어 낸다. 크기를 늘 같게 두어 GPU 가 한 번만 준비하게 한다.
    """

    LONG = 56
    ENOUGH = 8.0    # 다 찾은 문장이 남은 길보다 이만큼 앞서면 그만 찾는다.

    def __init__(self, net, width: int = 48):
        self.net, self.width = net, width
        self.dec = net.decoder.attdecoder
        self.layers = self.dec.decoder.layers
        self.heads = self.layers[0].self_attn.num_heads
        self.dev = next(self.dec.parameters()).device

    @torch.inference_mode()
    def begin(self, h: torch.Tensor, mask: torch.Tensor, blind: torch.Tensor):
        """h: (1, T, D), mask: (1, T) 참이면 빈자리, blind: (D,) 아무것도 보여 주지 않을 때 넣는 특징"""
        W, T, d, H_ = self.width, h.size(1), h.size(2), self.heads
        two = torch.cat([h, blind.to(h)[None, None].expand(1, T, d)])
        self.seen = (~mask).expand(2, -1)[:, None, None]
        self.mem = []
        for l in self.layers:
            m = l.multihead_attn
            k, v = F.linear(two, m.in_proj_weight[d:], m.in_proj_bias[d:]).view(2, T, 2, H_, -1).permute(2, 0, 3, 1, 4)
            self.mem.append((k, v))
        self.past = torch.zeros((len(self.layers), 2, 2 * W, H_, self.LONG, d // H_), device=self.dev, dtype=h.dtype)
        self.ok = torch.ones(self.LONG, self.LONG, dtype=torch.bool, device=self.dev).tril()
        self.at = 0

    @torch.inference_mode()
    def step(self, tokens: np.ndarray, parents: np.ndarray) -> np.ndarray:
        """(2, W, 72): 입모양을 보고 잰 점수와 보지 않고 잰 점수. 작은 연산을 묶어 GPU 를 부르는 횟수를 줄였다."""
        W, t, H_ = self.width, self.at, self.heads
        ids = torch.from_numpy(np.stack([np.r_[tokens, tokens], np.r_[parents, parents + W]]).astype(np.int64)).to(self.dev)
        if t:
            self.past[..., :t, :] = self.past[..., :t, :].index_select(2, ids[1])
        x = F.embedding(ids[0], self.net.embedder.weight.t()) + self.net.embedder.bias
        d, ok = x.size(1), self.ok[t: t + 1]
        for n, l in enumerate(self.layers):
            a, c = l.self_attn, l.multihead_attn
            qkv = F.linear(x, a.in_proj_weight, a.in_proj_bias).view(2 * W, 3, H_, -1)
            own = self.past[n]
            own[:, :, :, t] = qkv[:, 1:].transpose(0, 1)
            y = F.scaled_dot_product_attention(qkv[:, 0, :, None], own[0], own[1], attn_mask=ok)
            x = l.norm1(x + a.out_proj(y.flatten(1)))
            q = F.linear(x, c.in_proj_weight[:d], c.in_proj_bias[:d]).view(2, W, H_, -1).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, *self.mem[n], attn_mask=self.seen)
            x = l.norm2(x + c.out_proj(y.transpose(1, 2).reshape(2 * W, d)))
            x = l.norm3(x + l.linear2(F.relu(l.linear1(x))))
        self.at += 1
        return F.log_softmax(self.dec.fc(x).float(), -1).view(2, W, -1).cpu().numpy()

    @torch.inference_mode()
    def search(self, h, mask, blind, grammar, habit: float = 0.6, loose: float = 3.0, longest: int = 50, stop=None) -> list[tuple[str, float, float, int]]:
        """(문장, 보고 잰 점수, 보지 않고 잰 점수, 짜임을 벗어난 낱말 수) 목록. loose: 벗어난 낱말 하나에 빼는 점수"""
        W = self.width
        self.begin(h, mask, blind)
        best = -np.inf
        state, sa, sb, sc, hyp = [grammar.start], np.zeros(1), np.zeros(1), np.zeros(1), [()]
        tok, par, done = np.full(W, H.SOS), np.zeros(W, int), []
        for step in range(min(longest, self.LONG)):
            al, bl = self.step(tok, par)
            new = [(hyp[b], sa[b] + al[b, H.EOS], sb[b] + bl[b, H.EOS], int(sc[b])) for b, s in enumerate(state) if grammar.ends(s)]
            done += new
            best = max([best, *(a - habit * b - loose * c for _, a, b, c in new)])
            kids = [grammar.follow(s) for s in state]
            hs = np.repeat(np.arange(len(state)), [len(k[0]) for k in kids])
            if not len(hs):
                break
            cs, ns = np.concatenate([k[0] for k in kids]), np.concatenate([k[1] for k in kids])
            a, b = sa[hs] + al[hs, cs], sb[hs] + bl[hs, cs]
            was, now = np.array([grammar.free(s) for s in state])[hs], np.array([grammar.free(s) for s in ns])
            c = sc[hs] + (now & (~was | (cs == H.SPACE)))          # 길을 벗어날 때와 그 뒤의 낱말마다 하나씩
            o = np.argsort(-(a - habit * b - loose * c))[:W]
            hyp, state, sa, sb, sc = [hyp[hs[i]] + (int(cs[i]),) for i in o], ns[o].tolist(), a[o], b[o], c[o]
            tok, par = np.full(W, H.EOS), np.zeros(W, int)
            tok[:len(o)], par[:len(o)] = cs[o], hs[o]
            if (stop and stop()) or best - (a[o[0]] - habit * b[o[0]] - loose * c[o[0]]) > self.ENOUGH:
                break
        return [(H.decode(x), float(p), float(q), k) for x, p, q, k in done]
