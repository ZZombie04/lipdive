"""입모양 한 토막 → 문장 후보와 처리 방법."""
from __future__ import annotations

import itertools
import json
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import decode as D
from . import hangul as H
from . import vsr
from .store import DATA, HOME, ROOT, Store, recrop

BASE = HOME / "models" / "olkavs" / "multiview_lip.pt"
PERSONAL = DATA / "personal"


def commands_file() -> Path:
    """사용자가 고친 지시문 목록이 있으면 그것을 쓴다."""
    mine = HOME / "commands.json"
    return mine if mine.exists() else ROOT / "commands.json"


class Commands:
    def __init__(self, path: Path | None = None):
        d = json.loads(Path(path or commands_file()).read_text("utf-8"))
        self.stop, self.practice, self.confirm = d["stop"], d["practice"], d["confirm_words"]
        texts = [*d["stop"], *d["fixed"]]
        for t in d["templates"]:
            names = [n for n in d["slots"] if "{" + n + "}" in t]
            for combo in itertools.product(*(d["slots"][n] for n in names)):
                s = t
                for n, v in zip(names, combo):
                    s = s.replace("{" + n + "}", v)
                texts.append(self._josa(s))
        self.texts = list(dict.fromkeys(H.clean(t) for t in texts))
        self.known = set(self.texts)

    @staticmethod
    def _josa(s: str) -> str:
        """크롬으로 / 유튜브로 / 메일로"""
        out = []
        for w in s.split(" "):
            if w.endswith("으로") and len(w) > 2 and (ord(w[-3]) - 0xAC00) % 28 in (0, 8):
                w = w[:-2] + "로"
            out.append(w)
        return " ".join(out)

    def risky(self, text: str) -> bool:
        s = text.replace(" ", "")
        return any(w.replace(" ", "") in s for w in self.confirm)

    def is_stop(self, text: str) -> bool:
        return text in self.stop

    def clashes(self, limit: float = 0.12) -> list[tuple[str, str]]:
        """입모양이 거의 같아 서로 헷갈리는 지시문 짝."""
        return [(a, b) for a, b in itertools.combinations(self.texts, 2) if H.distance(a, b) <= limit]


@dataclass
class Result:
    text: str = ""
    conf: float = 0.0
    action: str = "none"      # send | confirm | stop | none
    options: list[tuple[str, float]] = field(default_factory=list)
    raw: str = ""
    fit: float = -9.0         # 입모양 자체와 맞는 정도(자모 하나당). 0 에 가까울수록 잘 맞는다.
    whole: bool = False       # 말이 끝맺어졌는지. 끝맺은 지시는 기다리지 않고 보낸다.


@dataclass
class Weights:
    ctc: float = 0.5
    att: float = 0.5
    lm: float = 0.25
    length: float = 0.55      # 자모 하나마다 더하는 값(짧은 문장 쏠림 방지)
    command: float = 3.0      # 등록된 지시문에 주는 점수
    memory: float = 14.0      # 연습 녹화와 닮은 정도
    temp: float = 2.2
    auto: float = 1.01        # 이 확신 이상이면 묻지 않고 보낸다. 연습 전에는 1 을 넘겨 두어 늘 확인을 받는다.
    ask: float = 0.18         # 이보다 낮으면 보내지 않는다.
    fit: float = -99.0        # 입모양과 이만큼도 맞지 않으면 등록된 지시로 보지 않는다. 사람마다 달라 연습 뒤에 정한다.
    scale: float = 1.1        # 입 둘레를 자르는 배율


def seq_embed(feat: torch.Tensor, n: int = 32) -> torch.Tensor:
    """길이가 다른 토막을 같은 길이로 맞춘 특징. feat: (T, D)"""
    f = F.interpolate(feat.t()[None], size=n, mode="linear", align_corners=True)[0].t()
    f = f - f.mean(0, keepdim=True)
    return F.normalize(f, dim=-1)


def similarity(a: torch.Tensor, bank: torch.Tensor, slack: int = 2) -> torch.Tensor:
    """a: (n, D), bank: (K, n, D). 말 빠르기 차이를 앞뒤 slack 칸까지 봐준다."""
    s = torch.einsum("id,kjd->kij", a, bank)
    n = a.size(0)
    i = torch.arange(n)
    best = torch.full((bank.size(0), n), -1.0)
    for k in range(-slack, slack + 1):
        ok = (i + k >= 0) & (i + k < n)
        best[:, ok] = torch.maximum(best[:, ok], s[:, i[ok], i[ok] + k])
    return best.mean(1)


class Engine:
    def __init__(self, net=None, commands: Commands | None = None, store: Store | None = None, personal: Path = PERSONAL):
        from kiwipiepy import Kiwi
        self.dev = vsr.device()
        self.cmd = commands or Commands()
        self.w = Weights()
        self.personal = Path(personal)
        self.store = store
        self.net = net or vsr.load(BASE, self.dev)
        self.speech = D.Speech(self.net)
        self.kiwi = Kiwi()
        self.lock = threading.Lock()
        self.bank, self.bank_text = None, []
        self.trained = False
        self.reload_personal()

    # ── 개인 설정 ──
    def reload_personal(self):
        f = self.personal / "weights.json"
        if f.exists():
            for k, v in json.loads(f.read_text("utf-8")).items():
                if hasattr(self.w, k):
                    setattr(self.w, k, v)
        a = self.personal / "adapter.pt"
        if a.exists():
            from .adapt import apply_adapter
            with self.lock:
                self.net = apply_adapter(vsr.load(BASE, self.dev), torch.load(a, map_location="cpu", weights_only=True))
                self.speech = D.Speech(self.net)
            self.trained = True
        if self.store:
            self.build_memory([(c.text, c.load()[0]) for c in self.store.all()])

    def build_memory(self, items: list[tuple[str, np.ndarray]]):
        if not items:
            self.bank, self.bank_text = None, []
            return
        emb = [seq_embed(self.encode(clip)[0]) for _, clip in items]
        self.bank, self.bank_text = torch.stack(emb), [H.clean(t) for t, _ in items]

    # ── 신경망 ──
    @torch.inference_mode()
    def encode(self, raw: np.ndarray) -> torch.Tensor:
        """raw: 저장 배율의 토막 (T, 144, 144, 3) → 특징 (1, T, D), CPU"""
        return self._encode(raw)[0].float().cpu()

    @torch.inference_mode()
    def _encode(self, raw: np.ndarray):
        x = vsr.normalize(recrop(raw, self.w.scale))
        T = x.size(1)
        n = max(64, math.ceil(T / 32) * 32)   # 길이 종류를 줄여 GPU 준비 시간을 아낀다.
        x = F.pad(x, (0, 0, 0, 0, 0, n - T))[None]
        mask = torch.arange(n)[None] >= T
        with self.lock:
            f = self.net.encode(x.to(self.dev), mask.to(self.dev))[:, :T]
            return f, self.net.ctc(f)[0].float().cpu()

    def warmup(self, lengths=(64, 96, 128)):
        for n in lengths:
            self.final(np.random.randint(0, 255, (n, 144, 144, 3), np.uint8), stop=lambda: True)

    def partial(self, raw: np.ndarray) -> str:
        return D.greedy(self._encode(raw)[1].numpy())

    # ── 최종 판단 ──
    def score(self, raw: np.ndarray, opened: bool = True, stop=None, enc=None) -> tuple[list[tuple[str, float]], str, dict]:
        """(문장, 확신) 목록 · 자모 그대로의 글 · 연습 녹화와 닮은 정도"""
        feat, lp = enc or self._encode(raw)
        feat = feat.float().cpu()
        lpn = lp.numpy()
        pool = self.cmd.texts
        cs = D.ctc_scores(lp, pool)
        picks = [pool[i] for i in np.argsort(-(cs + 0.35 * self._n(pool)))[:14]]
        mem: dict[str, float] = {}
        if self.bank is not None:
            for t, s in zip(self.bank_text, similarity(seq_embed(feat[0]), self.bank).numpy()):
                mem[t] = max(mem.get(t, -1.0), float(s))
            picks += sorted(mem, key=mem.get, reverse=True)[:6]
        free = [t for t, _ in D.joint(self.speech, feat, lpn, stop=stop)[:10]] if opened else []
        texts = list(dict.fromkeys([*free, *picks]))
        ctc, att = D.ctc_scores(lp, texts), self.speech.score(feat, texts)
        lm = np.array([self.kiwi.analyze(t, top_n=1)[0][1] for t in texts])
        base = np.median(list(mem.values())) if mem else 0.0
        w = self.w
        tot = (w.ctc * ctc + w.att * att + w.lm * lm + w.length * self._n(texts)
               + np.array([w.command * (t in self.cmd.known) + w.memory * max(0.0, mem.get(t, base) - base) for t in texts]))
        order = np.argsort(-tot)
        p = np.exp((tot - tot.max()) / w.temp)
        p /= p.sum()
        return [(texts[i], float(p[i])) for i in order], D.greedy(lpn), mem

    @staticmethod
    def _n(texts):
        return np.array([len(H.encode(t)) for t in texts])

    @staticmethod
    def _fit(lp: torch.Tensor, text: str) -> float:
        """가장 그럴듯한 길에 견준 이 문장의 점수. 등록된 지시 가운데 '그나마 닮은 것'을 고르는 착각을 막는다."""
        return float((D.ctc_scores(lp, [text])[0] - lp.max(1).values.sum().item()) / max(1, len(H.encode(text))))

    ENDINGS = ("줘", "주세요", "해", "춰", "만", "요", "다", "까")

    def final(self, raw: np.ndarray, stop=None) -> Result:
        enc = self._encode(raw)
        lp = enc[1]
        # 1) 등록된 지시만 먼저 본다(빠른 길). 입모양과 잘 맞을 때만 받아들인다.
        ranked, letters, _ = self.score(raw, opened=False, enc=enc)
        fit = self._fit(lp, ranked[0][0]) if ranked else -9.0
        if not ranked or fit < self.w.fit or ranked[0][1] < self.w.auto:
            # 2) 자유 문장까지 넓혀 다시 본다.
            ranked, letters, _ = self.score(raw, stop=stop, enc=enc)
            if not ranked:
                return Result()
            fit = self._fit(lp, ranked[0][0])
        text, conf = ranked[0]
        r = Result(text, conf, "none", ranked[:3], letters, fit, text.endswith(self.ENDINGS))
        halt = sum(p for t, p in ranked if self.cmd.is_stop(t))
        if halt >= 0.5 and max(self._fit(lp, t) for t in self.cmd.stop) >= self.w.fit:
            r.text, r.conf, r.action = text if self.cmd.is_stop(text) else self.cmd.stop[0], halt, "stop"
        elif conf < self.w.ask:
            r.action = "none"
        elif conf >= self.w.auto and fit >= self.w.fit and not self.cmd.risky(text):
            r.action = "send"
        else:
            r.action = "confirm"
        return r
