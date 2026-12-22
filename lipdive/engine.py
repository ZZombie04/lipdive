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
from .memory import Memory
from .store import DATA, HOME, ROOT, Store, recrop, stretch

BASE = HOME / "models" / "olkavs" / "multiview_lip.pt"
PERSONAL = DATA / "personal"
MINE = DATA / "mine.json"      # 화면에서 추가한 내 지시


def commands_file() -> Path:
    """사용자가 고친 지시문 목록이 있으면 그것을 쓴다."""
    mine = HOME / "commands.json"
    return mine if mine.exists() else ROOT / "commands.json"


def load_mine() -> list[str]:
    try:
        return [t for t in json.loads(MINE.read_text("utf-8")) if isinstance(t, str) and H.encode(t)]
    except (OSError, ValueError):
        return []


def save_mine(texts: list[str]):
    MINE.parent.mkdir(parents=True, exist_ok=True)
    MINE.write_text(json.dumps(texts, ensure_ascii=False, indent=1), "utf-8")


class Commands:
    def __init__(self, path: Path | None = None):
        d = json.loads(Path(path or commands_file()).read_text("utf-8"))
        self.stop, self.practice, self.confirm = d["stop"], d["practice"], d["confirm_words"]
        self.mine = load_mine() if path is None else []
        self.practice = [*self.mine, *(t for t in self.practice if t not in self.mine)]
        texts = [*d["stop"], *d["fixed"], *self.mine]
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
    ctc: float = 0.05         # 자모의 순서. 소리 없는 입모양에서는 잘 흔들려 조금만 본다.
    att: float = 1.0          # 말의 흐름. 가장 믿을 만하다.
    lm: float = 0.0
    length: float = 0.7       # 자모 하나마다 더하는 값(짧은 문장 쏠림 방지)
    command: float = 12.0     # 자유 문장과 겨룰 때 등록된 지시문에 주는 점수
    memory: float = 1.5       # 연습 녹화와 닮은 정도
    temp: float = 3.0
    auto: float = 1.01        # 이 확신 이상이면 묻지 않고 보낸다. 연습 전에는 1 을 넘겨 두어 늘 확인을 받는다.
    ask: float = 0.12         # 이보다 낮으면 보내지 않는다.
    fit: float = -99.0        # 입모양과 이만큼도 맞지 않으면 등록된 지시로 보지 않는다. 사람마다 달라 연습 뒤에 정한다.
    scale: float = 1.1        # 입 둘레를 자르는 배율
    beat: float = 0.5         # 말한 길이가 문장 길이와 맞는 정도. 연습 뒤에는 더 크게 본다.
    beat0: float = 32.0       # 말한 길이(장면 수) = beat0 + beat1 x 글자 수
    beat1: float = 5.0
    free: bool = False        # 등록하지 않은 문장도 받아들일지. 시험을 통과해야 켜진다.
    pace: float = 1.5         # 말 빠르기. 소리 없이 또박또박 말하면 바탕 모델이 배운 말보다 느려서 이만큼 당긴다.


@dataclass
class Parts:
    """후보마다의 점수 조각. 무게를 바꿔 가며 다시 합칠 수 있게 따로 둔다."""
    texts: list[str]
    ctc: np.ndarray
    att: np.ndarray
    lm: np.ndarray
    size: np.ndarray
    known: np.ndarray
    mem: np.ndarray
    syl: np.ndarray           # 글자 수
    frames: float             # 말한 길이

    def total(self, w: Weights) -> np.ndarray:
        z = (self.frames / np.maximum(1.0, w.beat0 + w.beat1 * self.syl) - 1) / 0.16
        return (w.ctc * self.ctc + w.att * self.att + w.lm * self.lm + w.length * self.size
                + w.command * self.known + w.memory * np.maximum(0.0, self.mem) - w.beat * np.minimum(0.5 * z * z, 40.0))

    def prob(self, w: Weights) -> np.ndarray:
        t = self.total(w)
        p = np.exp((t - t.max()) / w.temp)
        return p / p.sum()


VERSION = 2     # 학습과 채점 방식이 바뀌면 올린다. 예전 방식으로 익힌 값은 쓰지 않는다.


class Engine:
    def __init__(self, net=None, commands: Commands | None = None, store: Store | None = None, personal: Path = PERSONAL):
        self.dev = vsr.device()
        self.cmd = commands or Commands()
        self.w = Weights()
        self.personal = Path(personal)
        self.store = store
        self.net = net or vsr.load(BASE, self.dev)
        self.speech = D.Speech(self.net)      # 문장 흐름을 보는 부분은 익힌 뒤에도 그대로다.
        self.kiwi = None
        self.lock = threading.Lock()
        self.memory: Memory | None = None
        self.trained = False
        self._prepare_pool()
        self.reload_personal()

    # ── 개인 설정 ──
    def reload_personal(self):
        f = self.personal / "weights.json"
        d = json.loads(f.read_text("utf-8")) if f.exists() else {}
        a = self.personal / "adapter.pt"
        if d.get("version") == VERSION:
            for k, v in d.items():
                if hasattr(self.w, k):
                    setattr(self.w, k, v)
        if d.get("version") == VERSION and a.exists():
            from .adapt import apply_adapter
            with self.lock:
                self.net = None               # 두 벌을 함께 들고 있지 않는다.
                self.net = apply_adapter(vsr.load(BASE, self.dev), torch.load(a, map_location="cpu", weights_only=True))
            self.trained = True
        if self.store:
            self.remember([(c.text, c.load()[1]) for c in self.store.all()])

    def remember(self, items: list[tuple[str, np.ndarray]]):
        """items: (문장, 입 둘레 값)"""
        self.memory = Memory([(H.clean(t), g) for t, g in items]) if len(items) >= 6 else None

    def _prepare_pool(self):
        """등록된 지시문을 한 묶음으로 미리 만들어 둔다. 크기가 늘 같아 GPU 가 한 번만 준비한다."""
        self.pool = self.cmd.texts
        seqs = [H.encode(t) for t in self.pool]
        L, B = math.ceil((max(map(len, seqs)) + 1) / 8) * 8, math.ceil(len(seqs) / 16) * 16
        inp, tgt = torch.zeros(B, L, dtype=torch.long), torch.zeros(B, L, dtype=torch.long)
        inp[:, 0] = H.SOS
        for b, q in enumerate(seqs):
            inp[b, 1:len(q) + 1] = torch.tensor(q)
            tgt[b, :len(q) + 1] = torch.tensor([*q, H.EOS])
        self.pool_inp, self.pool_tgt = inp.to(self.dev), tgt.to(self.dev)
        self.pool_size = self._n(self.pool)
        self.pool_lm, self.pool_syl = self._lm(self.pool), self._syl(self.pool)

    def set_commands(self, commands: Commands):
        with self.lock:
            self.cmd = commands
            self._prepare_pool()

    @staticmethod
    def _syl(texts):
        return np.array([float(len(t.replace(" ", ""))) for t in texts])

    def _lm(self, texts):
        """낱말 이어짐 점수. 무게를 줄 때만 형태소 분석기를 올린다(메모리를 많이 쓴다)."""
        if not self.w.lm:
            return np.zeros(len(texts))
        if self.kiwi is None:
            from kiwipiepy import Kiwi
            self.kiwi = Kiwi()
        return np.array([self.kiwi.analyze(t, top_n=1)[0][1] for t in texts])

    # ── 신경망 ──
    @torch.inference_mode()
    def attend(self, net, h: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
        """등록된 지시문 모두의 흐름 점수. h: (1, n, D)"""
        B = self.pool_inp.size(0)
        lp = net.att(h.expand(B, -1, -1), self.pool_inp, mask.expand(B, -1))
        s = lp.gather(2, self.pool_tgt[..., None])[..., 0].masked_fill(self.pool_tgt == 0, 0).sum(1)
        return s.float().cpu().numpy()[: len(self.pool)]

    @torch.inference_mode()
    def _encode(self, raw: np.ndarray, pool: bool = True):
        """raw: 저장 배율의 토막 (T, 144, 144, 3) → 특징 (1, T', D), 자모 로그 확률 (T', 72), 지시문 점수"""
        x = vsr.normalize(recrop(stretch(raw, 1 / self.w.pace), self.w.scale))
        T = x.size(1)
        n = max(64, math.ceil(T / 32) * 32)   # 길이 종류를 줄여 GPU 준비 시간을 아낀다.
        x = F.pad(x, (0, 0, 0, 0, 0, n - T))[None]
        mask = (torch.arange(n)[None] >= T).to(self.dev)
        with self.lock:
            f = self.net.encode(x.to(self.dev), mask)
            lp = self.net.ctc(f)[0, :T].float().cpu()
            att = self.attend(self.net, f, mask) if pool and self.dev.type != "cpu" else None
            return f[:, :T].float().cpu(), lp, att

    def warmup(self, lengths=(64, 96, 128, 160)):
        """가장 긴 한마디(8초)까지 모든 길이를 미리 한 번씩 돌려 둔다. 처음 쓰는 길이는 GPU 준비에 몇 초가 걸린다."""
        for n in lengths:
            self.final(np.random.randint(0, 255, (int(n * self.w.pace) - 2, 144, 144, 3), np.uint8), stop=lambda: True)

    def partial(self, raw: np.ndarray) -> str:
        return D.greedy(self._encode(raw, pool=False)[1].numpy())

    # ── 최종 판단 ──
    def closed(self, feat: torch.Tensor, lp: torch.Tensor, att: np.ndarray | None, mem: dict[str, float], frames: float) -> Parts:
        """등록된 지시문을 모두 채점한다. feat: (1, T, D) CPU, lp: (T, 72), att: 흐름 점수, mem: 연습 녹화와 닮은 정도"""
        pool, ctc = self.pool, D.ctc_scores(lp, self.pool)
        keep = np.arange(len(pool))
        if att is None:                       # GPU 가 없으면 가망 있는 것만 골라 채점한다.
            top = np.argsort(-(ctc + 0.35 * self.pool_size))[:40]
            keep = np.array(sorted({*top.tolist(), *(i for i, t in enumerate(pool) if mem.get(t, 0.0) > 1.0)}))
            att = np.zeros(len(pool))
            att[keep] = self.speech.score(feat, [pool[i] for i in keep])
        texts = [pool[i] for i in keep]
        return Parts(texts, np.maximum(ctc[keep], -400.0), att[keep], self.pool_lm[keep], self.pool_size[keep], np.ones(len(texts)),
                     np.array([mem.get(t, 0.0) for t in texts]), self.pool_syl[keep], frames)

    def widen(self, a: Parts, feat: torch.Tensor, lp: torch.Tensor, mem: dict[str, float], stop=None) -> Parts:
        """자유 문장 후보를 보탠다."""
        more = [t for t, _ in D.joint(self.speech, feat, lp.numpy(), stop=stop)[:10] if t not in self.cmd.known]
        more += [t for t in mem if t not in self.cmd.known and t not in more]     # 연습한 자유 문장
        if not more:
            return a
        return Parts(a.texts + more, np.r_[a.ctc, np.maximum(D.ctc_scores(lp, more), -400.0)], np.r_[a.att, self.speech.score(feat, more)],
                     np.r_[a.lm, self._lm(more)], np.r_[a.size, self._n(more)], np.r_[a.known, np.zeros(len(more))],
                     np.r_[a.mem, [mem.get(t, 0.0) for t in more]], np.r_[a.syl, self._syl(more)], a.frames)

    def parts(self, feat, lp, att, mem, frames) -> Parts:
        return self.widen(self.closed(feat, lp, att, mem, frames), feat, lp, mem)

    def ranked(self, a: Parts) -> list[tuple[str, float]]:
        """(문장, 확신) 목록. 확신이 큰 것부터."""
        p = a.prob(self.w)
        return [(a.texts[i], float(p[i])) for i in np.argsort(-p)]

    @staticmethod
    def _n(texts):
        return np.array([len(H.encode(t)) for t in texts])

    @staticmethod
    def _fit(lp: torch.Tensor, text: str) -> float:
        """가장 그럴듯한 길에 견준 이 문장의 점수. 등록된 지시 가운데 '그나마 닮은 것'을 고르는 착각을 막는다."""
        return float((D.ctc_scores(lp, [text])[0] - lp.max(1).values.sum().item()) / max(1, len(H.encode(text))))

    ENDINGS = ("줘", "주세요", "해", "춰", "만", "요", "다", "까")

    def final(self, raw: np.ndarray, geom: np.ndarray | None = None, stop=None) -> Result:
        feat, lp, att = self._encode(raw)
        letters = D.greedy(lp.numpy())
        mem = self.memory.match(geom) if self.memory is not None and geom is not None else {}
        a = self.closed(feat, lp, att, mem, len(raw))
        ranked = self.ranked(a)
        fit = self._fit(lp, ranked[0][0])
        if self.w.free and (fit < self.w.fit or ranked[0][1] < self.w.auto):   # 자유 문장까지 넓혀 다시 본다.
            ranked = self.ranked(self.widen(a, feat, lp, mem, stop))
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
