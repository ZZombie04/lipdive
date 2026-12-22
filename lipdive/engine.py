"""입모양 한 토막 → 문장 후보와 처리 방법.

등록된 지시와 지시의 짜임(grammar.py)에서 나올 수 있는 모든 말을 함께 견준다.
"""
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
from .grammar import Grammar
from .memory import Memory
from .natural import Natural
from .store import DATA, HOME, LONGEST, ROOT, Store, recrop, speak, spoken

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
        if d.get("include_practice_commands"):
            texts.extend(t for t in d["practice"] if t.endswith("줘"))
        self.texts = list(dict.fromkeys(H.clean(t) for t in texts if H.clean(t)))
        self.known = set(self.texts)
        self.safe = set(d.get("auto_allow", ())) & self.known
        shapes: dict[str, list[str]] = {}
        for t in self.texts:
            shapes.setdefault(H.visemes(t), []).append(t)
        self.ambiguous = {t for group in shapes.values() if len(group) > 1 for t in group}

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

    def can_send(self, text: str, options) -> bool:
        if text not in self.safe or text in self.ambiguous or self.risky(text):
            return False
        return all(p < 0.05 or (not self.risky(t) and H.distance(text, t) > 0.12) for t, p in options[1:])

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
    take: tuple | None = None # 이 말을 읽은 토막과 입 둘레 값
    session: int = 0
    supported: tuple[bool, ...] = ()   # 후보별 영상 근거. 외부 판독이 약한 후보를 승격하지 않도록 한다.


@dataclass
class Weights:
    ctc: float = 0.2          # 자모의 순서
    att: float = 1.0          # 입모양을 보고 잰 말의 흐름. 가장 믿을 만하다.
    habit: float = 1.1        # 입모양을 보지 않고도 지어낼 말이면 그만큼 뺀다.
    natural: float = 0.7      # 우리말로 자연스러운 정도
    length: float = 0.0       # 자모 하나마다 더하는 값
    command: float = 3.0      # 등록된 지시에 주는 점수
    screen: float = 2.0       # 지금 화면에 보이는 이름을 부르는 말에 주는 점수
    loose: float = 9.0        # 짜임을 벗어난 낱말 하나에 빼는 점수
    chain: float = 4.0        # 두 동작을 이은 말에서 빼는 점수
    memory: float = 1.5       # 연습 녹화와 닮은 정도
    temp: float = 3.0
    auto: float = 1.01        # 이 확신 이상이면 묻지 않고 보낸다. 연습 전에는 1 을 넘겨 두어 늘 확인을 받는다.
    ask: float = 0.08         # 이보다 낮으면 보내지 않는다.
    fit: float = -99.0        # 입모양과 이만큼도 맞지 않으면 묻지 않고 보내지는 않는다. 사람마다 달라 연습 뒤에 정한다.
    scale: float = 1.1        # 입 둘레를 자르는 배율
    beat: float = 0.5         # 말한 길이가 문장 길이와 맞는 정도. 연습 뒤에는 더 크게 본다.
    beat0: float = 17.0       # 말한 길이(장면 수) = beat0 + beat1 x 글자 수
    beat1: float = 4.7


@dataclass
class Parts:
    """후보마다의 점수 조각. 무게를 바꿔 가며 다시 합칠 수 있게 따로 둔다."""
    texts: list[str]
    ctc: np.ndarray
    att: np.ndarray
    blind: np.ndarray         # 입모양을 보지 않고 잰 점수
    known: np.ndarray
    loose: np.ndarray
    mem: np.ndarray
    frames: float             # 말한 길이
    names: list[str] = field(default_factory=list)      # 뜻이 같은 말끼리 같은 이름
    shown: np.ndarray | float = 0.0                     # 화면에 보이는 이름을 부르는지
    natural: np.ndarray | float = 0.0

    def __post_init__(self):
        self.size = np.array([float(len(H.encode(t))) for t in self.texts])
        self.syl = np.array([float(len(t.replace(" ", ""))) for t in self.texts])
        self.chain = np.array([float("서 " in t or "고 " in t) for t in self.texts]) * (1 - self.known)
        self.names = self.names or list(self.texts)

    def total(self, w: Weights) -> np.ndarray:
        z = (self.frames / np.maximum(1.0, w.beat0 + w.beat1 * self.syl) - 1) / 0.16
        return (w.ctc * self.ctc + w.att * self.att - w.habit * self.blind + w.natural * self.natural + w.length * self.size + w.command * self.known + w.screen * self.shown
                - w.loose * self.loose - w.chain * self.chain + w.memory * np.maximum(0.0, self.mem) - w.beat * np.minimum(0.5 * z * z, 40.0))

    def order(self, w: Weights) -> list[tuple[str, str, float]]:
        """(묶음 이름, 문장, 확신) 목록. 확신이 큰 것부터. 뜻이 같은 말은 하나로 묶는다."""
        t = self.total(w)
        p = np.exp((t - t.max()) / w.temp)
        p /= p.sum()
        best: dict[str, list] = {}
        for i in np.argsort(-p):
            e = best.setdefault(self.names[i], [self.texts[i], 0.0])
            e[1] += float(p[i])
        return sorted(((n, a, b) for n, (a, b) in best.items()), key=lambda x: -x[2])

    def ranked(self, w: Weights) -> list[tuple[str, float]]:
        return [(t, p) for _, t, p in self.order(w)]


SEEK = (0.9, 8.0)   # 후보를 모을 때의 habit 과 loose. 마지막 채점보다 너그럽게 잡아 정답을 놓치지 않는다.
NEAR = 48           # 등록된 지시 가운데 자세히 볼 수
VERSION = 4     # 3의 어댑터는 호환되지만 자동 전송 기준은 다시 측정해야 한다.


class Eyes:
    """신경망 한 벌과, 아무것도 보여 주지 않았을 때의 기준값."""

    def __init__(self, engine: "Engine", net, blind: torch.Tensor | None = None):
        self.net, self.engine = net, engine
        self.walker = D.Walker(net, 32 if engine.dev.type != "cpu" else 16)
        self.scorer = D.Speech(net, share=True) if engine.dev.type == "cpu" else None
        self.blind = self.blank() if blind is None else blind.float().cpu()
        self.reset()

    @torch.inference_mode()
    def blank(self) -> torch.Tensor:
        """입이 없는 회색 화면을 보았을 때의 특징"""
        x = vsr.normalize(np.random.default_rng(0).normal(128, 6, (64, 96, 96, 3)).clip(0, 255).astype(np.uint8))[None]
        return self.net.encode(x.to(self.engine.dev), torch.zeros(1, 64, dtype=torch.bool, device=self.engine.dev))[0].mean(0).float().cpu()

    def reset(self):
        """등록된 지시마다 '보지 않고 잰 점수'를 미리 재 둔다."""
        h = self.blind.to(next(self.net.parameters()))[None, None].expand(1, 64, -1)
        self.pool_blind = self.attend(h, torch.zeros(1, 64, dtype=torch.bool, device=self.engine.dev))

    @torch.inference_mode()
    def attend(self, h: torch.Tensor, mask: torch.Tensor, pick=None) -> np.ndarray:
        """등록된 지시의 흐름 점수. h: (1, n, D), pick: 볼 지시의 번호(NEAR 개). 없으면 모두"""
        e = self.engine
        if self.scorer:
            # 영상 특징의 키와 값을 문장마다 다시 계산하지 않는다.
            texts = e.pool if pick is None else [e.pool[i] for i in pick]
            feat = h[:, ~mask[0]]
            return np.concatenate([self.scorer.score(feat, texts[i:i+48]) for i in range(0, len(texts), 48)])
        out, all_ = [], e.pool_batches
        if pick is not None:
            ix = torch.as_tensor(np.resize(pick, NEAR), device=self.engine.dev)
            all_ = [tuple(torch.cat([b[k] for b in all_]).index_select(0, ix) for k in (0, 1))]
        for inp, tgt in all_:
            B = inp.size(0)
            lp = self.net.att(h.expand(B, -1, -1), inp, mask.expand(B, -1))
            out.append(lp.gather(2, tgt[..., None])[..., 0].masked_fill(tgt == 0, 0).sum(1).float().cpu().numpy())
        return np.concatenate(out)[: len(e.pool) if pick is None else len(pick)]

    def judge(self, h, mask, lp: torch.Tensor, mem: dict[str, float], frames: float, w: Weights, stop=None, quick=False) -> Parts:
        """h: (1, n, D) 특징, mask: 빈자리, lp: (T, 72) 자모 로그 확률, mem: 연습 녹화와 닮은 정도, frames: 말한 길이"""
        e = self.engine
        pool_ctc = D.ctc_scores(lp, e.pool)
        alike = pool_ctc + 0.35 * e.pool_size + 4 * np.array([mem.get(t, 0.0) for t in e.pool])
        near = np.sort(np.argsort(-alike)[:NEAR])                                 # 자모와 연습 녹화로 보아 가까운 지시만 자세히 본다.
        texts, att, blind = [e.pool[i] for i in near], self.attend(h, mask, near), self.pool_blind[near]
        ctc = pool_ctc[near]
        known = [1.0] * len(texts)
        loose = [0.0] * len(texts)
        have = set(texts)
        most = 2.9 * ((frames / 0.72 - w.beat0) / max(1.0, w.beat1) + 1)          # 이 길이에 담을 수 있는 자모 수
        got = {} if quick else {t: (a, b, k) for t, a, b, k in self.walker.search(h, mask, self.blind, e.grammar, SEEK[0], SEEK[1], int(np.clip(most, 14, 52)), stop) if t not in have}
        near = sorted(got, key=lambda t: -(got[t][0] - SEEK[0] * got[t][1] - SEEK[1] * got[t][2]))[:120]
        if near:
            ctc = np.r_[ctc, D.ctc_scores(lp, near)]
            a, b, k = zip(*(got[t] for t in near))
            texts, att, blind = texts + near, np.r_[att, a], np.r_[blind, b]
            known, loose = known + [float(t in e.cmd.known) for t in near], loose + [float(x) for x in k]
        return Parts(texts, np.maximum(ctc, -400.0), att, blind, np.array(known), np.array(loose),
                     np.array([mem.get(t, 0.0) for t in texts]), frames, [e.grammar.plain(t) for t in texts],
                     np.array([float(e.grammar.on_screen(t)) for t in texts]), e.natural.score(texts))


class Engine:
    def __init__(self, net=None, commands: Commands | None = None, store: Store | None = None, personal: Path = PERSONAL):
        self.dev = vsr.device()
        self.cmd = commands or Commands()
        self.w = Weights()
        self.personal = Path(personal)
        self.store = store
        self.lock = threading.Lock()
        self.natural = Natural()
        if self.natural.kiwi is None:         # 메모리가 적은 PC 에서는 해독기의 말버릇을 덜 뺀다.
            self.w.habit, self.w.natural = 0.7, 0.0
        self.memory: Memory | None = None
        self.trained = False
        self._prepare_pool()
        if not self.reload_personal():
            self.eyes = Eyes(self, net if net is not None else vsr.for_inference(vsr.load(BASE, self.dev)))

    # ── 개인 설정 ──
    def reload_personal(self) -> bool:
        """내 입모양에 맞춘 모델이 있으면 그것을 쓴다."""
        f, a = self.personal / "weights.json", self.personal / "adapter.pt"
        d = json.loads(f.read_text("utf-8")) if f.exists() else {}
        mine = d.get("version") in (3, VERSION) and a.exists()
        if mine:
            for k, v in d.items():
                if hasattr(self.w, k):
                    setattr(self.w, k, v)
            if d.get("version") != VERSION or d.get("commands") != self.cmd.texts:
                self.w.auto = 1.01
            from .adapt import apply_adapter
            state = torch.load(a, map_location="cpu", weights_only=True)
            with self.lock:
                self.eyes = None              # 두 벌을 함께 들고 있지 않는다.
                adapted = apply_adapter(vsr.load(BASE, self.dev), state)
                self.eyes = Eyes(self, vsr.for_inference(adapted), state["blind"])
            self.trained = True
        if self.store:
            self.remember([(c.text, c.geometry()) for c in self.store.all()])
        return mine

    def remember(self, items: list[tuple[str, np.ndarray]]):
        """items: (문장, 입 둘레 값)"""
        self.memory = Memory([(H.clean(t), g) for t, g in items]) if len(items) >= 6 else None

    def _prepare_pool(self):
        """등록된 지시를 묶음으로 미리 만들어 둔다. 크기가 늘 같아 GPU 가 한 번만 준비한다."""
        self.pool = self.cmd.texts
        self.pool_size = np.array([len(H.encode(t)) for t in self.pool])
        self.grammar = Grammar(fixed=self.cmd.texts, extra=self.cmd.mine)
        seqs = [H.encode(t) for t in self.pool]
        L, B = math.ceil((max(map(len, seqs)) + 1) / 8) * 8, 144
        self.pool_batches = []
        for i in range(0, len(seqs), B):
            inp, tgt = torch.zeros(B, L, dtype=torch.long), torch.zeros(B, L, dtype=torch.long)
            inp[:, 0] = H.SOS
            for b, q in enumerate(seqs[i:i + B]):
                inp[b, 1:len(q) + 1] = torch.tensor(q)
                tgt[b, :len(q) + 1] = torch.tensor([*q, H.EOS])
            self.pool_batches.append((inp.to(self.dev), tgt.to(self.dev)))

    def set_commands(self, commands: Commands):
        with self.lock:
            self.w.auto = 1.01
            self.cmd = commands
            self._prepare_pool()
            self.eyes.reset()

    # ── 신경망 ──
    @torch.inference_mode()
    def _encode(self, raw: np.ndarray, geom: np.ndarray | None = None):
        """raw: 저장 배율의 토막 (T, 144, 144, 3) → 특징 (1, n, D), 빈자리, 자모 로그 확률 (T', 72)"""
        x = vsr.normalize(recrop(speak(raw, geom), self.w.scale))
        T = x.size(1)
        n = max(64, math.ceil(T / 32) * 32)   # 길이 종류를 줄여 GPU 준비 시간을 아낀다.
        if self.dev.type == "cpu":
            n = T
        x = F.pad(x, (0, 0, 0, 0, 0, n - T))[None]
        mask = (torch.arange(n)[None] >= T).to(self.dev)
        h = self.eyes.net.encode(x.to(self.dev), mask)
        return h, mask, self.eyes.net.ctc(h)[0, :T].float().cpu()

    def warmup(self, lengths=(64, 96, 128, LONGEST)):
        """가장 긴 한마디(8초)까지 모든 길이를 미리 한 번씩 돌려 둔다. 처음 쓰는 길이는 GPU 준비에 몇 초가 걸린다."""
        for n in (lengths[:1] if self.dev.type == "cpu" else lengths):
            self.final(np.random.randint(0, 255, (int(n / 0.95) + 8, 144, 144, 3), np.uint8))

    # ── 최종 판단 ──
    @staticmethod
    def _fit(lp: torch.Tensor, text: str) -> float:
        """가장 그럴듯한 길에 견준 이 문장의 점수. 자모 하나당."""
        return float((D.ctc_scores(lp, [text])[0] - lp.max(1).values.sum().item()) / max(1, len(H.encode(text))))

    @staticmethod
    def weak_match(fit: float, raw: str, text: str) -> bool:
        """목록 안에서 일등이어도 절대 점수와 자유 해독이 모두 어긋나면 보류한다.

        자모당 최선 경로와의 로그 점수 차이 10, 입모양 편집 거리 0.3은 보수적인 초기 기준이다.
        정확도의 확률값이 아니다. 보류한 결과도 사용자가 직접 다시 볼 수 있다.
        """
        return not math.isfinite(fit) or (fit < -10 and (not raw or H.distance(raw, text) > 0.3))

    @classmethod
    def support(cls, lp: torch.Tensor, texts: list[str]):
        """한 번 인코딩한 자모 분포에서 모든 후보의 근거를 확인한다. 이 정보는 PC에만 남는다."""
        raw = D.greedy(lp.numpy())
        best = lp.max(1).values.sum().item()
        fits = [float((v - best) / max(1, len(H.encode(t)))) for v, t in zip(D.ctc_scores(lp, texts), texts)]
        return raw, fits, tuple(not cls.weak_match(f, raw, t) for f, t in zip(fits, texts))

    ENDINGS = ("줘", "주세요", "해", "춰", "만")

    def final(self, raw: np.ndarray, geom: np.ndarray | None = None, stop=None, names=(), quick=False) -> Result:
        """names: 지금 화면에 보이는 단추와 메뉴 이름"""
        with self.lock:
            self.grammar.show(names)
            h, mask, lp = self._encode(raw, geom)
            mem = self.memory.match(geom) if self.memory is not None and geom is not None else {}
            ranked = self.eyes.judge(h, mask, lp, mem, float(np.diff(spoken(geom, len(raw)))[0]), self.w, stop, quick).ranked(self.w)
        text, conf = ranked[0]
        free, fits, supported = self.support(lp, [t for t, _ in ranked[:3]])
        fit = fits[0]
        r = Result(text, conf, "none", ranked[:3], free, fit, text.endswith(self.ENDINGS), (raw, geom),
                   supported=supported)
        halt = sum(p for t, p in ranked if self.cmd.is_stop(t))
        if not supported[0]:
            return r
        if not quick and halt >= 0.5 and self.cmd.is_stop(text) and fit >= self.w.fit:
            r.conf, r.action = halt, "stop"
        elif conf < self.w.ask:
            r.action = "none"
        elif not quick and conf >= self.w.auto and fit >= self.w.fit and self.cmd.can_send(text, r.options):
            r.action = "send"
        else:
            r.action = "confirm"
        return r
