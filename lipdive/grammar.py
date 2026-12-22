"""PC 지시의 짜임: 대상 + 동작, 그리고 "~해서 / ~하고"로 이어지는 두 동작.

문장을 하나하나 적어 두지 않고 자모 단위로 길을 이어 간다. 낱말 수백 개로 수억 가지 지시를 다룬다.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from . import hangul as H
from .store import ROOT

WORDS = ROOT / "words.json"


def final_jong(w: str) -> int:
    return (ord(w[-1]) - 0xAC00) % 28


def object_of(w: str) -> str:
    return w + ("을" if final_jong(w) else "를")


def toward(w: str) -> str:
    return w + ("로" if final_jong(w) in (0, 8) else "으로")


class Grammar:
    """길 찾기용 상태 기계. follow(상태) 가 다음에 올 수 있는 자모와 상태를 돌려준다."""

    def __init__(self, words: dict | None = None, fixed: list[str] = (), extra: list[str] = ()):
        """fixed: 그대로 받아들일 문장, extra: 내가 더한 지시"""
        d = words or json.loads(WORDS.read_text("utf-8"))
        s = lambda k: d[k].split("|")
        self.verbs = {k: [tuple(v.split("/")) for v in t.split("|")] for k, t in d["verbs"].items()}
        ordinal = [f"{o} {i}" for o in s("order") for i in s("item")]
        things = list(dict.fromkeys([*s("thing"), *s("topic")]))
        press = list(dict.fromkeys([*s("ui"), *(f"{u} {x}" for u in s("ui") for x in ("버튼", "메뉴")), *ordinal, *s("mouse"), *s("key"), *s("app")]))
        self.rules = [                                     # (대상 묶음, 동작 묶음, 뽑힐 비율)
            ("press", press, "press", 5.0), ("open", list(dict.fromkeys([*s("app"), *s("ui"), *(f"{u} 메뉴" for u in s("ui")), *ordinal, *s("thing")])), "open", 3.0),
            ("edit", list(dict.fromkeys([*things, *ordinal, *s("ui")])), "edit", 3.0), ("find", s("topic"), "find", 2.0), ("level", s("level"), "level", 1.0)]
        self.how, self.attr, self.which = s("how"), s("attr"), s("which")
        self.places, self.move, self.fixed = s("app"), self.verbs["move"], list(fixed)
        nouns = list(dict.fromkeys([*press, *things, *s("item"), *s("order"), *s("level"), *s("noun")]))
        mine = [H.clean(t).split(" ") for t in extra]           # 내가 더한 지시의 낱말도 다른 말에 섞어 쓸 수 있다.
        self.words = [*nouns, *(w for ws in mine for w in ws[:-2] or ws[:1])]
        self.link, self.tail = s("link"), s("tail")
        self.stems = {w.split(" ")[-1] for w in self.words}
        self.actions = list(dict.fromkeys(v for g in self.verbs.values() for v in g))
        self.spots_in = s("item")                               # "표에 줄 추가해 줘"
        self.names: frozenset[str] = frozenset()                # 지금 화면에 보이는 이름
        self._build()

    # ── 상태 기계 ──
    def _node(self) -> int:
        self.next.append({})
        self.skip.append(set())
        return len(self.next) - 1

    def _tree(self, start, words, end):
        """words 를 앞머리를 공유하는 나무로 잇고, 낱말이 끝나면 end 로 건너간다."""
        local: dict[tuple[int, int], int] = {}
        for w, to in words:
            n = start
            for c in self._ids(w):
                if (n, c) not in local:
                    local[n, c] = self._node()
                    self.next[n].setdefault(c, set()).add(local[n, c])
                n = local[n, c]
            self.skip[n].add(to if to is not None else end)

    def show(self, names) -> None:
        """지금 화면에 보이는 단추와 메뉴 이름을 '눌러 줘·열어 줘' 의 대상으로 받아들인다."""
        names = frozenset(names)
        if names == self.names:
            return
        self.names = names
        del self.next[self.base:], self.skip[self.base:]
        for spot, after in self.spots:
            self.next[spot].clear()
            self._tree(spot, [(w, to) for n in sorted(names) for w in (n, object_of(n)) for to in after], None)
        self._fresh()

    def on_screen(self, text: str) -> bool:
        """화면에 보이는 이름을 부르는 말인지"""
        ws = text.split(" ")
        return any(" ".join(ws[a:b]) in self.names or (ws[b - 1][-1] in "을를" and " ".join(ws[a:b])[:-1] in self.names)
                   for a in range(len(ws)) for b in range(a + 1, min(a + 4, len(ws)) + 1)) if self.names else False

    def _fresh(self):
        self.sets: dict[frozenset, int] = {}
        self.items: list[frozenset] = []
        self.off: list[bool] = []
        self.memo: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.start = self._state({self.root})

    def _build(self):
        self.next: list[dict[int, set[int]]] = []
        self.skip: list[set[int]] = []
        self.done: set[int] = set()
        self.spots: list[tuple[int, list[int]]] = []        # 화면 이름을 끼워 넣을 자리

        node, tree = self._node, self._tree
        root, stop = node(), node()
        self.done.add(stop)
        self.root = root
        last = self._clauses(node, tree, [(" 줘", stop), (" 주세요", stop), ("", stop)], None)
        bare = node()                                       # 앞에서 말한 대상을 그대로 받는 동작
        done = node()
        tree(bare, [(a, done) for a, _ in self.verbs["edit"] + self.verbs["press"]], None)
        tree(done, [(" 줘", stop), (" 주세요", stop), ("", stop)], None)
        then = node()
        self.skip[then] |= {last, bare}
        first = self._clauses(node, tree, None, then)
        self.skip[root] |= {last, first}
        if self.fixed:
            f = node()
            tree(f, [(t, stop) for t in self.fixed], stop)
            self.skip[root].add(f)
        # 느슨한 길: 낱말을 자유롭게 잇고 동작으로 맺는다. 짜임에 맞는 말보다 낮게 본다.
        self.edge = len(self.next)                          # 여기부터 base 까지는 느슨한 길의 마디
        self.loose = node()
        free, act, close = node(), node(), node()
        tree(free, [(w + " ", free) for w in self._forms()], None)
        tree(act, [(a, close) for a, _ in self.actions], None)
        tree(act, [(x, free) for a, b in self.actions for x in (a + "서 ", b + " ")], None)
        tree(close, [(" 줘", self.loose), (" 주세요", self.loose)], None)
        self.skip[free].add(act)
        self.skip[root].add(free)
        self.base = len(self.next)
        self._fresh()

    def _clauses(self, node, tree, endings, then):
        """대상 + 동작. endings 가 있으면 문장을 맺고, 없으면 다음 동작(then)으로 잇는다."""
        begin, after = node(), node()
        if endings:
            tree(after, endings, None)
        else:
            tree(after, [("서 ", then), (" ", then)], None)
        link = node()                                       # "~하고 " 로 이어지는 자리
        if not endings:
            tree(link, [(" ", then)], None)

        def verbs(v):
            n = node()
            tree(n, [(a, after) for a, _ in v] + ([] if endings else [(b, link) for _, b in v]), None)
            return n

        what, spot, how = node(), node(), {}                # what: 대상이 오는 자리. '크롬에서 ○○' 의 ○○ 이기도 하다.
        self.skip[begin].add(what)
        self.skip[what].add(spot)
        self.spots.append((spot, []))
        for _, nouns, v, _ in self.rules:
            n = node()
            if v in ("press", "open"):
                self.spots[-1][1].append(n)
            act, how[v] = verbs(self.verbs[v]), node()
            self.skip[how[v]].add(act)
            tree(how[v], [(h + " ", act) for h in self.how], None)          # "조금 더 키워 줘", "영어로 번역해 줘"
            tree(n, [(" ", how[v])], None)
            if v in ("press", "open", "edit"):
                name = node()                              # "사진 크기 줄여 줘", "문서 제목 바꿔 줘"
                tree(name, [(" " + a, n) for a in self.attr] + [(" " + object_of(a), n) for a in self.attr], None)
                self.skip[n].add(name)
            tree(what, [(w, n) for w in nouns] + [(object_of(w), n) for w in nouns], None)
        tree(begin, [(w + " ", what) for w in self.which], None)               # "다음 페이지 보여 줘"
        tree(begin, [(p + t, what) for p in self.places + self.spots_in for t in ("에서 ", "에 ")], None)
        tree(begin, [(h + " ", how[v]) for h in self.how for v in ("edit", "level")], None)
        self.skip[begin].add(verbs(self.move + [(f"{toward(p)} 가", f"{toward(p)} 가고") for p in self.places]))
        return begin

    def _forms(self) -> list[str]:
        """낱말과 토씨를 붙인 꼴"""
        out = list(self.link)
        for w in [*self.words, *(x for x in self.link if len(x) > 1)]:
            j = final_jong(w)
            out += [w, object_of(w), toward(w), w + ("이" if j else "가"), w + ("은" if j else "는"), w + ("과" if j else "와"), *(w + t for t in self.tail)]
        return list(dict.fromkeys(out))

    @staticmethod
    def _ids(w: str) -> list[int]:
        """앞뒤 빈칸도 살려서 자모 번호로 바꾼다."""
        return [H.SPACE] * w.startswith(" ") + H.encode(w) + [H.SPACE] * (w.endswith(" ") and len(w) > 1)

    def _state(self, nodes) -> int:
        todo, seen = list(nodes), set(nodes)
        while todo:
            for m in self.skip[todo.pop()]:
                if m not in seen:
                    seen.add(m)
                    todo.append(m)
        key = frozenset(n for n in seen if self.next[n] or n in self.done or n == self.loose)
        if key not in self.sets:
            self.sets[key] = len(self.items)
            self.items.append(key)
            self.off.append(bool(key) and all(self.edge <= n < self.base for n in key))
        return self.sets[key]

    def follow(self, state: int) -> tuple[np.ndarray, np.ndarray]:
        if state not in self.memo:
            out: dict[int, set[int]] = {}
            for n in self.items[state]:
                for c, to in self.next[n].items():
                    out.setdefault(c, set()).update(to)
            cs = sorted(out)
            self.memo[state] = np.array(cs, int), np.array([self._state(out[c]) for c in cs], int)
        return self.memo[state]

    def free(self, state: int) -> bool:
        """짜임에 맞는 길은 모두 끊기고 느슨한 길만 남았는지"""
        return self.off[state]

    def ends(self, state: int) -> int:
        """0 아직, 1 느슨한 말의 끝, 2 짜임에 맞는 말의 끝"""
        s = self.items[state]
        return 2 if s & self.done else int(self.loose in s)

    def accepts(self, text: str) -> int:
        s = self.start
        for c in H.encode(text):
            cs, to = self.follow(s)
            k = np.flatnonzero(cs == c)
            if not len(k):
                return 0
            s = int(to[k[0]])
        return self.ends(s)

    def plain(self, text: str) -> str:
        """뜻이 같은 말을 하나로 묶는 꼴: '크롬을 열어 주세요' 와 '크롬 열어' 는 '크롬 열어 줘' 와 같다."""
        ws = [w[:-1] if len(w) > 1 and w[-1] in "을를" and w[:-1] in self.stems else w for w in text.split(" ")]
        return " ".join((ws[:-1] if ws[-1] in ("줘", "주세요") and len(ws) > 1 else ws) + ["줘"])

    # ── 글 만들기 ──
    def _clause(self, rng: random.Random) -> tuple[str, str]:
        if rng.random() < 0.12:
            a, b = rng.choice(self.move)
            return a, b
        name, nouns, v, _ = rng.choices(self.rules, [r[3] for r in self.rules])[0]
        w = rng.choice(nouns)
        a, b = rng.choice(self.verbs[v])
        p = rng.random()
        if p < (0.4 if name == "find" else 0.08):
            w = f"{rng.choice(self.places)}에서 {w}"
        elif p < 0.6:
            w = object_of(w) if rng.random() < 0.6 else w
        elif p < 0.7:
            w = f"{w} {rng.choice(self.how)}"
        return f"{w} {a}", f"{w} {b}"

    def _free(self, rng: random.Random) -> str:
        """짜임에 매이지 않은 말"""
        out = []
        for _ in range(rng.choice((1, 2, 2, 3))):
            w = rng.choice(self.link) if rng.random() < 0.3 else rng.choice(self.words)
            if w not in self.link and rng.random() < 0.6:
                j = final_jong(w)
                w = rng.choices([object_of(w), toward(w), w + ("이" if j else "가"), w + rng.choice(self.tail)], [5, 1, 1, 2])[0]
            out.append(w)
        return " ".join([*out, rng.choice(self.actions)[0]]) + rng.choices([" 줘", " 주세요"], [8, 1])[0]

    def sample(self, rng: random.Random) -> str:
        if self.fixed and rng.random() < 0.15:
            return rng.choice(self.fixed)
        if rng.random() < 0.3:
            return self._free(rng)
        s = self._clause(rng)[0]
        if rng.random() < 0.3:
            a, b = self._clause(rng)
            if rng.random() < 0.2:
                s = rng.choice(self.verbs["edit"] + self.verbs["press"])[0]
            s = f"{a}서 {s}" if rng.random() < 0.6 else f"{b} {s}"
        return s + rng.choices([" 줘", " 주세요", ""], [8, 1, 1])[0]
