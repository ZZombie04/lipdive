"""LipDive 화면. 연습(내 입모양 익히기)과 실행(스카이다이브에 바로 지시)."""
from __future__ import annotations

import ctypes
import json
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QLineEdit, QMessageBox, QProgressBar, QPushButton, QStackedWidget, QVBoxLayout, QWidget)

from . import __version__
from .store import DATA, HOME, ROOT, Store

INK, SUB, LINE, BG, POINT = "#111113", "#6e6e73", "#e3e3e6", "#f5f5f7", "#0a66ff"
STATE = DATA / "settings.json"

QSS = f"""
QWidget {{ color:{INK}; font-size:14px; }}
QWidget#root {{ background:{BG}; }}
QFrame#card {{ background:#fff; border:1px solid {LINE}; border-radius:14px; }}
QPushButton {{ background:#fff; border:1px solid {LINE}; border-radius:10px; padding:9px 18px; }}
QPushButton:hover {{ border-color:#b9b9bf; }}
QPushButton:disabled {{ color:#b4b4b9; }}
QPushButton#main {{ background:{INK}; color:#fff; border-color:{INK}; font-weight:600; }}
QPushButton#main:disabled {{ background:#c9c9ce; border-color:#c9c9ce; }}
QPushButton#tab {{ border:none; background:transparent; color:{SUB}; padding:8px 14px; font-weight:600; font-size:15px; }}
QPushButton#tab:checked {{ color:{INK}; }}
QPushButton:focus {{ border-color:{POINT}; }}
QLabel#sub, QCheckBox {{ color:{SUB}; }}
QCheckBox::indicator {{ width:16px; height:16px; border:1px solid #b9b9c0; border-radius:5px; background:#fff; }}
QCheckBox::indicator:checked {{ border-color:{POINT}; background:{POINT}; image:url("{(ROOT / "assets" / "check.png").as_posix()}"); }}
QCheckBox::indicator:focus {{ border-color:{POINT}; }}
QLabel#prompt {{ font-size:34px; font-weight:700; }}
QLabel#live {{ font-size:26px; font-weight:700; }}
QProgressBar {{ background:{LINE}; border:none; border-radius:3px; max-height:6px; }}
QProgressBar::chunk {{ background:{POINT}; border-radius:3px; }}
QLineEdit {{ background:#fff; border:1px solid {LINE}; border-radius:10px; padding:9px 12px; }}
QLineEdit:focus {{ border-color:{POINT}; }}
QListWidget {{ background:transparent; border:none; outline:none; }}
QListWidget::item {{ padding:7px 2px; border-bottom:1px solid {LINE}; }}
QComboBox {{ background:#fff; border:1px solid {LINE}; border-radius:8px; padding:5px 10px; }}
QComboBox::drop-down {{ border:none; width:30px; }}
QComboBox::down-arrow {{ image:url("{(ROOT / "assets" / "down.png").as_posix()}"); width:12px; height:12px; }}
QComboBox QAbstractItemView {{ background:#fff; border:1px solid {LINE}; selection-background-color:{BG}; selection-color:{INK}; }}
"""


def settings() -> dict:
    try:
        return json.loads(STATE.read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(**kw):
    d = {**settings(), **kw}
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(d, ensure_ascii=False), "utf-8")


def quick(on: bool):
    """다른 프로그램이 CPU 를 꽉 쓰고 있어도 바로 반응하도록 우선순위를 한 단계 올린다. 익히는 동안에는 되돌린다."""
    if sys.platform == "win32":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x8000 if on else 0x20)


class Camera(QThread):
    """웹캠 → 얼굴 → 한마디 자르기. 장면은 저장하지 않고, 연습 때만 얼굴 아래쪽을 보관한다."""
    frame = Signal(object, float)
    event = Signal(str, object)
    gesture = Signal(str)
    trouble = Signal(str)

    def __init__(self, index=0):
        super().__init__()
        self.index, self.on = index, True
        self.active = False

    def run(self):
        from .face import FaceTracker
        from .segment import HeadGesture, Segmenter
        cap = cv2.VideoCapture(self.index, cv2.CAP_MSMF if sys.platform == "win32" else cv2.CAP_ANY)
        if not cap.isOpened():
            self.trouble.emit("카메라를 열 수 없습니다")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        tr, sg, hg = FaceTracker(), Segmenter(), HeadGesture()
        miss, last_partial, was = 0, 0.0, False
        while self.on:
            ok, img = cap.read()
            now = time.perf_counter()
            if not ok:
                miss += 1
                if miss > 60:
                    self.trouble.emit("카메라가 멈췄습니다")
                    break
                time.sleep(0.02)
                continue
            miss = 0
            f = tr(img, now)
            self.frame.emit(f, sg.energy)
            g = hg.push(f)
            if g:
                self.gesture.emit(g)
            if self.active != was:
                was = self.active
                sg.reset()
            if not self.active:
                continue
            ev, seg = sg.push(f)
            if ev == "speaking":
                # 입이 멈칫하면 곧 최종 판단이 온다. 그때는 도중 해독으로 자리를 차지하지 않는다.
                if now - last_partial > 0.22 and len(seg) > 14 and now - sg.last_move < 0.08:
                    last_partial = now
                    self.event.emit("partial", list(seg))
            elif ev:
                self.event.emit(ev, list(seg))
        cap.release()
        tr.close()

    def stop(self):
        self.on = False
        self.wait(4000)


class Brain(QObject):
    """해독 담당. 화면이 멈추지 않도록 따로 돌며, 늦은 중간 해독은 건너뛴다."""
    ready = Signal(str)
    result = Signal(object, float)
    trained = Signal(object)
    progress = Signal(float, str)
    failed = Signal(str)
    back = 0                                   # 멈춘 줄 알았는데 말이 이어진 횟수

    def __init__(self, store: Store):
        super().__init__()
        self.store, self.engine, self.warm = store, None, False
        self.q: queue.Queue = queue.Queue()
        self.guess = None                      # (토막 끝 시각, 결과): 입이 멈칫한 사이 미리 풀어 둔 답
        self.sent_to = 0.0                     # 여기까지는 이미 보냈다. 말이 이어져도 다시 보내지 않는다.
        self.token = 0
        self.screen = None                     # 앞에 있는 창의 단추 이름을 읽는 도우미
        threading.Thread(target=self._run, daemon=True).start()

    def put(self, kind, data=None):
        if kind in ("pause", "end", "start"):
            self.token += 1
        self.q.put((kind, data, self.token, self.back, time.perf_counter()))

    def watch(self, on):
        from .screen import Screen
        if on and self.screen is None:
            self.screen = Screen()
        elif not on and self.screen:
            self.screen.close()
            self.screen = None

    def _run(self):
        quick(True)
        sys.setswitchinterval(0.0002)          # 화면과 카메라 스레드를 기다리느라 판단이 두 배로 늦어지는 것을 막는다.
        try:
            from .engine import Engine
            self.engine = Engine(store=self.store)
            self.engine.warmup()
            self.warm = True
            self.watch(settings().get("screen", True))
            self.ready.emit("")
        except Exception as e:                 # 화면에 이유를 보여 주고 끝낸다.
            self.failed.emit(f"{type(e).__name__}: {e}")
            return
        self._loop()

    def _loop(self):
        from .segment import resample
        while True:
            kind, data, token, back, at = self.q.get()
            try:
                if kind in ("pause", "end"):
                    data = [f for f in data if f.t > self.sent_to]
                    if len(data) < 12:
                        self.guess = None
                        continue
                names = self.screen.recent() if self.screen else ()
                if kind == "commands":
                    self.engine.set_commands(data)
                    self.engine.warmup((64, 96))
                elif kind == "start":
                    self.guess = None
                    if self.screen:
                        self.screen.look()
                elif kind == "pause":
                    r = self.engine.final(*resample(data), stop=lambda: self.token > token + 1 or self.back > back, names=names)
                    if self.back > back:                   # 말이 이어졌으니 반쪽짜리 답은 버린다.
                        self.guess = None
                        continue
                    self.guess = (data[-1].t, r)
                    if r.action == "stop" or (r.action == "send" and r.whole):
                        self.guess, self.sent_to = None, data[-1].t
                        self.result.emit(r, time.perf_counter() - at)
                elif kind == "end":
                    g, self.guess = self.guess, None
                    if g and abs(g[0] - data[-1].t) < 0.08:
                        self.result.emit(g[1], time.perf_counter() - at)
                    else:
                        self.result.emit(self.engine.final(*resample(data), names=names), time.perf_counter() - at)
                elif kind == "train":
                    quick(False)
                    try:
                        self._train()
                    finally:
                        quick(True)
            except Exception as e:
                self.failed.emit(f"{type(e).__name__}: {e}")

    def _train(self):
        from . import adapt, vsr
        from .engine import BASE
        items = [(c.text, *c.load()) for c in self.store.all()]
        rep = adapt.train(items, vsr.load(BASE), self.engine.personal, self.engine, progress=self.progress.emit)
        self.engine.reload_personal()
        self.trained.emit(rep)


class Sender(QObject):
    """스카이다이브로 보내기. 멈추기는 줄을 서지 않는다."""
    done = Signal(str, object, float)
    state = Signal(bool, str)

    def __init__(self):
        super().__init__()
        from .skydive import Skydive
        self.sky = Skydive()
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        from .skydive import explain
        while True:
            op, text = self.q.get()
            t = time.perf_counter()
            if op == "connect":
                r = self.sky.connect()
                if r.get("ok") and not self.sky.status().get("running"):
                    self.sky.launch()
                self.state.emit(self.sky.connected, explain(r))
                continue
            r = self.sky.stop() if op == "stop" else self.sky.send(text)
            self.done.emit(text, r, time.perf_counter() - t)
            if not self.sky.connected:
                self.state.emit(False, explain(r))

    def connect_(self):
        self.q.put(("connect", ""))

    def send(self, text):
        self.q.put(("send", text))

    def stop(self):
        with self.q.mutex:                     # 아직 보내지 않은 지시는 버린다.
            self.q.queue.clear()
        self.q.put(("stop", "멈춤"))


class Mouth(QWidget):
    """입 둘레 화면과 움직임 막대."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(QSize(264, 300))
        self.img, self.e, self.note, self.talk = None, 0.0, "", False

    def show_frame(self, f, e, talk):
        self.e, self.talk = 0.7 * self.e + 0.3 * min(1.0, e / 0.16), talk
        self.note = ""
        if not f.found:
            self.img, self.note = None, "얼굴이 보이지 않습니다"
        else:
            rgb = cv2.cvtColor(cv2.flip(f.crop, 1), cv2.COLOR_BGR2RGB)
            self.img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format_RGB888).copy()
            if f.face_px < 70:
                self.note = "조금 더 가까이"
            elif f.light < 45:
                self.note = "조금 더 밝게"
            elif abs(f.yaw) > 20:
                self.note = "정면을 봐 주세요"
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        box = QRectF(1, 1, 262, 262)
        path = QPainterPath()
        path.addRoundedRect(box, 14, 14)
        p.fillPath(path, QColor("#1b1b1e"))
        if self.img is not None:
            p.save()
            p.setClipPath(path)
            p.drawImage(box, self.img)
            p.restore()
        p.setPen(QPen(QColor(POINT if self.talk else LINE), 2))
        p.drawPath(path)
        if self.note:
            p.setPen(QColor("#fff"))
            if self.img is not None:
                p.fillRect(QRectF(1, 228, 262, 36), QColor(0, 0, 0, 150))
            p.drawText(QRectF(1, 228, 262, 36) if self.img is not None else box, Qt.AlignCenter, self.note)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(LINE))
        p.drawRoundedRect(QRectF(1, 282, 262, 6), 3, 3)
        p.setBrush(QColor(POINT))
        p.drawRoundedRect(QRectF(1, 282, max(6.0, 262 * self.e), 6), 3, 3)


class Overlay(QWidget):
    """다른 창 위에 뜨는 자막. 초점을 뺏지 않고, 마우스가 통과하며, 화면 캡처에도 잡히지 않는다.

    캡처에서 빼는 까닭: 스카이다이브가 화면을 볼 때 이 자막을 지시로 오해하지 않게 하기 위해서다.
    """

    def __init__(self):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.text, self.kind = "", "live"
        self.timer = QTimer(self, singleShot=True, timeout=self.hide)

    def say(self, text, kind="live", ms=2500):
        if not text:
            return
        self.text, self.kind = text, kind
        fm = self._font()
        from PySide6.QtGui import QFontMetrics
        w = min(1100, QFontMetrics(fm).horizontalAdvance(text) + 96)
        g = QApplication.primaryScreen().availableGeometry()
        self.setGeometry(g.center().x() - w // 2, g.bottom() - 120, w, 64)
        if not self.isVisible():
            self.show()
            if sys.platform == "win32":
                ctypes.windll.user32.SetWindowDisplayAffinity(int(self.winId()), 0x11)
        self.update()
        self.timer.start(ms)

    def _font(self):
        f = QFont(self.font())
        f.setPixelSize(22)
        f.setWeight(QFont.DemiBold)
        return f

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(17, 17, 19, 235))
        p.drawRoundedRect(r, 32, 32)
        p.setBrush(QColor({"live": "#8e8e93", "ask": "#ffb020", "sent": POINT, "stop": "#ff453a"}.get(self.kind, "#8e8e93")))
        p.drawEllipse(QPointF(32, r.center().y()), 6, 6)
        p.setPen(QColor("#fff" if self.kind != "live" else "#d1d1d6"))
        p.setFont(self._font())
        p.drawText(r.adjusted(52, 0, -24, 0), Qt.AlignVCenter | Qt.AlignLeft, self.text)


def card(*children, row=False, margin=22):
    f = QFrame(objectName="card")
    l = (QHBoxLayout if row else QVBoxLayout)(f)
    l.setContentsMargins(margin, margin, margin, margin)
    l.setSpacing(14)
    for c in children:
        l.addStretch() if c is None else l.addWidget(c)
    return f


class Practice(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win, self.on, self.i, self.hold = win, False, 0, 0.0
        self.count = QLabel(objectName="sub")
        self.prompt = QLabel("", objectName="prompt", wordWrap=True, alignment=Qt.AlignCenter)
        self.note = QLabel("소리 내지 않고 평소처럼 말해 주세요", objectName="sub", alignment=Qt.AlignCenter)
        self.bar = QProgressBar(textVisible=False)
        self.start = QPushButton("시작", objectName="main", clicked=self.toggle)
        self.undo = QPushButton("방금 것 지우기", clicked=self.remove)
        self.learn = QPushButton("익히기", clicked=self.train)
        self.report = QLabel("", objectName="sub", wordWrap=True)
        top = card(self.count, None, self.prompt, self.note, None, self.bar)
        l = QVBoxLayout(self)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(14)
        l.addWidget(top, 1)
        r = QHBoxLayout()
        self.drop = QPushButton("이 지시 빼기", clicked=self.forget)
        self.field = QLineEdit(placeholderText="내 지시 추가", maxLength=30, returnPressed=self.add)
        self.plus = QPushButton("추가", clicked=self.add)
        for b in (self.start, self.undo, self.learn, self.drop):
            r.addWidget(b)
        r.addStretch()
        self.field.setFixedWidth(190)
        r.addWidget(self.field)
        r.addWidget(self.plus)
        l.addLayout(r)
        l.addWidget(self.report)
        self.refresh()
        f = win.personal / "report.json"
        if f.exists():
            self.show_report(json.loads(f.read_text("utf-8")))

    def refresh(self):
        have = self.win.store.all()
        n = {t: 0 for t in self.win.commands.practice}
        for c in have:
            if c.text in n:
                n[c.text] += 1
        self.last = have[-1] if have else None
        if min(n.values()) >= 1:                                   # 둘째 바퀴부터는 실제로 쓸 지시만 되풀이한다.
            n = {t: v for t, v in n.items() if t in self.win.commands.known or t.endswith("줘")} or n
        low = min(n.values())
        self.text = next(t for t in n if n[t] == low)              # 덜 찍은 문장부터
        done = sum(v > low for v in n.values())
        self.count.setText(f"{low + 1}바퀴  {done + 1} / {len(n)}")
        self.prompt.setText(self.text)
        self.bar.setMaximum(len(n))
        self.bar.setValue(done)
        self.undo.setEnabled(self.last is not None)
        self.drop.setVisible(self.text in self.win.commands.mine)
        self.learn.setEnabled(len(have) >= 24 and self.win.brain.warm)

    def toggle(self):
        self.on = not self.on
        self.start.setText("쉬기" if self.on else "시작")
        self.win.set_active(self.on)

    def segment(self, seg):
        if not self.on or time.time() < self.hold:
            return
        from .segment import resample
        n = len([c for c in self.text if c != " "])
        dur = seg[-1].t - seg[0].t
        if dur < 0.1 * n + 0.15:
            self.note.setText("너무 짧습니다. 다시 한번")
            return
        if dur > 0.55 * n + 2.0:
            self.note.setText("너무 깁니다. 다시 한번")
            return
        clip, geom = resample(seg)
        self.win.store.add(self.text, clip, geom)
        self.note.setText("좋습니다")
        self.hold = time.time() + 0.6           # 다음 문장을 읽을 틈
        self.refresh()

    def remove(self):
        if self.last:
            self.win.store.remove(self.last)
            self.refresh()

    def add(self):
        from . import hangul as H
        from .engine import save_mine
        t = H.clean(self.field.text())
        cmd = self.win.commands
        if len(t.replace(" ", "")) < 2:
            self.note.setText("한글로 두 글자 이상 넣어 주세요")
            return
        self.field.clear()
        if t in cmd.practice:
            self.note.setText("이미 있습니다")
            return
        near = next((x for x in cmd.texts if x != t and H.distance(x, t) <= 0.12), None)
        save_mine([t, *cmd.mine])
        self.win.reload_commands()
        self.note.setText(f"‘{near}’와 입모양이 비슷합니다" if near else "추가했습니다")

    def forget(self):
        from .engine import save_mine
        save_mine([t for t in self.win.commands.mine if t != self.text])
        self.win.reload_commands()

    def train(self):
        if self.on:
            self.toggle()
        for b in (self.learn, self.start, self.plus, self.field):
            b.setEnabled(False)
        self.win.brain.put("train")

    def on_progress(self, f, s):
        self.report.setText(f"{s}  {int(f * 100)}%")

    def on_trained(self, rep):
        for b in (self.start, self.plus, self.field):
            b.setEnabled(True)
        self.show_report(rep)
        self.refresh()

    def show_report(self, rep):
        from .engine import VERSION
        c = (rep.get("after") or {}).get("command")
        if not c or rep.get("version") != VERSION:  # 예전 방식으로 익힌 기록
            self.report.setText("익히기를 다시 눌러 주세요")
            return
        out = [f"{name} {x['top1'] * 100:.0f}%, 세 후보 안 {x['top3'] * 100:.0f}%"
               for name, x in (("연습한 지시", rep["after"].get("practiced")), ("처음 하는 지시", rep["after"].get("unseen"))) if x]
        out.append("바로 보내기 켜짐" if rep.get("auto", 1.01) <= 1 else "보내기 전 확인")
        self.report.setText("   |   ".join(out))


class Run(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win, self.pending = win, None
        self.live = QLabel("", objectName="live", wordWrap=True, alignment=Qt.AlignCenter)
        self.opts = [QPushButton("", clicked=lambda _=False, k=k: self.pending and self.pick(self.slots[k])) for k in range(3)]
        self.opts[0].setObjectName("main")
        self.log = QListWidget()
        self.sky = QLabel("스카이다이브 연결 안 됨", objectName="sub")
        self.link = QPushButton("연결", clicked=win.sender.connect_)
        self.go = QPushButton("듣기 시작", objectName="main", clicked=win.toggle_listen, enabled=False)
        self.stop = QPushButton("멈춤", clicked=win.stop_all)
        self.keep = QCheckBox("확인한 말을 연습 녹화로 저장", checked=bool(settings().get("keep")))
        self.keep.toggled.connect(lambda on: save_settings(keep=on))
        self.look = QCheckBox("화면 단추 이름 보기", checked=settings().get("screen", True))
        self.look.toggled.connect(lambda on: (save_settings(screen=on), win.brain.warm and win.brain.watch(on)))
        l = QVBoxLayout(self)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(14)
        head = QHBoxLayout()
        head.addWidget(self.go)
        head.addWidget(self.stop)
        head.addStretch()
        head.addWidget(self.sky)
        head.addWidget(self.link)
        l.addLayout(head)
        box = card(None, self.live, *self.opts, None)
        l.addWidget(box, 3)
        l.addWidget(card(self.log, margin=14), 2)
        foot = QHBoxLayout()
        foot.addWidget(self.keep)
        foot.addWidget(self.look)
        foot.addStretch()
        l.addLayout(foot)
        self.ask_timer = QTimer(self, singleShot=True, timeout=self.clear)
        self.clear()

    def clear(self):
        self.pending = None
        for b in self.opts:
            b.hide()

    def ask(self, r, at=0):
        """at: 지금 묻고 있는 후보. 고개를 저으면 다음 후보로 넘어간다."""
        self.pending, self.at = r, at
        self.live.setText(r.options[at][0])
        rest = [k for k in range(len(r.options)) if k != at]
        self.slots = [at, *rest]
        for b, k in zip(self.opts, self.slots):
            b.setText("보내기" if k == at else r.options[k][0])
            b.show()
        self.ask_timer.start(9000)
        self.win.overlay.say(f"{r.options[at][0]}   끄덕이면 보내기", "ask", 9000)

    def pick(self, k):
        if self.pending and k < len(self.pending.options):
            t, take = self.pending.options[k][0], self.pending.take
            self.clear()
            if self.keep.isChecked() and take and take[1] is not None:      # 맞다고 확인한 말은 연습 녹화가 된다.
                self.win.store.add(t, *take)
                self.win.practice.refresh()
            self.win.send(t)

    def nod(self, g):
        if not self.pending:
            return
        if g == "yes":
            self.pick(self.at)
        elif self.at + 1 < len(self.pending.options):
            self.ask(self.pending, self.at + 1)
        else:
            self.clear()
            self.live.setText("")
            self.win.overlay.say("취소", "live", 900)

    def add_log(self, text, right=""):
        it = QListWidgetItem(f"{time.strftime('%H:%M:%S')}   {text}" + (f"   {right}" if right else ""))
        self.log.insertItem(0, it)
        while self.log.count() > 200:
            self.log.takeItem(200)


class Window(QWidget):
    HOTKEY = 0x4C44

    def __init__(self):
        super().__init__(objectName="root")
        from .engine import PERSONAL, Commands
        self.setWindowTitle("LipDive")
        self.resize(980, 620)
        self.personal = PERSONAL
        self.personal.mkdir(parents=True, exist_ok=True)
        self.commands, self.store = Commands(), Store()
        self.brain, self.sender, self.overlay = Brain(self.store), Sender(), Overlay()
        self.listening = self.talking = False
        self.mouth = Mouth()
        self.status = QLabel("준비 중", objectName="sub", wordWrap=True)
        self.cam_box = QComboBox()
        self.cam_box.addItems([f"카메라 {i + 1}" for i in range(4)])
        self.cam_box.setCurrentIndex(settings().get("camera", 0))
        self.cam_box.currentIndexChanged.connect(self.change_camera)
        self.practice, self.run_ = Practice(self), Run(self)
        self.pages = QStackedWidget()
        self.pages.addWidget(self.practice)
        self.pages.addWidget(self.run_)
        tabs, g = QHBoxLayout(), QButtonGroup(self)
        self.tabs = []
        for i, n in enumerate(("연습", "실행")):
            b = QPushButton(n, objectName="tab", checkable=True)
            g.addButton(b, i)
            tabs.addWidget(b)
            self.tabs.append(b)
        tabs.addStretch()
        g.idClicked.connect(self.go_page)
        left = QVBoxLayout()
        left.setSpacing(12)
        left.addWidget(self.mouth)
        left.addWidget(self.status)
        left.addStretch()
        left.addWidget(self.cam_box)
        body = QHBoxLayout()
        body.setSpacing(22)
        body.addLayout(left)
        body.addWidget(self.pages, 1)
        l = QVBoxLayout(self)
        l.setContentsMargins(24, 14, 24, 24)
        l.addLayout(tabs)
        l.addLayout(body, 1)

        b = self.brain
        b.ready.connect(self.on_ready)
        b.failed.connect(self.on_failed)
        b.result.connect(self.on_result)
        b.progress.connect(self.practice.on_progress)
        b.trained.connect(self.practice.on_trained)
        self.sender.done.connect(self.on_done)
        self.sender.state.connect(self.on_state)
        self.cam = None
        self.change_camera(self.cam_box.currentIndex())
        self.go_page(1 if (self.personal / "adapter.pt").exists() else 0)
        if sys.platform == "win32":                 # Ctrl+Alt+L: 듣기 켜고 끄기
            ctypes.windll.user32.RegisterHotKey(int(self.winId()), self.HOTKEY, 0x4000 | 0x1 | 0x2, ord("L"))

    def reload_commands(self):
        from .engine import Commands
        self.commands = Commands()
        self.practice.refresh()
        self.brain.put("commands", self.commands)

    # ── 카메라 ──
    def change_camera(self, i):
        if self.cam:
            self.cam.stop()
        save_settings(camera=i)
        self.cam = Camera(i)
        self.cam.frame.connect(self.on_frame)
        self.cam.event.connect(self.on_event)
        self.cam.gesture.connect(self.run_.nod)
        self.cam.trouble.connect(self.on_failed)
        self.cam.start()

    def on_frame(self, f, e):
        self.mouth.show_frame(f, e, self.talking)

    def set_active(self, on):
        self.cam.active = on
        self.talking = False

    def go_page(self, i):
        self.tabs[i].setChecked(True)
        self.pages.setCurrentIndex(i)
        if i == 1 and self.practice.on:
            self.practice.toggle()
        if i == 0 and self.listening:
            self.toggle_listen()

    # ── 흐름 ──
    def on_event(self, kind, seg):
        self.talking = kind in ("start", "partial", "pause", "again")
        if kind == "again":
            self.brain.back += 1
            return
        if self.pages.currentIndex() == 0:
            if kind == "end":
                self.practice.segment(seg)
            return
        if kind == "partial":                       # 말하는 도중의 글은 틀린 것이 많아 보여 주지 않는다.
            return
        if kind == "start":
            self.run_.clear()
            self.run_.live.setText("…")
            self.overlay.say("…", "live", 12000)
        if kind == "drop":
            self.run_.live.setText("")
            self.overlay.hide()
        else:
            self.brain.put(kind, seg)

    def on_result(self, r, sec):
        if not self.listening:
            return
        if r.action == "stop":
            self.stop_all()
        elif r.action == "send":
            self.send(r.text)
        elif r.action == "confirm":
            self.run_.ask(r)
        else:
            self.run_.live.setText("")
            self.overlay.say("다시 한번", "live", 1000)

    def send(self, text):
        self.run_.live.setText(text)
        self.overlay.say(text, "sent")
        if self.sender.sky.connected:
            self.sender.send(text)
        else:
            self.run_.add_log(text, "연결 안 됨")

    def stop_all(self):
        self.run_.clear()
        self.overlay.say("멈춤", "stop", 1200)
        self.sender.stop()

    def on_done(self, text, r, sec):
        from .skydive import explain
        self.run_.add_log(text, f"{sec * 1000:.0f}ms" if r.get("ok") else explain(r))
        if not r.get("ok"):
            self.overlay.say(explain(r), "stop", 2500)

    def on_state(self, ok, why):
        self.run_.sky.setText("스카이다이브 연결됨" if ok else (why or "스카이다이브 연결 안 됨"))
        self.run_.link.setVisible(not ok)

    def toggle_listen(self):
        if not self.listening and not self.brain.warm:
            return
        self.listening = not self.listening
        if self.listening and self.pages.currentIndex() != 1:
            self.go_page(1)
        self.set_active(self.listening)
        self.run_.go.setText("듣기 끝내기" if self.listening else "듣기 시작")
        self.overlay.say("듣는 중" if self.listening else "쉬는 중", "live", 1000)

    def on_ready(self, _):
        self.status.setText("")
        self.run_.go.setEnabled(True)
        self.practice.refresh()

    def on_failed(self, m):
        self.status.setText(m)
        for b in (self.practice.start, self.practice.plus, self.practice.field):
            b.setEnabled(True)

    def nativeEvent(self, kind, msg):
        if kind == b"windows_generic_MSG":
            m = ctypes.wintypes.MSG.from_address(int(msg))
            if m.message == 0x0312 and m.wParam == self.HOTKEY:
                self.toggle_listen()
                return True, 0
        return super().nativeEvent(kind, msg)

    def closeEvent(self, e):
        self.cam.stop()
        self.brain.watch(False)
        self.sender.sky.close()
        self.overlay.close()
        super().closeEvent(e)


def check() -> int:
    """설치 확인. 카메라와 창 없이 모든 부품을 한 번씩 실제로 돌린다."""
    from . import engine, face, vsr
    from .skydive import EXE
    t = time.perf_counter()
    if not EXE.exists():
        raise FileNotFoundError(EXE)
    engine.Commands()
    tr = face.FaceTracker()
    tr(np.zeros((480, 640, 3), np.uint8), 0.0)
    tr.close()
    e = engine.Engine()
    clip = np.random.default_rng(0).integers(0, 255, (75, 144, 144, 3), np.uint8)
    e.final(clip)
    a = time.perf_counter()
    e.final(clip, stop=lambda: True)
    print(f"LipDive {__version__}  {e.dev}  준비 {a - t:.1f}초  2.5초 분량 {(time.perf_counter() - a) * 1000:.0f}ms")
    return 0


def main():
    import ctypes.wintypes  # noqa: F401  (nativeEvent 에서 쓴다)
    os.environ.setdefault("GLOG_minloglevel", "2")
    if "--check" in sys.argv:
        return check()
    if sys.stderr is None:                      # 창만 있는 실행에서는 오류를 파일에 남긴다.
        HOME.mkdir(parents=True, exist_ok=True)
        sys.stderr = sys.stdout = open(HOME / "log.txt", "w", encoding="utf-8", buffering=1)
    if sys.platform == "win32":
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("AIrichssam.LipDive")
        mutex = ctypes.windll.kernel32.CreateMutexW(None, False, "LipDive.Single")
        if mutex and ctypes.windll.kernel32.GetLastError() == 183:
            return 0
    app = QApplication(sys.argv)
    app.setApplicationName("LipDive")
    app.setApplicationVersion(__version__)
    fam = next((f for f in ("Pretendard", "Pretendard Variable", "맑은 고딕", "Malgun Gothic") if f in QFontDatabase.families()), "")
    if fam:
        app.setFont(QFont(fam))
    app.setStyleSheet(QSS)
    if settings().get("consent") != 2:
        m = QMessageBox(QMessageBox.NoIcon, "LipDive", "웹캠으로 입모양을 읽습니다.\n연습할 때 찍는 얼굴 아래쪽 영상은 이 PC에만 저장됩니다.\n"
                        "말할 때 앞에 있는 창의 단추와 메뉴 이름을 읽습니다. 저장하거나 밖으로 보내지 않습니다.")
        ok = m.addButton("동의", QMessageBox.AcceptRole)
        m.addButton("닫기", QMessageBox.RejectRole)
        m.exec()
        if m.clickedButton() is not ok:
            return 0
        save_settings(consent=2)
    w = Window()
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
