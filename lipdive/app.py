"""LipDive 화면. 연습(내 입모양 익히기)과 실행(스카이다이브에 바로 지시)."""
from __future__ import annotations

import ctypes
import json
import os
import queue
import random
import sys
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter, QPainterPath, QPen, QShortcut, QKeySequence
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QLineEdit, QMessageBox, QProgressBar, QPushButton, QStackedWidget, QVBoxLayout, QWidget)

from . import __version__, astra
from .store import DATA, HOME, ROOT, Store

INK, SUB, LINE, BG, POINT = "#152640", "#465977", "#d4dfea", "#f1f5fa", "#185ace"
STATE = DATA / "settings.json"

QSS = f"""
QWidget {{ color:{INK}; font-size:14px; }}
QWidget#root {{ background:{BG}; }}
QFrame#card {{ background:#fff; border:1px solid {LINE}; border-radius:14px; }}
QPushButton {{ background:#fff; border:1px solid {LINE}; border-radius:10px; padding:9px 14px; }}
QPushButton:hover {{ border-color:#b9b9bf; }}
QPushButton:disabled {{ color:#b4b4b9; }}
QPushButton#main {{ background:{POINT}; color:#fff; border-color:{POINT}; font-weight:600; }}
QPushButton#main:hover {{ background:#134ba9; }}
QPushButton#stop {{ color:#b33537; border-color:#ebcacc; }}
QPushButton#stop:hover {{ background:#fff1f1; }}
QPushButton#small {{ border:none; color:{SUB}; padding:4px 8px; }}
QLabel#brand {{ font-size:24px; font-weight:800; }}
QLabel#section {{ font-size:15px; font-weight:700; }}
QLabel#accent {{ color:{POINT}; font-weight:600; }}
QLabel#device {{ color:#006552; background:#daf3ea; padding:6px 10px; border-radius:8px; font-weight:600; }}
QPushButton#main:focus, QPushButton#tab:focus, QPushButton:focus, QComboBox:focus {{ border:2px solid #102747; }}
QPushButton#main:disabled {{ background:#c9c9ce; border-color:#c9c9ce; }}
QPushButton#tab {{ border:none; background:transparent; color:{SUB}; padding:8px 14px; font-weight:600; font-size:15px; }}
QPushButton#tab:checked {{ color:{POINT}; background:#fff; }}

QLabel#sub, QCheckBox {{ color:{SUB}; }}
QCheckBox:disabled {{ color:#69768a; }}
QScrollBar:vertical {{ background:transparent; width:7px; }}
QScrollBar::handle:vertical {{ background:#c5d1e1; min-height:24px; border-radius:3px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
QCheckBox::indicator {{ width:16px; height:16px; border:1px solid #b9b9c0; border-radius:5px; background:#fff; }}
QCheckBox::indicator:checked {{ border-color:{POINT}; background:{POINT}; image:url("{(ROOT / "assets" / "check.png").as_posix()}"); }}
QCheckBox::indicator:focus {{ border-color:{POINT}; }}
QLabel#prompt {{ font-size:36px; font-weight:700; }}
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
        self.slow = False
        self.gesture_since = 0.0
        self.since = 0.0

    def run(self):
        from .face import FaceTracker
        from .segment import HeadGesture, Segmenter
        cap = cv2.VideoCapture(self.index, cv2.CAP_MSMF if sys.platform == "win32" else cv2.CAP_ANY)
        if not cap.isOpened():
            cap.release()
            self.trouble.emit("카메라를 열 수 없습니다")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        try:
            self._capture(cap, FaceTracker(), Segmenter(), HeadGesture())
        except Exception as e:
            self.trouble.emit(f"영상 처리 실패 ({type(e).__name__})")
        finally:
            cap.release()

    def _capture(self, cap, tr, sg, hg):
        miss, gesture_since, since = 0, 0.0, 0.0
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
            if self.gesture_since != gesture_since:
                gesture_since = self.gesture_since
                hg.reset()
            if gesture_since and now > gesture_since:
                g = hg.push(f)
                if g:
                    self.gesture.emit(g)
            if self.since != since:
                since = self.since
                sg.reset()
                sg.end_s = 0.95 if self.slow else 0.55
            if self.active and now >= since:
                ev, seg = sg.push(f)
                if ev and ev != "speaking":
                    self.event.emit(ev, list(seg))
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
    tested = Signal(object, float)
    session = 0
    fast = False
    back = 0                                   # 멈춘 줄 알았는데 말이 이어진 횟수

    def __init__(self, store: Store):
        super().__init__()
        self.store, self.engine, self.warm = store, None, False
        self.q: queue.Queue = queue.Queue()
        self.guess = None                      # (토막 끝 시각, 결과): 입이 멈칫한 사이 미리 풀어 둔 답
        self.sent_to = 0.0                     # 여기까지는 이미 보냈다. 말이 이어져도 다시 보내지 않는다.
        self.early = False
        self.screen = None                     # 앞에 있는 창의 단추 이름을 읽는 도우미
        threading.Thread(target=self._run, daemon=True).start()

    def cancel(self):
        self.session += 1
        self.guess = None

    def put(self, kind, data=None):
        if kind in ("start", "test"):
            self.cancel()
        self.q.put((kind, data, self.back, time.perf_counter(), self.session))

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
            kind, data, back, at, session = self.q.get()
            if session != self.session and kind not in ("train", "commands"):
                continue

            def emit(r, started):
                if session == self.session:
                    r.session = session
                    self.result.emit(r, time.perf_counter() - started)

            try:
                if kind in ("pause", "end"):
                    data = [f for f in data if f.t > self.sent_to]
                    if len(data) < 6:
                        self.guess = None
                        continue
                screen = self.screen
                names = screen.recent() if screen and not self.fast else ()
                opts = {"quick": True} if self.fast else {}
                if kind == "commands":
                    self.engine.set_commands(data)
                elif kind == "test":
                    r = self.engine.final(*resample(data), stop=lambda: session != self.session)
                    if session == self.session:
                        r.session, r.take = session, None
                        self.tested.emit(r, time.perf_counter() - at)
                elif kind == "start":
                    self.guess = None
                    if screen and not self.fast:
                        screen.look()
                elif kind == "pause":
                    if self.back > back:
                        continue
                    r = self.engine.final(*resample(data), stop=lambda: session != self.session or self.back > back, names=names, **opts)
                    if session != self.session or self.back > back:  # 말이 이어졌으니 반쪽짜리 답은 버린다.
                        self.guess = None
                        continue
                    self.guess = (data[-1].t, r, at, session, back)
                    if r.action == "stop" or (self.early and r.action == "send" and r.whole):
                        self.guess, self.sent_to = None, data[-1].t
                        emit(r, at)
                elif kind == "end":
                    g, self.guess = self.guess, None
                    if g and g[3:] == (session, back) and abs(g[0] - data[-1].t) < 0.08:
                        emit(g[1], g[2])
                    else:
                        emit(self.engine.final(*resample(data), names=names, **opts), at)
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
        if rep["adopted"]:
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
                try:
                    r = self.sky.connect()
                    if r.get("ok") and not self.sky.status().get("running") and not self.sky.launch():
                        self.sky.close()
                        r = {"error": "not_running"}
                except (OSError, AttributeError):
                    self.sky.close()
                    r = {"error": "not_running"}
                self.state.emit(self.sky.connected, explain(r))
                continue
            try:
                r = self.sky.stop() if op == "stop" else self.sky.send(text)
            except OSError:
                r = {"error": "not_running"}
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


def row_of(*children):
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(10)
    for child in children:
        if child is None:
            layout.addStretch()
        else:
            layout.addWidget(child)
    return row


class Practice(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win, self.on, self.hold = win, False, 0.0
        self.busy = self.waiting = False
        self.review, self.quiz, self.ranks = [], [], []
        self.course = QComboBox(accessibleName="연습 과정")
        self.course.addItems(["전체 연습", "기초 24문장", "다시 연습", "실력 확인"])
        self.course.currentIndexChanged.connect(self.change_course)
        self.count = QLabel(objectName="accent")
        self.prompt = QLabel("", objectName="prompt", wordWrap=True, alignment=Qt.AlignCenter)
        self.note = QLabel("시작을 누르고 소리 없이 말해 보세요", objectName="sub", alignment=Qt.AlignCenter, wordWrap=True)
        self.bar = QProgressBar(textVisible=False, accessibleName="연습 진행률")
        self.start = QPushButton("연습 시작", objectName="main", clicked=self.toggle)
        self.undo = QPushButton("방금 녹화 지우기", clicked=self.remove)
        self.learn = QPushButton("익히기", clicked=self.train)
        self.report = QLabel("", objectName="sub", wordWrap=True)
        self.total = QLabel(objectName="sub")
        top = card(row_of(self.course, None, self.count), self.bar, None, self.prompt, self.note, None,
                   row_of(self.start, self.undo, None, self.total, self.learn))
        l = QVBoxLayout(self)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(14)
        l.addWidget(top, 1)
        self.drop = QPushButton("이 지시 빼기", clicked=self.forget)
        self.field = QLineEdit(placeholderText="예) 출석부 열어 줘", accessibleName="내 지시 추가", maxLength=30, returnPressed=self.add)
        self.plus = QPushButton("추가", clicked=self.add)
        l.addWidget(card(row_of(QLabel("내 지시", objectName="section"), self.field, self.plus, self.drop),
                         self.report, margin=18))
        self.refresh()
        f = win.personal / "report.json"
        if f.exists():
            self.show_report(json.loads(f.read_text("utf-8")))

    @property
    def testing(self):
        return self.course.currentIndex() == 3

    def change_course(self):
        if self.on:
            self.toggle()
        self.quiz, self.ranks = [], []
        self.note.setText(["소리 없이 평소 속도로 말해 주세요", "초성 19개와 모음 21개를 골고루 연습합니다",
                           "익히기에서 헷갈린 지시를 먼저 연습합니다", "새로 말한 지시를 채점합니다. 저장하거나 전송하지 않습니다"][self.course.currentIndex()])
        self.refresh()

    def refresh(self):
        cmd = self.win.commands
        have = self.win.store.all()
        self.last = have[-1] if have else None
        self.total.setText(f"녹화 {len(have)}개")
        self.undo.setEnabled(bool(have) and not self.testing and not self.busy)
        self.learn.setEnabled(len(have) >= 24 and self.win.brain.warm and not self.busy and not self.testing)
        if not self.report.text() or self.report.text().startswith("개인 학습"):
            self.report.setText("개인 학습을 시작하려면 녹화가 24개 필요합니다." if len(have) < 24 else "개인 학습 준비 완료. 익히기를 눌러 보세요.")
        self.start.setEnabled(not self.busy and (not self.testing or self.win.brain.warm))
        if self.testing:
            if not self.quiz:
                pool = [t for t in cmd.practice if t in cmd.known and not cmd.is_stop(t)] or cmd.texts
                self.quiz = random.sample(pool, min(10, len(pool)))
            done = len(self.ranks)
            self.set_prompt(self.quiz[done] if done < len(self.quiz) else "실력 확인 완료", done, len(self.quiz))
            return
        course = self.course.currentIndex()
        texts = cmd.practice
        if course == 1:
            texts = [t for t in texts if t not in cmd.mine][:24] or texts
        if course == 2:
            texts = [t for t in self.review if t in cmd.known or t in cmd.practice]
            if not texts:
                self.set_prompt("다시 연습할 지시가 없어요", 0, 0)
                self.start.setEnabled(False)
                return
        n = dict.fromkeys(texts, 0)
        for c in have:
            if c.text in n:
                n[c.text] += 1
        if min(n.values()) >= 1 and course == 0:
            n = {t: v for t, v in n.items() if t in cmd.known or t.endswith("줘")} or n
        low = min(n.values())
        self.set_prompt(min(n, key=n.get), sum(v > low for v in n.values()), len(n), low + 1)

    def set_prompt(self, text, done, size, lap=None):
        self.text = text
        prefix = f"{lap}바퀴  " if lap else ""
        self.count.setText(f"{prefix}{min(done + 1, size)} / {size}" if size else "")
        self.prompt.setText(text)
        self.bar.setRange(0, max(size, 1))
        self.bar.setValue(done)
        self.drop.setVisible(not self.testing and text in self.win.commands.mine)

    def toggle(self):
        self.on = not self.on
        self.waiting = False
        if self.on and self.testing and len(self.ranks) == len(self.quiz):
            self.quiz, self.ranks = [], []
            self.refresh()
        self.start.setText("쉬기" if self.on else "연습 시작")
        if self.on:
            self.note.setText("입모양으로 말한 뒤 잠시 멈춰 주세요")
        self.win.set_active(self.on)

    def segment(self, seg):
        if not self.on or self.waiting or time.monotonic() < self.hold:
            return
        from .segment import quality, resample
        reason = quality(seg)
        if reason:
            self.note.setText(reason)
            return
        if self.testing:
            self.waiting = True
            self.note.setText("입모양을 읽고 있어요")
            self.win.brain.put("test", seg)
            return
        n = len(self.text.replace(" ", ""))
        dur = seg[-1].t - seg[0].t
        if dur < 0.1 * n + 0.15 or dur > 0.55 * n + 2.0:
            self.note.setText("문장 길이와 맞지 않아요. 다시 말해 주세요")
            return
        clip, geom = resample(seg)
        self.win.store.add(self.text, clip, geom)
        self.note.setText("저장했어요. 다음 문장을 말해 주세요")
        self.hold = time.monotonic() + 0.6
        self.refresh()
        if self.course.currentIndex() in (1, 2) and self.bar.value() == 0:
            self.toggle()
            self.note.setText("한 바퀴를 마쳤어요. 잠시 쉬어도 됩니다")

    def tested(self, result, sec):
        if not self.waiting or not self.on or result.session != self.win.brain.session:
            return
        self.waiting = False
        plain = self.win.brain.engine.grammar.plain
        names = [plain(t) for t, _ in result.options]
        target = plain(self.text)
        self.ranks.append(names.index(target) + 1 if target in names else 0)
        self.hold = time.monotonic() + 0.8
        self.refresh()
        if len(self.ranks) == len(self.quiz):
            self.toggle()
        self.note.setText(f"첫 후보 {self.ranks.count(1)}회  ·  세 후보 안 {sum(bool(r) for r in self.ranks)}회  /  {len(self.ranks)}회\n"
                          f"방금 읽은 말   {result.text}   ·   {sec * 1000:.0f} ms")

    def remove(self):
        if self.last and not self.testing:
            self.win.store.remove(self.last)
            self.refresh()
            self.note.setText("마지막 녹화를 지웠어요")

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
        if self.on:
            self.toggle()
        self.course.setCurrentIndex(0)
        near = next((x for x in cmd.texts if x != t and H.distance(x, t) <= 0.12), None)
        save_mine([t, *cmd.mine])
        self.win.reload_commands()
        self.note.setText(f"‘{near}’와 입모양이 비슷합니다" if near else "추가했습니다")

    def forget(self):
        from .engine import save_mine
        if self.on:
            self.toggle()
        save_mine([t for t in self.win.commands.mine if t != self.text])
        self.win.reload_commands()

    def set_busy(self, busy):
        self.busy = busy
        for b in (self.start, self.plus, self.field, self.drop, self.course, self.win.run_.go):
            b.setEnabled(not busy)
        self.refresh()

    def train(self):
        if self.on:
            self.toggle()
        self.set_busy(True)
        self.report.setText("녹화를 준비하고 있어요")
        self.win.brain.put("train")

    def on_progress(self, f, s):
        self.report.setText(f"{s}  {int(f * 100)}%")

    def on_trained(self, rep):
        self.show_report(rep)
        self.set_busy(False)

    def show_report(self, rep):
        from .engine import VERSION
        c = (rep.get("after") or {}).get("command")
        if not c or rep.get("version") != VERSION:
            self.report.setText("익히기를 다시 눌러 주세요")
            return
        self.review = rep.get("review", [])
        out = [f"{name} {x['top1'] * 100:.0f}%, 세 후보 안 {x['top3'] * 100:.0f}%"
               for name, x in (("연습한 지시", rep["after"].get("practiced")), ("처음 하는 지시", rep["after"].get("unseen"))) if x]
        if not rep.get("adopted", True):
            out.append("기존 모델 유지")
        else:
            out.append("자동 전송 가능" if rep.get("auto", 1.01) <= 1 else "보내기 전 확인")
        self.report.setText("   |   ".join(out))


class Run(QWidget):
    reviewed = Signal(int, object, str)
    checked = Signal(bool, str)

    def __init__(self, win):
        super().__init__()
        self.win, self.pending = win, None
        self.request = 0
        self.reviewing = False
        self.deferred = None
        self.provider = QComboBox(accessibleName="Astra 연결 방식")
        self.provider.addItem("ChatGPT · Codex", astra.DESKTOP)
        self.provider.addItem("OpenAI API", astra.API)
        self.probe = QPushButton("연결 검사", clicked=self.check_astra)
        self.connection = QLabel("선택 기능", objectName="sub")
        self.provider.currentIndexChanged.connect(self.provider_changed)
        self.checked.connect(self.checked_astra)
        self.live = QLabel("", objectName="live", wordWrap=True, alignment=Qt.AlignCenter)
        self.hint = QLabel("", objectName="sub", alignment=Qt.AlignCenter, wordWrap=True)
        self.timing = QLabel("", objectName="accent")
        self.opts = [QPushButton("", clicked=lambda _=False, k=k: self.choose(k)) for k in range(3)]
        self.opts[0].setObjectName("main")
        self.dismiss = QPushButton("취소  Esc", clicked=self.clear)
        self.astra = QPushButton("Astra로 다시 보기", clicked=self.review)
        self.astra.setToolTip("선택한 경로로 이번 입모양과 후보만 보냅니다. 매번 먼저 묻습니다.")
        self.reveal = QPushButton("후보 직접 보기", clicked=self.show_deferred)
        self.reviewed.connect(self.on_review)
        for i, b in enumerate(self.opts):
            b.setShortcut(QKeySequence(f"Alt+{i + 1}"))
            b.setToolTip(f"Alt+{i + 1}")
        QShortcut(QKeySequence("Esc"), self, activated=self.clear)
        self.log = QListWidget(accessibleName="이번 실행 기록")
        self.log.setMinimumHeight(50)
        self.sky = QLabel("스카이다이브 연결 안 됨", objectName="sub")
        self.link = QPushButton("연결", clicked=win.sender.connect_)
        self.go = QPushButton("인식 시작", objectName="main", clicked=win.toggle_listen, enabled=False)
        self.go.setToolTip("Ctrl+Alt+L")
        self.stop = QPushButton("작업 멈춤", objectName="stop", clicked=win.stop_all)
        self.mode = QComboBox(accessibleName="인식 범위")
        self.mode.addItems(["일반 인식", "빠른 인식"])
        self.mode.setToolTip("빠른 인식에서는 등록한 지시만 비교하고 보낼 때 항상 묻습니다.")
        self.mode.setCurrentIndex(int(bool(settings().get("fast"))))
        self.mode.currentIndexChanged.connect(self.mode_changed)
        self.keep = QCheckBox("확인한 영상 저장", checked=bool(settings().get("keep")))
        self.keep.setToolTip("직접 선택한 문장과 입 주변 영상을 이 PC의 연습 자료로 저장합니다.")
        self.keep.toggled.connect(lambda on: save_settings(keep=on))
        self.look = QCheckBox("화면 단추 참고", checked=settings().get("screen", True))
        self.look.toggled.connect(lambda on: (save_settings(screen=on), win.brain.warm and win.brain.watch(on)))
        self.gestures = QCheckBox("고개로 선택", checked=settings().get("gestures", True))
        self.gestures.toggled.connect(self.gesture_changed)
        self.auto = QCheckBox("자동 전송", checked=False, enabled=False)
        self.auto.toggled.connect(lambda on: setattr(win.brain, "early", on and not win.slow.isChecked()))
        self.auto.setToolTip("익히기 기준을 통과한 경우 일부 지시만 바로 보냅니다. 앱을 다시 켜면 해제됩니다.")
        l = QVBoxLayout(self)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(12)
        l.addWidget(row_of(self.mode, self.go, self.stop, None, self.sky, self.link))
        tools = row_of(self.timing, None, self.reveal, self.astra, self.dismiss)
        box = card(tools, None, self.live, self.hint, *self.opts, None, margin=16)
        box.layout().setSpacing(8)
        l.addWidget(box, 3)
        log_head = row_of(QLabel("이번 실행 기록", objectName="section"), None,
                          QPushButton("비우기", objectName="small", clicked=self.log.clear))
        history = card(log_head, self.log, margin=14)
        history.layout().setSpacing(4)
        l.addWidget(history, 1)
        l.addWidget(card(row_of(QLabel("GPT-6.3 Astra", objectName="section"), self.connection,
                                 None, self.provider, self.probe), margin=10))
        l.addWidget(row_of(self.gestures, self.look, self.keep, self.auto, None))
        self.ask_timer = QTimer(self, singleShot=True, timeout=self.clear)
        self.clear()

    def mode_changed(self):
        fast = bool(self.mode.currentIndex())
        self.win.brain.fast = fast
        self.look.setEnabled(not fast)
        self.auto.setChecked(False)
        engine = self.win.brain.engine
        self.auto.setEnabled(bool(not fast and engine and engine.w.auto <= 1))
        save_settings(fast=fast)
        self.clear()

    def gesture_changed(self, on):
        save_settings(gestures=on)
        if self.pending:
            self.ask(self.pending, self.at)

    def clear(self):
        self.request += 1
        self.ask_timer.stop()
        if self.pending or self.deferred:
            self.win.overlay.hide()
        self.pending = self.deferred = None
        cam = getattr(self.win, "cam", None)
        if cam:
            cam.gesture_since = 0
        for b in (*self.opts, self.reveal, self.dismiss, self.astra):
            b.hide()
        self.live.setText("입모양으로 말해 주세요" if self.win.listening else "인식을 시작해 보세요")
        self.hint.setText("등록된 지시만 읽고 전송 전에 확인합니다" if self.mode.currentIndex() else "연결하지 않고도 인식 결과를 확인할 수 있어요")
        self.timing.clear()

    def defer(self, result):
        self.clear()
        self.deferred = result
        self.live.setText("다시 말해 주세요")
        self.hint.setText("입모양과 잘 맞는 지시를 찾지 못했어요. 직접 후보를 확인할 수 있습니다.")
        self.reveal.setVisible(bool(result.options))
        self.dismiss.show()
        self.ask_timer.start(18000)
        self.win.overlay.say("다시 한번", "live", 1500)

    def show_deferred(self):
        if self.deferred:
            self.ask(self.deferred)

    def ask(self, r, at=0):
        """고개를 저으면 다음 후보로 이동한다. 이전 후보의 끄덕임은 무효다."""
        self.request += 1
        self.deferred = None
        self.reveal.hide()
        self.pending, self.at = r, at
        text = r.options[at][0]
        self.live.setText(text)
        rest = [k for k in range(len(r.options)) if k != at]
        self.slots = [at, *rest]
        for i, b in enumerate(self.opts):
            b.setVisible(i < len(self.slots))
            if i < len(self.slots):
                t = r.options[self.slots[i]][0]
                label = "작업 멈춤" if self.win.commands.is_stop(t) else "보내기"
                b.setText(label if not i else t)
                b.setShortcut(QKeySequence(f"Alt+{i + 1}"))
        self.dismiss.show()
        self.astra.setVisible(r.take is not None and (not r.supported or any(r.supported)))
        self.astra.setEnabled(not self.reviewing and self.probe.isEnabled())
        gestures = self.gestures.isChecked()
        self.win.cam.gesture_since = time.perf_counter() + 0.25 if gestures else 0
        hint = "끄덕이면 선택  ·  저으면 다음 후보" if gestures else "위에서부터 Alt+1, Alt+2, Alt+3으로 선택"
        if self.win.commands.risky(text):
            hint = "실행 전 확인이 필요해요  ·  " + hint
        self.hint.setText(hint)
        self.ask_timer.start(18000)
        summary = "끄덕여 선택" if gestures else "Alt+1 선택"
        self.win.overlay.say(f"{text}   ·   {summary}", "ask", 18000)

    def choose(self, slot):
        if self.pending and slot < len(self.slots):
            k = self.slots[slot]
            if slot and self.win.commands.risky(self.pending.options[k][0]):
                self.ask(self.pending, k)
            else:
                self.pick(k)

    def pick(self, k):
        if self.pending and k < len(self.pending.options):
            t, take = self.pending.options[k][0], self.pending.take
            self.clear()
            if self.keep.isChecked() and take and take[1] is not None:
                self.win.store.add(t, *take)
                self.win.practice.refresh()
            if self.win.commands.is_stop(t):
                self.win.stop_all()
            else:
                self.win.send(t)

    def nod(self, g):
        if QApplication.activeModalWidget() or not self.pending or not self.gestures.isChecked() or not self.win.cam.gesture_since:
            return
        if g == "yes":
            self.pick(self.at)
        elif self.at + 1 < len(self.pending.options):
            self.ask(self.pending, self.at + 1)
        else:
            self.clear()
            self.win.overlay.say("취소", "live", 900)

    def provider_changed(self):
        self.connection.setText("선택 기능" if self.provider.currentData() == astra.DESKTOP else "별도 과금")
        self.connection.setToolTip("")

    def consent(self, check=False):
        desktop = self.provider.currentData() == astra.DESKTOP
        if not desktop and not os.environ.get("OPENAI_API_KEY"):
            QMessageBox.information(self, "OpenAI API", "API 키가 없습니다. ChatGPT 연결을 선택하거나 API 키를 설정해 주세요.")
            return False
        data = ("카메라를 사용하지 않고 원 세 개가 그려진 시험 그림을" if check else
                "이번 입 주변 사진 한 장과 발화 길이, 입 벌림 변화, 후보 문장을")
        route = "ChatGPT에 연결한 Codex" if desktop else "OpenAI API"
        detail = ("ChatGPT 사용 한도가 적용됩니다. 사진은 임시 폴더에 만들고 요청이 끝나면 지웁니다."
                  if desktop else "API 사용료가 발생합니다.")
        prompt = f"{data} {route}로 보낼까요?\n{detail}"
        return QMessageBox.question(self, "GPT-6.3 Astra", prompt, QMessageBox.Yes | QMessageBox.No,
                                    QMessageBox.No) == QMessageBox.Yes

    def busy(self, value):
        self.reviewing = value
        for button in (self.astra, self.probe, self.provider):
            button.setEnabled(not value)

    def check_astra(self):
        if self.reviewing or not self.consent(check=True):
            return
        provider = self.provider.currentData()
        self.busy(True)
        self.connection.setText("검사 중…")

        def work():
            try:
                astra.check(provider)
                self.checked.emit(True, "그림 검사 통과")
            except astra.ReviewError as error:
                self.checked.emit(False, str(error))

        threading.Thread(target=work, daemon=False).start()

    def checked_astra(self, ok, status):
        self.busy(False)
        self.connection.setText("그림 검사 통과" if ok else "연결 확인 필요")
        self.connection.setToolTip(status)
        if not ok:
            QMessageBox.information(self, "Astra 연결", status)

    def review(self):
        if (not self.pending or self.reviewing or not self.pending.take
                or self.pending.supported and not any(self.pending.supported)):
            return
        self.ask_timer.stop()
        self.win.cam.gesture_since = 0
        request = self.request
        self.win.overlay.hide()
        agreed = self.consent()
        if request != self.request:
            return
        if not agreed:
            self.ask(self.pending, self.at)
            return
        provider = self.provider.currentData()
        take, texts = self.pending.take, [t for t, _ in self.pending.options]
        self.busy(True)
        self.hint.setText("Astra가 후보를 비교하고 있어요. 직접 선택해도 됩니다.")
        self.ask_timer.start(60000)

        def work():
            try:
                choice = astra.review(take, texts, provider)
                status = "Astra 추천  ·  직접 확인해 주세요" if choice is not None else "Astra도 구분하기 어려워요"
            except astra.ReviewError as error:
                choice, status = None, str(error)
            self.reviewed.emit(request, choice, status)

        # 창을 닫더라도 전송에 쓴 임시 파일을 지운 다음 종료한다.
        threading.Thread(target=work, daemon=False).start()

    def on_review(self, request, choice, status):
        self.busy(False)
        if self.pending and request == self.request:
            if choice is not None and self.pending.supported and not self.pending.supported[choice]:
                choice, status = None, "기본 모델과 Astra의 판단이 달라요"
            self.ask(self.pending, self.at if choice is None else choice)
            self.timing.setText("Astra" if choice is not None else "기존 후보 유지")
            self.hint.setText(status + "  ·  " + self.hint.text())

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
        self.resize(1060, 706)
        self.personal = PERSONAL
        self.personal.mkdir(parents=True, exist_ok=True)
        self.commands, self.store = Commands(), Store()
        self.brain, self.sender, self.overlay = Brain(self.store), Sender(), Overlay()
        self.listening = self.talking = False
        self.mouth = Mouth()
        self.status = QLabel("인식 모델 준비 중", objectName="sub", wordWrap=True)
        self.status.setFixedWidth(264)
        self.slow = QCheckBox("말 사이를 길게 기다리기", checked=settings().get("slow", False))
        self.slow.setToolTip("말이 중간에 자주 잘리면 켜세요. 멈춤 대기 시간을 0.55초에서 0.95초로 늘립니다.")
        self.slow.toggled.connect(self.set_slow)
        self.cam_box = QComboBox()
        self.cam_box.addItems([f"카메라 {i + 1}" for i in range(4)])
        self.cam_box.setCurrentIndex(settings().get("camera", 0))
        self.cam_box.currentIndexChanged.connect(self.change_camera)
        self.practice, self.run_ = Practice(self), Run(self)
        self.pages = QStackedWidget()
        self.pages.addWidget(self.practice)
        self.pages.addWidget(self.run_)
        logo = QLabel()
        from PySide6.QtGui import QIcon
        icon = QIcon(str(ROOT / "assets" / "lipdive.ico"))
        self.setWindowIcon(icon)
        logo.setPixmap(icon.pixmap(38, 38))
        g = QButtonGroup(self)
        self.tabs = []
        for i, n in enumerate(("연습", "실행")):
            b = QPushButton(n, objectName="tab", checkable=True)
            g.addButton(b, i)
            self.tabs.append(b)
        g.idClicked.connect(self.go_page)
        head = row_of(logo, QLabel("LipDive", objectName="brand"), None, *self.tabs, None,
                      QLabel("마이크 사용 안 함", objectName="device"))
        self.cam_box.setAccessibleName("카메라 선택")
        self.cam_state = QLabel("미리 보기", objectName="accent")
        left = card(row_of(QLabel("입모양", objectName="section"), None, self.cam_state), self.mouth,
                    self.status, None, self.slow, self.cam_box, margin=18)
        body = QHBoxLayout()
        body.setSpacing(18)
        body.addWidget(left)
        body.addWidget(self.pages, 1)
        l = QVBoxLayout(self)
        l.setContentsMargins(24, 16, 24, 24)
        l.setSpacing(18)
        l.addWidget(head)
        l.addLayout(body, 1)

        b = self.brain
        b.ready.connect(self.on_ready)
        b.failed.connect(self.on_failed)
        b.result.connect(self.on_result)
        b.progress.connect(self.practice.on_progress)
        b.trained.connect(self.practice.on_trained)
        b.trained.connect(lambda _: self.run_.mode_changed())
        b.tested.connect(self.practice.tested)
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
        self.run_.auto.setChecked(False)
        self.run_.auto.setEnabled(False)
        self.brain.put("commands", self.commands)

    # ── 카메라 ──
    def set_slow(self, on):
        save_settings(slow=on)
        self.cam.slow = on
        self.brain.early = self.run_.auto.isChecked() and not on

    def change_camera(self, i):
        if self.cam:
            if self.listening:
                self.toggle_listen()
            if self.practice.on:
                self.practice.toggle()
            self.cam.stop()
        save_settings(camera=i)
        self.cam_state.setText("미리 보기")
        self.cam = Camera(i)
        self.cam.slow = self.slow.isChecked()
        self.cam.frame.connect(self.on_frame)
        self.cam.event.connect(self.on_event)
        self.cam.gesture.connect(self.run_.nod)
        self.cam.trouble.connect(self.camera_failed)
        self.cam.start()

    def on_frame(self, f, e):
        self.mouth.show_frame(f, e, self.talking)

    def set_active(self, on):
        self.brain.cancel()
        self.cam.since = time.perf_counter()
        self.cam.active = on
        self.slow.setEnabled(not on)
        self.cam_state.setText("감지 중" if on else "미리 보기")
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
        if not self.cam.active or (seg and seg[0].t < self.cam.since):
            return
        self.talking = kind in ("start", "pause", "again")
        self.cam_state.setText("입모양 읽는 중" if self.talking else "감지 중")
        if kind == "again":
            self.brain.back += 1
            return
        if self.pages.currentIndex() == 0:
            if kind == "end":
                self.practice.segment(seg)
            return
        if kind == "start":
            self.run_.clear()
            self.run_.live.setText("입모양을 읽고 있어요")
            self.overlay.say("…", "live", 12000)
        reason = "다시 말해 주세요"
        if kind in ("pause", "end"):
            from .segment import quality
            reason = quality(seg)
            if reason:
                if kind == "pause":
                    return
                kind = "drop"
        if kind == "drop":
            self.brain.cancel()
            self.run_.live.setText(reason)
            self.overlay.hide()
        else:
            self.brain.put(kind, seg)

    def on_result(self, r, sec):
        if not self.listening or r.session != self.brain.session:
            return
        if QApplication.activeModalWidget():
            self.run_.defer(r)
        elif r.action == "stop":
            self.stop_all()
        elif r.action == "send" and self.run_.auto.isChecked() and self.sender.sky.connected:
            self.send(r.text)
        elif r.action in ("send", "confirm"):
            self.run_.ask(r)
        else:
            self.run_.defer(r)
        if self.run_.pending or self.run_.deferred:
            self.run_.timing.setText(f"판단  {sec * 1000:.0f} ms")

    def send(self, text):
        self.run_.live.setText(text)
        if self.sender.sky.connected:
            self.overlay.say(text, "sent")
            self.sender.send(text)
        else:
            self.run_.add_log(text, "미전송 · 연결 안 됨")
            self.overlay.say(text + "   ·   연결 안 됨", "live")

    def stop_all(self):
        if self.listening:
            self.set_active(True)
        self.run_.clear()
        self.overlay.say("멈춤", "stop", 1200)
        if self.sender.sky.connected:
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
        if self.practice.busy or not self.listening and not self.brain.warm:
            return
        self.listening = not self.listening
        if self.listening and self.pages.currentIndex() != 1:
            self.go_page(1)
        self.set_active(self.listening)
        self.run_.mode.setEnabled(not self.listening)
        self.run_.clear()
        self.run_.go.setText("인식 종료" if self.listening else "인식 시작")
        self.overlay.say("인식 중" if self.listening else "쉬는 중", "live", 1000)

    def on_ready(self, _):
        if self.cam_state.text() != "카메라 오류":
            self.status.setText("인식 준비 완료  ·  Ctrl+Alt+L")
        self.run_.mode_changed()
        self.run_.go.setEnabled(True)
        self.practice.refresh()

    def camera_failed(self, message):
        if self.listening:
            self.toggle_listen()
        if self.practice.on:
            self.practice.toggle()
        self.cam_state.setText("카메라 오류")
        self.status.setText(message + " · 카메라를 다시 선택해 주세요")

    def on_failed(self, m):
        self.status.setText(m)
        self.practice.waiting = False
        if self.practice.busy:
            self.practice.set_busy(False)
            self.practice.report.setText("학습을 마치지 못했어요. 다시 시도해 주세요.")

    def nativeEvent(self, kind, msg):
        if kind == b"windows_generic_MSG":
            m = ctypes.wintypes.MSG.from_address(int(msg))
            if m.message == 0x0312 and m.wParam == self.HOTKEY:
                self.toggle_listen()
                return True, 0
        return super().nativeEvent(kind, msg)

    def closeEvent(self, e):
        self.listening = False
        self.brain.cancel()
        self.run_.clear()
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
    e.final(clip, quick=True)
    print(f"LipDive {__version__}  {e.dev}  준비 {a - t:.1f}초  빠른 인식 2.5초 분량 {(time.perf_counter() - a) * 1000:.0f}ms")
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
    if settings().get("consent") != 5:
        m = QMessageBox(QMessageBox.NoIcon, "LipDive", "웹캠으로 입모양을 읽습니다.\n연습 녹화는 이 PC에 저장됩니다. Astra 재검토에 동의하면 이번 입 주변 사진과 움직임, 후보를 선택한 ChatGPT 또는 API로 보냅니다.\n"
                        "화면 단추 참고를 켜면 메뉴 이름 등이 후보 문장에 들어갈 수 있습니다.")
        ok = m.addButton("동의", QMessageBox.AcceptRole)
        m.addButton("닫기", QMessageBox.RejectRole)
        m.exec()
        if m.clickedButton() is not ok:
            return 0
        save_settings(consent=5)
    w = Window()
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
