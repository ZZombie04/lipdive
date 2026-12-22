"""웹캠 자리에 녹화 영상을 넣어 전체 흐름을 재는 시험.

사용: python tests/live_sim.py 영상파일 x,y,w,h "정답 문장" [화면저장.png]
얼굴 추적 → 한마디 자르기 → 해독 → 연결 프로그램 → (가짜) 입력창까지 실제 코드로 지난다.
"""
import subprocess, sys, tempfile, time
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from lipdive import app as A, engine as E
from lipdive.skydive import Skydive
from lipdive.store import Store

path, box, truth = sys.argv[1], [int(v) for v in sys.argv[2].split(",")], sys.argv[3]
shot = sys.argv[4] if len(sys.argv) > 4 else None
c, frames = cv2.VideoCapture(path), []
while True:
    ok, f = c.read()
    if not ok: break
    x, y, w, h = box
    frames.append(cv2.resize(f[y:y + h, x:x + w], None, fx=720 / h, fy=720 / h, interpolation=cv2.INTER_CUBIC))
SAY = [0] * 60 + list(range(len(frames))) + [len(frames) - 1] * 75   # 2초 가만히 → 말하기 → 2.5초 가만히
marks = {}

class Cap:
    def __init__(self, *a): self.i, self.t0 = 0, None
    def isOpened(self): return True
    def set(self, *a): pass
    def release(self): pass
    def read(self):
        go = marks.get("go")
        if not go: time.sleep(1 / 30); return True, frames[0].copy()
        if self.t0 is None: self.t0 = time.perf_counter()
        self.i += 1
        d = self.t0 + self.i / 30 - time.perf_counter()
        if d > 0: time.sleep(d)
        if self.i == 60 + len(frames): marks["quiet"] = time.perf_counter()
        return True, frames[SAY[min(self.i, len(SAY) - 1)]].copy()

tmp = Path(tempfile.mkdtemp())
A.cv2.VideoCapture = Cap
A.STATE = tmp / "s.json"; A.Store = lambda: Store(tmp); E.PERSONAL, E.MINE = tmp / "p", tmp / "m.json"
cmds = E.Commands(); cmds.texts += [truth] * (truth not in cmds.known); cmds.known.add(truth); E.Commands = lambda *a: cmds
E.Engine.ENDINGS += (truth[-1],)          # 시험 문장도 지시처럼 끝맺은 말로 본다
b = ROOT / "tests" / "_bin"; log = tmp / "got.txt"
fake = subprocess.Popen([str(b / "FakeSkydive.exe"), str(log)])
import lipdive.skydive as S
S.Skydive.__init__.__defaults__ = (str(b / "TestBridge.exe"), False)
app = QApplication([]); app.setStyleSheet(A.QSS)
win = A.Window(); win.show(); win.go_page(1)
out = []
def begin():
    if not win.brain.warm or not win.sender.sky.connected: return QTimer.singleShot(200, begin)
    win.brain.engine.w.auto, win.brain.engine.w.fit = 0.5, -99.0
    # 시험용 입력창에서만 동의 동작을 대신한다.
    cmds.safe.add(truth)
    win.run_.auto.setEnabled(True)
    win.run_.auto.setChecked(True)
    win.toggle_listen(); marks["go"] = time.perf_counter(); QTimer.singleShot(int((len(SAY) / 30 + 3) * 1000), finish)
win.brain.result.connect(lambda r, s: (marks.setdefault("result", time.perf_counter()), out.append(("결과", r.action, r.text, round(r.conf, 2), round(r.fit, 2), "해독 %.0fms" % (s * 1000)))))
win.sender.done.connect(lambda t, r, s: (marks.setdefault("sent", time.perf_counter()), out.append(("전송", r, "%.0fms" % (s * 1000)))))
win.brain.failed.connect(lambda m: out.append(("실패", m)))
T0 = time.perf_counter()
note = lambda *a: out.append(("%5.1f초" % (time.perf_counter() - T0), *a))
win.brain.ready.connect(lambda _: note("엔진 준비"))
win.sender.state.connect(lambda ok, why: note("연결", ok, why))
seen = win.on_event
def on_event(k, s):
    if k != "partial": note("사건", k, len(s))
    seen(k, s)
win.cam.event.disconnect(); win.cam.event.connect(on_event)
def finish():
    if shot: win.grab().save(shot)
    win.close(); app.quit()
win.sender.connect_(); QTimer.singleShot(300, begin); QTimer.singleShot(55000, finish)
app.exec(); fake.kill()
for o in out: print(*o)
q = marks.get("quiet")
for k, n in (("result", "입이 멈춘 뒤 판단까지"), ("sent", "입이 멈춘 뒤 전송 완료까지")):
    if q and k in marks: print(n, "%.0fms" % ((marks[k] - q) * 1000))
print("입력창이 받은 글:", log.read_text("utf-8").strip() if log.exists() else "없음")
