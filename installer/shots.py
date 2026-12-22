"""설명용 화면 찍기. 실제 얼굴 대신 그림을 넣는다: python installer/shots.py"""
import sys, tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath
from PySide6.QtWidgets import QApplication
from lipdive import app as A
from lipdive.engine import Result
from lipdive.store import Store

def face():
    im = QImage(528, 528, QImage.Format_RGB888); im.fill(QColor("#daebff"))
    p = QPainter(im); p.setRenderHint(QPainter.Antialiasing); p.setPen(Qt.NoPen)
    p.setBrush(QColor("#b2cef0")); p.drawEllipse(QRectF(34, -330, 460, 800))
    p.setBrush(QColor("#769fd2")); p.drawEllipse(QRectF(214, 118, 34, 18)); p.drawEllipse(QRectF(280, 118, 34, 18))
    def lens(w, up, lo, c):
        a = QPainterPath(QPointF(264 - w, 290))
        a.cubicTo(264 - w * .5, 290 - up, 264 - w * .2, 290 - up, 264, 290 - up * .86); a.cubicTo(264 + w * .2, 290 - up, 264 + w * .5, 290 - up, 264 + w, 290)
        a.cubicTo(264 + w * .6, 290 + lo, 264 + w * .3, 290 + lo, 264, 290 + lo); a.cubicTo(264 - w * .3, 290 + lo, 264 - w * .6, 290 + lo, 264 - w, 290)
        p.setBrush(QColor(c)); p.drawPath(a)
    lens(112, 52, 76, "#315aa0"); lens(84, 20, 34, "#122c52")
    p.end(); return im

class Still(A.Camera):
    def run(self): pass

class Quiet(A.Brain):
    def _run(self): pass

tmp = Path(tempfile.mkdtemp())
A.STATE, A.Store, A.Camera, A.Brain = tmp / "s.json", (lambda: Store(tmp)), Still, Quiet
import lipdive.engine as E
E.PERSONAL, E.MINE = tmp / "personal", tmp / "mine.json"
app = QApplication([]); app.setStyleSheet(A.QSS)
fam = [f for f in ("Pretendard Variable", "Pretendard", "맑은 고딕") if f in A.QFontDatabase.families()]
if fam: app.setFont(A.QFont(fam[0]))
w = A.Window(); w.brain.warm = True; w.on_ready("")
m = w.mouth; m.img, m.e, m.talk = face(), 0.62, True
clip, geom = np.zeros((2, 144, 144, 3), np.uint8), np.zeros((2, 14), np.float32)
for t in w.commands.practice[:6]: w.store.add(t, clip, geom)
w.show(); w.practice.course.setCurrentIndex(1); w.practice.toggle()
out = ROOT / "docs"
def one():
    w.grab().save(str(out / "practice.png"))
    w.go_page(1)
    w.toggle_listen(); w.on_state(True, "")
    for t in ("크롬 열어 줘", "네이버에서 뉴스 찾아 줘", "새 문서 눌러 줘"):
        w.run_.add_log(t)
    w.run_.ask(Result("메일 보내 줘", 0.9, "confirm", [("메일 보내 줘", .9), ("메일 보여 줘", .06), ("메일 열어 줘", .02)], take=(clip, geom)))
    QTimer.singleShot(300, two)
def two():
    w.grab().save(str(out / "run.png")); w.overlay.close(); w.close(); app.quit()
QTimer.singleShot(500, one); app.exec()
