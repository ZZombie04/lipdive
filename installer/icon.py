"""아이콘 그리기: 말하는 입 하나."""
import struct, sys
from pathlib import Path
from PySide6.QtCore import QBuffer, QIODevice, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPainterPath, QPen

def draw(n):
    im = QImage(n, n, QImage.Format_ARGB32); im.fill(Qt.transparent)
    p = QPainter(im); p.setRenderHint(QPainter.Antialiasing); p.scale(n / 256, n / 256); p.setPen(Qt.NoPen)
    p.setBrush(QColor("#111113")); p.drawRoundedRect(QRectF(8, 8, 240, 240), 56, 56)
    lip = QPainterPath(QPointF(44, 130))
    lip.cubicTo(76, 96, 100, 80, 116, 80); lip.cubicTo(122, 80, 126, 85, 128, 88)
    lip.cubicTo(130, 85, 134, 80, 140, 80); lip.cubicTo(156, 80, 180, 96, 212, 130)
    lip.cubicTo(184, 172, 156, 188, 128, 188); lip.cubicTo(100, 188, 72, 172, 44, 130)
    hole = QPainterPath(QPointF(72, 130))
    hole.cubicTo(96, 116, 112, 113, 128, 116); hole.cubicTo(144, 113, 160, 116, 184, 130)
    hole.cubicTo(164, 150, 148, 157, 128, 157); hole.cubicTo(108, 157, 92, 150, 72, 130)
    p.setBrush(QColor("#ffffff")); p.drawPath(lip.subtracted(hole))
    p.setBrush(QColor("#0a66ff")); p.drawPath(hole); p.end()
    return im

def png(im):
    b = QBuffer(); b.open(QIODevice.WriteOnly); im.save(b, "PNG"); return bytes(b.data())

def arrow():
    im = QImage(48, 48, QImage.Format_ARGB32); im.fill(Qt.transparent)
    p = QPainter(im); p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(QColor("#6e6e73"), 6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.drawPolyline([QPointF(10, 18), QPointF(24, 32), QPointF(38, 18)]); p.end()
    return im

if __name__ == "__main__":
    app = QGuiApplication(sys.argv[:1])
    a = Path(__file__).resolve().parent.parent / "assets"; a.mkdir(exist_ok=True)
    arrow().save(str(a / "down.png"))
    sizes = [16, 20, 24, 32, 48, 64, 128, 256]
    big = draw(1024)
    d = [png(big.scaled(s, s, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)) for s in sizes]
    off, head = 6 + 16 * len(d), struct.pack("<HHH", 0, 1, len(d))
    for s, x in zip(sizes, d):
        head += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(x), off); off += len(x)
    (a / "lipdive.ico").write_bytes(head + b"".join(d))
    big.scaled(512, 512, Qt.IgnoreAspectRatio, Qt.SmoothTransformation).save(str(a / "lipdive.png"))
