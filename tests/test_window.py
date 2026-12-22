"""화면 흐름: 카메라와 신경망 없이 단추와 고개 동작만 시험한다."""
import sys
from pathlib import Path
import numpy as np, pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PySide6.QtWidgets import QApplication
from lipdive import app as A, engine as E
from lipdive.engine import Result
from lipdive.store import Store

@pytest.fixture
def win(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(A, "STATE", tmp_path / "s.json")
    monkeypatch.setattr(A, "Store", lambda: Store(tmp_path))
    monkeypatch.setattr(A.Camera, "run", lambda self: None)
    monkeypatch.setattr(A.Brain, "_run", lambda self: None)
    monkeypatch.setattr(E, "PERSONAL", tmp_path / "personal")
    monkeypatch.setattr(E, "MINE", tmp_path / "mine.json")
    w = A.Window()
    w.sent = []
    monkeypatch.setattr(w, "send", w.sent.append)
    yield w
    w.close()

ASK = Result("가", .5, "confirm", [("크롬 열어 줘", .5), ("메일 열어 줘", .3), ("한글 열어 줘", .1)])

def test_shake_moves_to_next_then_nod_sends(win):
    r = win.run_
    r.ask(ASK); r.nod("no")
    assert r.live.text() == "메일 열어 줘" and [b.text() for b in r.opts] == ["보내기", "크롬 열어 줘", "한글 열어 줘"]
    r.nod("yes")
    assert win.sent == ["메일 열어 줘"] and r.pending is None
    r.ask(ASK); [r.nod("no") for _ in range(3)]
    assert r.pending is None and len(win.sent) == 1            # 셋 다 아니면 보내지 않는다
    r.nod("yes"); assert len(win.sent) == 1

def test_buttons_pick_the_shown_sentence(win):
    r = win.run_
    r.ask(ASK); r.nod("no"); r.opts[1].click()
    assert win.sent == ["크롬 열어 줘"]
    r.ask(ASK); r.opts[0].click(); assert win.sent[-1] == "크롬 열어 줘"

def test_add_and_remove_my_command(win):
    p = win.practice
    p.field.setText("출석부 열어 줘!"); p.add()
    assert win.commands.mine == ["출석부 열어 줘"] and p.text == "출석부 열어 줘" and not p.drop.isHidden()
    p.field.setText("abc"); p.add(); assert len(win.commands.mine) == 1
    p.field.setText("메일 닫아 줘"); p.add()
    p.forget(); p.forget()
    assert win.commands.mine == [] and p.text == "멈춰" and p.drop.isHidden()

def test_second_round_is_commands_only(win):
    clip, geom = np.zeros((2, 144, 144, 3), np.uint8), np.zeros((2, 14), np.float32)
    for t in win.commands.practice: win.store.add(t, clip, geom)
    win.practice.refresh()
    assert win.practice.count.text() == "2바퀴  1 / 26"

def test_report_reads_old_and_new(win):
    p = win.practice
    p.show_report({"held_before": 1.0, "calib": {"top1": .2}}); assert p.report.text() == "익히기를 다시 눌러 주세요"
    p.show_report({"after": {"command": {"n": 29, "top1": .76, "top3": .97}}, "auto": 1.01})
    assert p.report.text().startswith("한 번에 맞힘 76%") and "보내기 전 확인" in p.report.text()
