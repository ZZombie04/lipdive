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
    assert win.practice.count.text() == f"2바퀴  1 / {sum(t in win.commands.known or t.endswith('줘') for t in win.commands.practice)}"

def test_report_reads_old_and_new(win):
    p = win.practice
    p.show_report({"held_before": 1.0, "calib": {"top1": .2}}); assert p.report.text() == "익히기를 다시 눌러 주세요"
    c = {"n": 29, "top1": .76, "top3": .97}
    p.show_report({"version": E.VERSION - 1, "after": {"command": c}}); assert p.report.text() == "익히기를 다시 눌러 주세요"
    p.show_report({"version": E.VERSION, "after": {"command": c, "practiced": c, "unseen": {"n": 9, "top1": .5, "top3": .7}}, "auto": 1.01})
    assert p.report.text() == "연습한 지시 76%, 세 후보 안 97%   |   처음 하는 지시 50%, 세 후보 안 70%   |   보내기 전 확인"

def test_confirmed_words_become_practice(win):
    """켜 두었을 때만, 맞다고 확인한 말만 연습 녹화로 쌓인다."""
    from dataclasses import replace
    r = win.run_; ask = replace(ASK, take=(np.zeros((9, 144, 144, 3), np.uint8), np.zeros((9, 14), np.float32)))
    r.ask(ask); r.nod("yes"); assert win.store.all() == []
    r.keep.setChecked(True)
    r.ask(ask); r.nod("no"); r.nod("yes")
    assert [c.text for c in win.store.all()] == ["메일 열어 줘"] and A.settings()["keep"] is True
    r.ask(ask); [r.nod("no") for _ in range(3)]
    assert len(win.store.all()) == 1


def test_quiz_does_not_save_or_send(win):
    from types import SimpleNamespace
    from lipdive.grammar import Grammar
    from lipdive.face import LipFrame
    p = win.practice
    win.brain.warm = True
    win.brain.engine = SimpleNamespace(grammar=Grammar())
    p.course.setCurrentIndex(3)
    p.toggle()
    for i in range(10):
        p.hold = 0
        p.segment([LipFrame(t/30, True, face_px=100, light=95) for t in range(24)])
        assert p.waiting
        p.tested(Result(options=[(p.text, .9)], session=win.brain.session), .1)
    assert not p.on and p.ranks == [1]*10 and not win.store.all() and not win.sent


def test_dismiss_stop_and_session_expiry(win):
    from dataclasses import replace
    r = win.run_
    win.brain.warm = True
    win.toggle_listen()
    session = win.brain.session
    win.on_result(replace(ASK, action="send", session=session), .2)
    assert r.pending and not win.sent
    r.gestures.setChecked(False)
    r.nod("yes")
    assert not win.sent
    r.dismiss.click()
    assert not r.ask_timer.isActive() and r.pending is None
    win.stop_all()
    win.on_result(replace(ASK, session=session), .1)
    assert not win.sent and r.pending is None
    r.ask(Result(options=[("그만", 1)]))
    r.opts[0].click()
    assert not win.sent and r.pending is None


def test_risky_alternative_needs_confirmation(win):
    r = win.run_
    r.ask(Result(options=[("메일 열어 줘", .6), ("메일 보내 줘", .3)]))
    r.opts[1].click()
    assert not win.sent and r.live.text() == "메일 보내 줘"
    r.opts[0].click()
    assert win.sent == ["메일 보내 줘"]


def test_review_requires_opt_in_and_ignores_late_result(win, monkeypatch):
    from dataclasses import replace
    from lipdive import astra
    r = win.run_
    r.ask(replace(ASK, take=(np.zeros((20, 144, 144, 3), np.uint8), None)))
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(A.QMessageBox, "question", lambda *_: A.QMessageBox.No)
    monkeypatch.setattr(astra, "review", lambda *_: pytest.fail("unexpected API call"))
    r.review()
    assert not r.reviewing and r.pending
    r.on_review(r.request, 2, "추천")
    assert r.at == 2 and not win.sent
    req = r.request
    r.clear()
    r.ask(ASK)
    r.on_review(req, 1, "늦은 답")
    assert r.at == 0 and not win.sent


def test_deferred_candidate_needs_manual_reveal(win):
    from dataclasses import replace
    r = win.run_
    win.brain.warm = True
    win.toggle_listen()
    win.on_result(replace(ASK, session=win.brain.session, action="none"), .25)
    assert not r.pending and r.deferred and not r.reveal.isHidden()
    assert "250 ms" in r.timing.text()
    r.nod("yes")
    r.opts[0].click()
    assert not win.sent
    r.reveal.click()
    assert r.pending and not r.deferred and r.reveal.isHidden()
    r.choose(1)
    assert win.sent == ["메일 열어 줘"]
    r.defer(ASK)
    r.clear()
    r.show_deferred()
    assert not r.pending and not r.deferred and not r.ask_timer.isActive()


def test_no_nod_during_connection_prompt(win, monkeypatch):
    r = win.run_
    r.ask(ASK)
    monkeypatch.setattr(A.QApplication, "activeModalWidget", lambda: r)
    r.nod("yes")
    assert r.pending and not win.sent


def test_weak_choice_cannot_be_promoted_by_astra(win, monkeypatch):
    from dataclasses import replace
    r = win.run_
    take = np.zeros((16, 144, 144, 3), np.uint8), None
    r.ask(replace(ASK, take=take, supported=(True, False, True)))
    r.on_review(r.request, 1, "추천")
    assert r.at == 0 and "판단이 달라요" in r.hint.text()
    r.ask(replace(ASK, take=take, supported=(False,) * 3))
    monkeypatch.setattr(r, "consent", lambda: pytest.fail("No suitable candidate"))
    r.review()
    assert r.astra.isHidden() and not win.sent
