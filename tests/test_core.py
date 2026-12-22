import json, subprocess, sys, time
from pathlib import Path
import numpy as np, pytest, torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lipdive import decode as D, hangul as H
from lipdive.adapt import cer, split
from lipdive.engine import Commands, similarity, seq_embed
from lipdive.face import GEOM, LipFrame
from lipdive.segment import HeadGesture, Segmenter, resample
from lipdive.store import Store, recrop

def test_jamo_roundtrip():
    for t in ["크롬 열어 줘", "값을 읽고 닭을 쫓는다", "의자와 귤", "뷁 쀍"]:
        assert H.decode(H.encode(t)) == t
    assert H.encode("요즘에")[:3] == [16, 36, 17]          # 공개 자료의 번호표와 같은지
    assert H.decode([5, 5, 24, 4, 4, 16, 28]) == "가 어"      # 짝이 안 맞는 자모

def test_visemes():
    assert H.visemes("밥") == H.visemes("맘") == H.visemes("팝")
    assert H.visemes("입어") == H.visemes("이버")            # 이어 읽기
    assert H.visemes("간") == H.visemes("가")               # 안 보이는 받침
    assert H.distance("멈춰", "그만") > 0.3 and H.distance("바", "마") == 0

def _logp(ids, rep=3):
    f = []
    for i in ids: f += [i] * rep + [0]
    x = np.full((len(f), 72), 0.002); x[np.arange(len(f)), f] = 0.9
    return np.log(x / x.sum(1, keepdims=True))

def test_decode():
    lp = _logp(H.encode("크롬 열어 줘"))
    assert D.greedy(lp) == "크롬 열어 줘"
    assert D.beam(lp)[0][0] == "크롬 열어 줘"
    s = D.ctc_scores(torch.tensor(lp), ["크롬 닫아 줘", "크롬 열어 줘", "캘린더 열어 줘"])
    assert s.argmax() == 1
    # 내장 CTC 계산과 값이 같은지
    ref = torch.nn.CTCLoss(blank=0, reduction="none")
    for t, v in zip(["크롬 닫아 줘", "아아"], D.ctc_scores(torch.tensor(lp), ["크롬 닫아 줘", "아아"])):
        y = torch.tensor([H.encode(t)])
        r = -ref(torch.tensor(lp).float()[:, None], y, torch.tensor([len(lp)]), torch.tensor([y.size(1)])).item()
        assert abs(r - v) < 0.05

def test_commands():
    c = Commands()
    assert "크롬으로 가 줘" in c.known and "유튜브로 가 줘" in c.known and "메일로 가 줘" in c.known
    assert c.risky("메일 보내 줘") and c.risky("파일 삭제해 줘") and not c.risky("크롬 열어 줘")
    assert c.is_stop("멈춰") and not c.is_stop("영상 멈춰 줘")

def _frames(moves, fps=30, noise=0.002, seed=0):
    r, out, t = np.random.default_rng(seed), [], 0.0
    for sec, amp in moves:
        for i in range(int(sec * fps)):
            g = np.full(len(GEOM), 0.3, np.float32) + r.normal(0, noise, len(GEOM)).astype(np.float32)
            g[0] += amp * abs(np.sin(i / fps * 2 * np.pi * 2.5)); g[2] += amp * abs(np.sin(i / fps * 2 * np.pi * 2.5))
            out.append(LipFrame(t, True, np.zeros((4, 4, 3), np.uint8), g)); t += 1 / fps
    return out

def test_segmenter():
    s, ev = Segmenter(), []
    for f in _frames([(2, 0), (1.5, .15), (1.5, 0), (1.0, .15), (1.5, 0)]):
        e, seg = s.push(f)
        if e in ("start", "end", "drop"): ev.append((e, f.t, len(seg)))
    assert [e[0] for e in ev] == ["start", "end", "start", "end"], ev
    assert 1.4 * 30 < ev[1][2] < 2.4 * 30
    assert ev[1][1] < 3.5 + 0.9                             # 말이 끝나고 0.9초 안에 판단
    s = Segmenter()                                          # 가만히 있으면 아무 일도 없어야 한다
    assert not [1 for f in _frames([(20, 0)], noise=0.004, seed=1) if s.push(f)[0]]

def test_segmenter_drops_when_face_turns():
    s, fs = Segmenter(), _frames([(1, 0), (1, .15)])
    for f in fs: s.push(f)
    ev = [s.push(LipFrame(fs[-1].t + i / 30))[0] for i in range(1, 15)]
    assert "drop" in ev

def test_resample():
    fs = _frames([(2, .1)], fps=15)
    c, g = resample(fs)
    assert 56 <= len(c) <= 60 and len(c) == len(g)

def test_gesture():
    def run(p, y):
        h = HeadGesture(); r = []
        for i in range(60):
            a = np.sin(i / 30 * 2 * np.pi * 1.6)
            r.append(h.push(LipFrame(i / 30, True, None, None, y * a, p * a)))
        return [x for x in r if x]
    assert run(8, 1)[0] == "yes" and run(1, 12)[0] == "no" and not run(1.5, 1.5)

def test_split_and_cer():
    texts = [t for t in map(str, range(24)) for _ in range(3)]
    tr, new, un = split(texts)
    assert not set(tr) & set(new) and not {texts[i] for i in tr} & {texts[i] for i in un} and un
    assert cer("가나다", "가나다") == 0 and abs(cer("가나", "가나다") - 1 / 3) < 1e-6

def test_store(tmp_path):
    s = Store(tmp_path); clip = np.random.default_rng(0).integers(0, 255, (9, 144, 144, 3), np.uint8)
    s.add("멈춰", clip, np.zeros((9, 14), np.float32)); c = s.add("멈춰", clip, np.zeros((9, 14), np.float32))
    assert c.take == 1 and s.all()[0].load()[0].shape == clip.shape
    assert recrop(clip, 1.0).shape == (9, 96, 96, 3)

def test_similarity():
    r = torch.Generator().manual_seed(0); a = torch.randn(60, 16, generator=r).cumsum(0); b = torch.randn(60, 16, generator=r).cumsum(0)
    slow = torch.nn.functional.interpolate(a.t()[None], size=75, mode="linear")[0].t()
    v = similarity(seq_embed(slow), torch.stack([seq_embed(a), seq_embed(b)]))
    assert v[0] > 0.95 and v[0] > v[1] + 0.2

def test_bridge(tmp_path):
    from lipdive.skydive import Skydive
    b = ROOT / "tests" / "_bin"; log = tmp_path / "got.txt"
    app = subprocess.Popen([str(b / "FakeSkydive.exe"), str(log)])
    sky = Skydive(b / "TestBridge.exe", elevate=False)
    try:
        time.sleep(1.2)
        assert sky.connect(10)["ok"]
        assert sky.status()["running"]
        r = sky.send("크롬 열어 줘"); assert r["ok"] and r["state"] == "sent", r
        assert sky.stop()["state"] == "stopped" and sky.stop()["state"] == "idle"
        assert log.read_text("utf-8").split("\n")[:2] == ["SEND 크롬 열어 줘", "STOP"]
        assert sky.draft("하나")["ok"]
        other = Skydive(b / "TestBridge.exe", elevate=False); assert other.connect(10)["ok"]
        assert other.send("둘")["error"] == "user_draft"     # 다른 데서 쓰던 글은 덮어쓰지 않는다
        other.close(); assert sky.clear()["ok"] and not sky.status()["draft"]
        assert sky.send("가" * 1001)["error"] == "too_long"
    finally:
        sky.close(); app.kill()

def test_no_double_send():
    """잠깐 멈춘 사이 먼저 보낸 지시는, 말이 이어져도 다시 보내지 않는다."""
    from types import SimpleNamespace as N
    from lipdive import app as A
    from lipdive.engine import Result
    fr = lambda a, b: [N(t=i / 30, crop=np.zeros((144, 144, 3), np.uint8), geom=np.zeros(14, np.float32)) for i in range(a, b)]
    seen, got = [], []
    def final(clip, stop=None):
        seen.append(len(clip))
        return Result("크롬 열어 줘", 0.99, "send", whole=True)
    b = A.Brain.__new__(A.Brain); A.QObject.__init__(b)
    b.store, b.warm, b.q, b.guess, b.sent_to, b.token = None, True, A.queue.Queue(), None, 0.0, 0
    b.engine = N(final=final, partial=lambda c: "")
    b.result.connect(lambda r, s: got.append(r.text), A.Qt.DirectConnection)
    class End(BaseException): pass
    def run(*ev):
        for k, d in ev: b.put(k, d)
        n = b.q.qsize(); take = b.q.get
        left = [n]
        def get():
            if not left[0]: raise End
            left[0] -= 1
            return take()
        b.q.get = get
        try: b._loop()
        except End: pass
        b.q.get = take
    run(("start", fr(30, 40)), ("pause", fr(30, 90)), ("end", fr(30, 90)))
    assert got == ["크롬 열어 줘"]                               # 멈춘 채 끝나면 한 번만
    run(("start", fr(200, 210)), ("pause", fr(200, 260)), ("end", fr(200, 330)))
    assert len(got) == 3 and seen[-1] == 70                    # 이어진 말은 뒷부분만 새로 읽는다

def test_face_files_copy(tmp_path):
    """한글 경로용 우회: 복사한 파일만으로 얼굴 찾기가 켜진다."""
    from mediapipe.python import solution_base as sb
    from lipdive import face
    was = sb.__file__
    try:
        mp = face._mediapipe(tmp_path)
        assert str(tmp_path) in sb.__file__
        m = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
        assert m.process(np.zeros((120, 160, 3), np.uint8)).multi_face_landmarks is None
        m.close()
    finally:
        sb.__file__ = was
