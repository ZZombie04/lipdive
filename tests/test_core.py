import json, subprocess, sys, time
from pathlib import Path
import numpy as np, pytest, torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lipdive import decode as D, hangul as H
from lipdive.adapt import cer, folds, tune
from lipdive.engine import Commands, Parts, Weights
from lipdive.grammar import Grammar
from lipdive.face import GEOM, LipFrame
from lipdive.segment import HeadGesture, Segmenter, resample
from lipdive.memory import Memory
from lipdive.store import Store, recrop, stretch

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

def test_folds_and_cer():
    texts = [t for t in map(str, range(24)) for _ in range(3)]
    f = folds(texts)
    spread = [len({f[i] for i in range(len(texts)) if texts[i] == t}) for t in sorted(set(texts))]
    assert spread.count(1) == 12 and spread.count(3) == 12          # 절반은 한 번도 배우지 않은 말로, 절반은 연습한 말로 시험
    assert max(f.count(k) for k in range(4)) - min(f.count(k) for k in range(4)) <= 3
    assert cer("가나다", "가나다") == 0 and abs(cer("가나", "가나다") - 1 / 3) < 1e-6

def test_speak_keeps_only_the_spoken_part():
    from lipdive.store import LONGEST, speak, spoken
    g = np.zeros((90, 14), np.float32)
    g[20:70, 0] = np.sin(np.arange(50) / 2) * 0.1                       # 20~70 장면에서만 입이 움직인다
    a, b = spoken(g, 90)
    assert 18 <= a <= 22 and 66 <= b <= 70
    clip = np.arange(90, dtype=np.uint8)[:, None, None, None].repeat(3, 3)
    c = speak(clip, g)
    assert c.min() >= a and c.max() < b and abs(len(c) - 0.95 * (b - a - 10)) <= 1
    assert spoken(np.zeros((90, 14)), 90) == (0, 90) and len(speak(clip[:10], None)) >= 8
    assert len(speak(np.zeros((400, 1, 1, 3), np.uint8), None)) == LONGEST
    assert len(stretch(np.arange(60), 1 / 1.5)) == 40

def _rows(n, right):
    w, out = Weights(), []
    for i in range(n):
        s = np.array([12.0, 0, 0]) if i < right else np.array([0, 12.0, 0])
        z = np.zeros(3)
        out.append({"text": "가", "practiced": False, "fit": -1.0, "command": True, "parts": Parts(["가", "나", "다"], z, s, z, z + 1, z, z, 37.0)})
    return out, w

def test_length_tells_short_from_long():
    """두 글자 지시와 열 글자 지시는 말한 길이만으로도 갈린다."""
    z = np.zeros(2)
    a = Parts(["그만", "네이버에서 뉴스 찾아 줘"], z, z, z, z + 1, z, z, 64.0)
    assert np.argmax(a.total(Weights(beat=2.0))) == 1
    a.frames = 26.0
    assert np.argmax(a.total(Weights(beat=2.0))) == 0

GR = Grammar(fixed=Commands().texts)

def test_grammar_takes_unlisted_commands():
    for t in ["새 문서 눌러 줘", "마우스 오른쪽 버튼 눌러서 속성 확인해 줘", "첫 번째 메일 열어서 요약해 줘", "파일 메뉴 열고 새 폴더 만들어 줘", "크롬으로 가 줘"]:
        assert GR.accepts(t) == 2, t
    assert GR.accepts("내일 아침 아홉 시 회의 추가해 줘") == 1             # 짜임을 벗어나도 아는 낱말이면 받는다
    assert GR.accepts("비가 많이 와서 버스를 탔어요") == 0 and GR.accepts("새 문서") == 0
    assert all(GR.accepts(t) for t in Commands().texts)
    import random
    r = random.Random(0); made = [H.clean(GR.sample(r)) for _ in range(3000)]
    assert all(GR.accepts(t) for t in made) and len(set(made)) > 2000

def test_names_on_screen_become_targets():
    g, t = Grammar(fixed=Commands().texts), "꾸러미 살피기를 눌러 줘"
    assert not g.accepts(t)
    g.show(["꾸러미 살피기"]); assert g.accepts(t) == 2 and g.accepts("꾸러미 살피기 눌러서 새 문서 열어 줘") == 2 and g.on_screen(t) and not g.on_screen("새 문서 눌러 줘")
    g.show([]); assert not g.accepts(t) and g.accepts("새 문서 눌러 줘") == 2

def test_same_meaning_is_one_candidate():
    assert GR.plain("크롬을 열어 주세요") == GR.plain("크롬 열어") == "크롬 열어 줘" and GR.plain("가을 사진 찾아 줘") == "가을 사진 찾아 줘"
    z = np.zeros(3)
    a = Parts(["크롬 열어 줘", "메일 열어 줘", "크롬을 열어 줘"], z, np.array([.05, .1, 0]), z, z, z, z, 40.0, ["크롬 열어 줘", "메일 열어 줘", "크롬 열어 줘"])
    assert [t for t, _ in a.ranked(Weights())] == ["크롬 열어 줘", "메일 열어 줘"]

def test_walker_agrees_with_plain_scoring():
    """앞 계산을 이어 쓰는 탐색기의 점수가 문장을 통째로 잰 점수와 같은지"""
    from lipdive import vsr
    torch.manual_seed(0)
    net = vsr.LipNet().eval(); w = D.Walker(net, 32)
    h, mask, blind = torch.randn(1, 20, 256), torch.arange(20)[None] >= 14, torch.randn(256)
    got = w.search(h, mask, blind, GR, 0.6, 1.0, 56)
    assert got and all((GR.accepts(t) == 2) == (k == 0) for t, _, _, k in got)
    for t, a, b, _ in got[:6]:
        q = H.encode(t); i, o = torch.tensor([[H.SOS, *q]]), torch.tensor([[*q, H.EOS]])
        f = lambda m, k: net.att(m, i, k).gather(2, o[..., None]).sum().item()
        with torch.inference_mode():
            assert abs(f(h, mask) - a) < 1e-2 and abs(f(blind[None, None].expand(1, 20, -1), mask) - b) < 1e-2

def test_my_commands(tmp_path, monkeypatch):
    from lipdive import engine as E
    monkeypatch.setattr(E, "MINE", tmp_path / "mine.json")
    E.save_mine(["출석부 열어 줘"])
    c = Commands()
    assert "출석부 열어 줘" in c.known and c.practice[0] == "출석부 열어 줘"
    (tmp_path / "mine.json").write_text("깨짐", "utf-8")
    assert Commands().mine == []

def test_auto_send_needs_proof():
    """시험이 적거나 틀린 것이 섞이면 '바로 보내기'가 켜지지 않는다."""
    assert tune(*_rows(12, 12))["auto"] > 1
    assert tune(*_rows(40, 30))["auto"] > 1
    assert tune(*_rows(40, 40))["auto"] <= 1

def test_store(tmp_path):
    s = Store(tmp_path); clip = np.random.default_rng(0).integers(0, 255, (9, 144, 144, 3), np.uint8)
    s.add("멈춰", clip, np.zeros((9, 14), np.float32)); c = s.add("멈춰", clip, np.zeros((9, 14), np.float32))
    assert c.take == 1 and s.all()[0].load()[0].shape == clip.shape
    assert recrop(clip, 1.0).shape == (9, 96, 96, 3)
    for _ in range(20): s.add("그만", clip[:2], np.zeros((2, 14), np.float32))
    assert len(s.all()) == 22                                  # 잇달아 저장해도 겹치지 않는다

def test_memory():
    r = np.random.default_rng(0)
    make = lambda n: np.cumsum(r.normal(0, .05, (n, len(GEOM))), 0).astype(np.float32)
    items = [(f"문장{k}", make(60)) for k in range(12)]
    m = Memory(items)
    slow = np.stack([np.interp(np.linspace(0, 59, 78), np.arange(60), items[3][1][:, d]) for d in range(len(GEOM))], 1).astype(np.float32)
    v = m.match(slow + r.normal(0, .01, slow.shape).astype(np.float32))
    assert max(v, key=v.get) == "문장3" and v["문장3"] > 2          # 말이 느려져도 알아본다
    assert m.match(items[3][1], skip=3).get("문장3") is None

@pytest.mark.skipif(sys.platform != "win32", reason="Windows UI Automation")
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

@pytest.mark.skipif(sys.platform != "win32", reason="Windows UI Automation")
def test_screen_names(tmp_path):
    """앞 창의 단추 이름을 읽고, 소리 내어 부를 수 있는 이름만 남긴다."""
    from lipdive.screen import Screen, tidy
    assert [tidy(x) for x in ("새 문서(N) Ctrl+N", "저장(Ctrl+S)", "File", "성장이음 열기", "받은 편지 12개", "")] == ["새 문서", "저장", "", "성장이음 열기", "", ""]
    app = subprocess.Popen([str(ROOT / "tests" / "_bin" / "FakeSkydive.exe"), str(tmp_path / "g.txt")])
    try:
        import ctypes, ctypes.wintypes as W
        u, found = ctypes.windll.user32, []
        cb = ctypes.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
        def each(h, _):
            p = W.DWORD(); u.GetWindowThreadProcessId(h, ctypes.byref(p))
            if p.value == app.pid and u.IsWindowVisible(h) and u.GetWindowTextLengthW(h): found.append(h)
            return True
        for _ in range(50):
            u.EnumWindows(cb(each), 0)
            if found: break
            time.sleep(0.1)
        s = Screen(window=found[0]); s.look()
        for _ in range(50):
            if s.at: break
            time.sleep(0.1)
        assert s.at and "Control computer" not in s.names and all(H.clean(n) == n for n in s.names)
        s.close()
        raw = subprocess.run([str(ROOT / "bridge" / "LipDiveScreen.exe"), "0", str(found[0])], input=b"\n", capture_output=True, timeout=10).stdout.decode("utf-8")
        assert "Control computer" in raw.strip().split("\t")
    finally:
        app.kill()

def test_no_double_send():
    """잠깐 멈춘 사이 먼저 보낸 지시는, 말이 이어져도 다시 보내지 않는다."""
    from types import SimpleNamespace as N
    from lipdive import app as A
    from lipdive.engine import Result
    fr = lambda a, b: [N(t=i / 30, crop=np.zeros((144, 144, 3), np.uint8), geom=np.zeros(14, np.float32)) for i in range(a, b)]
    seen, got = [], []
    def final(clip, geom=None, stop=None, names=()):
        seen.append(len(clip))
        return Result("크롬 열어 줘", 0.99, "send", whole=True)
    b = A.Brain.__new__(A.Brain); A.QObject.__init__(b)
    b.store, b.warm, b.q, b.guess, b.sent_to, b.screen = None, True, A.queue.Queue(), None, 0.0, None
    b.early = True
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
    keep = b.engine.final
    def resumed(*a, **k): b.back += 1; return keep(*a, **k)
    b.engine.final = resumed; run(("start", fr(400, 410)), ("pause", fr(400, 460)))
    assert len(got) == 3                                       # 푸는 사이 말이 이어졌으면 보내지 않는다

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

def test_adapter_roundtrip():
    """개인 보정값을 떼어 새 모델에 붙이면 학습하던 모델과 같은 답이 나온다."""
    from lipdive import adapt as A, vsr
    torch.manual_seed(0)
    a = vsr.LipNet().eval(); start = {k: v.clone() for k, v in a.state_dict().items()}
    x = torch.randn(1, 3, 16, 96, 96)
    with torch.inference_mode(): same = torch.allclose(a.encoder.front(x), a.encoder.front.high(a.encoder.front.low(x)))
    params = A.wrap(a); A.snapshot(params)
    assert same and {k.split(".")[0] for k in params} >= {"ctc", "front", "proj"}
    with torch.no_grad():
        for p in params.values(): p += torch.randn_like(p) * 0.01
    b = vsr.LipNet().eval(); b.load_state_dict(start); A.apply_adapter(b, A.snapshot(params))
    with torch.inference_mode(): assert torch.allclose(a.encode(x), b.encode(x), atol=2e-4)
    f = torch.randn(30, 256, 6, 6).half(); before = params["front.0.conv.0.weight"].detach().clone()
    A._fit(a, params, [(f, "크롬 열어 줘")], torch.device("cpu"), 32, 2, 24, 2, 1e-3, 0)
    assert not torch.equal(before, params["front.0.conv.0.weight"]) and not any(m.training for m in a.encoder.back.modules() if isinstance(m, torch.nn.Dropout))

def test_natural_prefers_real_korean():
    from lipdive.natural import Natural
    n = Natural()
    if n.kiwi:
        a, b, c = n.score(["크롬 열어 줘", "밖을 답장이 열어 줘", "크롬 열어 줘"]); assert a > b + 5 and a == c
    n.kiwi = None; assert not n.score(["크롬 열어 줘"]).any()          # 메모리가 적은 PC
