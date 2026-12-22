import base64
import io
import json

import cv2
import numpy as np
import pytest
import torch

from lipdive import astra, decode, hangul as H, vsr
from lipdive.adapt import review
from lipdive.engine import Commands, Parts, Weights
from lipdive.face import LipFrame
from lipdive.memory import distances
from lipdive.segment import Segmenter, quality
from lipdive.store import ROOT
from tools.curriculum import coverage, starter


def test_curriculum():
    c = Commands(ROOT / "commands.json")
    p = c.practice
    assert len(p) == len(set(p)) == 144 and p[:24] == starter(p)
    ids, pairs, triples = coverage(p[:24])
    assert set(range(H.CHO0, H.JONG0)) <= ids
    assert len(pairs) >= 65 and len(triples) >= 180
    assert sum(t in c.known for t in p) == 128
    assert "얘기할 때 잠깐 쉬어도 돼요" not in c.known
    assert all(t in c.known for t in p if t.endswith("줘"))


def test_gate():
    c = Commands(ROOT / "commands.json")
    assert c.can_send("이거 요약해 줘", [("이거 요약해 줘", .96), ("메일 열어 줘", .04)])
    assert not c.can_send("이거 요약해 줘", [("이거 요약해 줘", .91), ("메일 보내 줘", .09)])
    for t in ["어제 메일 공유해 줘", "지워 줘", "동의 눌러 줘", "메일 전달해 줘", "창 닫아 줘"]:
        assert c.risky(t) and not c.can_send(t, [])
    assert not c.can_send("처음 보는 지시", [])


def test_review_prioritizes_missed_targets():
    z = np.zeros(3)
    parts = Parts(["가", "나", "다"], z, np.arange(3), z, z, z, z, 15.)
    rows = [{"parts": parts, "command": True, "text": t, "target": t} for t in "나다가라"]
    assert review(rows, Weights()) == ["라", "가", "나"]


def test_score_matches_padded_attention():
    torch.manual_seed(8)
    net = vsr.LipNet(n_dec=2, n_enc=1).eval()
    scorer = decode.Speech(net, share=True)
    feat = torch.randn(1, 26, 256)
    texts = ["멈춰", "메일이 왔어요", "새 탭 열어 줘"]
    scores = scorer.score(feat[:, :21], texts)
    for t, score in zip(texts, scores):
        seq = H.encode(t)
        with torch.inference_mode():
            lp = net.att(feat, torch.tensor([[H.SOS, *seq]]), torch.arange(26)[None] >= 21)
            expected = lp[0, torch.arange(len(seq) + 1), [*seq, H.EOS]].sum()
        assert abs(score - expected.item()) < 1e-3


def test_dtw_matches_reference_across_chunks():
    rng = np.random.default_rng(19)
    q, bank = rng.normal(size=(5, 3)), rng.normal(size=(144, 7, 3))
    size = rng.integers(1, 8, len(bank))
    scores = distances(q, bank, size)
    for k in range(len(bank)):
        d = np.full((6, size[k] + 1), np.inf)
        d[0, 0] = 0
        for i, x in enumerate(q, 1):
            for j, y in enumerate(bank[k, :size[k]], 1):
                c = np.linalg.norm(x - y)
                d[i, j] = c + min(d[i-1, j-1], min(d[i-1, j], d[i, j-1]) + 0.3*c)
        assert scores[k] == pytest.approx(d[-1, -1] / (5 + size[k]))


def test_quality_and_camera_gap():
    frames = [LipFrame(i/30, True, geom=np.zeros(14), face_px=110, light=120) for i in range(10)]
    assert not quality(frames)
    for f in frames:
        f.light = 20
    assert "밝" in quality(frames)
    s = Segmenter()
    for f in frames:
        s.push(f)
    s.seg = frames
    assert s.push(LipFrame(12))[0] == "drop" and not s._times


@pytest.mark.parametrize("choice,expected", [("2", 1), ("0", None), ("3", None), ("메일 보내 줘", None)])
def test_astra_review_limits(monkeypatch, choice, expected):
    take = np.zeros((80, 144, 144, 3), np.uint8), np.zeros((80, 14), np.float32)
    def receive(req, timeout):
        data = json.loads(req.data)
        assert req.full_url == "https://api.openai.com/v1/responses" and timeout <= 20
        assert data["store"] is False and "tools" not in data
        text, image = data["input"][0]["content"]
        assert json.loads(text["text"]) == {"1": "가", "2": "나"}
        encoded = base64.b64decode(image["image_url"].split(",")[1])
        assert cv2.imdecode(np.frombuffer(encoded, np.uint8), 1).shape == (768, 768, 3)
        part = {"type": "output_text", "text": json.dumps({"choice": choice})}
        return io.BytesIO(json.dumps({"status": "completed", "output": [{"type": "message", "content": [part]}]}).encode())
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(astra, "urlopen", receive)
    assert astra.review(take, ["가", "나"], astra.API) == expected


def test_early_abstention_requires_both_signals():
    from lipdive.engine import Engine
    assert Engine.weak_match(-41, "도서관에 가요", "메일 보내 줘")
    assert Engine.weak_match(float("-inf"), "멈춰", "멈춰")
    assert not Engine.weak_match(-11, "메일 보내 줘", "메일 보내 줘")
    assert not Engine.weak_match(-5, "도서관에 가요", "메일 보내 줘")


def test_optimized_cpu_front_matches_training_network():
    torch.manual_seed(312)
    net = vsr.LipNet(n_enc=1, n_dec=1).eval()
    x = torch.randn(1, 3, 8, 96, 96)
    with torch.no_grad():
        before = net.encoder.front(x)
        net = vsr.for_inference(net)
        assert isinstance(net.encoder.front.conv1[1], torch.nn.Identity)
        torch.testing.assert_close(net.encoder.front(x), before, atol=1e-5, rtol=1e-4)


def test_keyframes_preserve_closure_and_order():
    geom = np.full((200, 14), .1, np.float32)
    geom[72, 0] = 0.
    indexes = astra.keyframes(geom, 5, 197)
    assert 72 in indexes and len(indexes) == 64
    assert (np.diff(indexes) > 0).all() and 5 <= indexes[0] < indexes[-1] < 197
    assert astra.keyframes(None, 0, 10).shape == (16,)


def test_desktop_payload_and_cleanup(monkeypatch):
    import subprocess
    from pathlib import Path
    monkeypatch.setattr(astra, "_codex", lambda: "codex")
    for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.setenv(name, "secret")
    folders = []

    def fake(args, **kw):
        path = Path(kw["cwd"])
        assert not {"CODEX_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL"}.intersection(kw["env"])
        assert not kw.get("shell")
        if args[1:] == ["login", "status"]:
            assert not list(path.iterdir())
            return subprocess.CompletedProcess(args, 0, b"", b"Logged in using ChatGPT")
        folders.append(path)
        assert args[:4] == ["codex", "exec", "--model", "gpt-6.3-astra"]
        assert {"--ephemeral", "--ignore-user-config", "read-only", "shell_tool", "multi_agent"} <= set(args)
        assert (path / "frames.jpg").read_bytes().startswith(b"\xff\xd8")
        assert json.loads((path / "schema.json").read_bytes())["properties"]["choice"]["enum"] == ["0", "1", "2"]
        assert "메일" not in str(args)
        assert json.loads(kw["input"].decode().splitlines()[-1]) == {"1": "메일", "2": "한글"}
        return subprocess.CompletedProcess(args, 0, b'{"choice":"2"}', b"")

    monkeypatch.setattr(subprocess, "run", fake)
    take = np.zeros((16, 144, 144, 3), np.uint8), None
    assert astra.review(take, ["메일", "한글"]) == 1
    assert len(folders) == 1 and not folders[0].exists()


def test_no_api_fallback_or_auth_leak(monkeypatch):
    import subprocess
    monkeypatch.setattr(astra, "_codex", lambda: "codex")
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    monkeypatch.setattr(astra, "_api", lambda *_: pytest.fail("unexpected fallback"))

    def fake(args, **kw):
        assert args[1:] == ["login", "status"]
        return subprocess.CompletedProcess(args, 0, b"Logged in using an API key - secret", b"")

    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(astra.ReviewError, match="codex login") as exc:
        astra.check(astra.DESKTOP)
    assert "secret" not in str(exc.value)


def test_support_uses_same_ctc_score_as_calibration():
    from lipdive.engine import Engine
    lp = torch.randn(48, 72).log_softmax(1)
    texts = ["안녕", "다음 곡 틀어 줘", "크롬 열어 줘"]
    raw, fits, supported = Engine.support(lp, texts)
    assert fits == pytest.approx([Engine._fit(lp, t) for t in texts])
    assert supported == tuple(not Engine.weak_match(f, raw, t) for f, t in zip(fits, texts))
