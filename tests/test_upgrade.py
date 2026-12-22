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
    assert astra.review(take, ["가", "나"]) == expected
