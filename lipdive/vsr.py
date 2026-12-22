"""한국어 입모양 인식 신경망.

공개 가중치(multiview_lip.pt)와 층 이름이 맞도록 짠 추론·추가 학습용 구현이다.
입력: 입 둘레 영상 (B, 3, T, 96, 96), 초당 30장 / 출력: 장면마다 자모 72종의 로그 확률.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 72
PAD = 0  # 학습 때 CTC 의 빈칸 기호로 쓰인 번호


class Lin(nn.Module):
    def __init__(self, i, o, bias=True):
        super().__init__()
        self.linear = nn.Linear(i, o, bias=bias)

    def forward(self, x):
        return self.linear(x)


class Conv(nn.Module):
    def __init__(self, i, o, k, groups=1, bias=True):
        super().__init__()
        self.conv = nn.Conv1d(i, o, k, padding=(k - 1) // 2, groups=groups, bias=bias)

    def forward(self, x):
        return self.conv(x)


class Swap(nn.Module):
    def forward(self, x):
        return x.transpose(1, 2)


class PosEnc(nn.Module):
    def __init__(self, d, n=10000):
        super().__init__()
        pos = torch.arange(n).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2).float() * -(math.log(10000.0) / d))
        pe = torch.zeros(n, d)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))


class RelAttention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.dh, self.scale = h, d // h, math.sqrt(d)
        self.query_proj, self.key_proj, self.value_proj = Lin(d, d), Lin(d, d), Lin(d, d)
        self.pos_proj = Lin(d, d, bias=False)
        self.u_bias = nn.Parameter(torch.zeros(h, self.dh))
        self.v_bias = nn.Parameter(torch.zeros(h, self.dh))
        self.out_proj = Lin(d, d)

    def forward(self, x, pe, mask=None):
        b, t, d = x.shape
        q = self.query_proj(x).view(b, t, self.h, self.dh)
        k = self.key_proj(x).view(b, t, self.h, self.dh).transpose(1, 2)
        v = self.value_proj(x).view(b, t, self.h, self.dh).transpose(1, 2)
        p = self.pos_proj(pe).view(1, t, self.h, self.dh).permute(0, 2, 3, 1)
        content = (q + self.u_bias).transpose(1, 2) @ k.transpose(2, 3)
        pos = (q + self.v_bias).transpose(1, 2) @ p
        z = pos.new_zeros(b, self.h, t, 1)
        pos = torch.cat([z, pos], -1).view(b, self.h, t + 1, t)[:, :, 1:]
        s = (content + pos) / self.scale
        if mask is not None:
            s = s.masked_fill(mask[:, None, None, :], -1e9)
        return self.out_proj((s.softmax(-1) @ v).transpose(1, 2).reshape(b, t, d))


class SelfAttn(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.positional_encoding = PosEnc(d)
        self.layer_norm = nn.LayerNorm(d)
        self.attention = RelAttention(d, h)
        self.dropout = nn.Dropout(p)

    def forward(self, x, mask=None):
        return self.dropout(self.attention(self.layer_norm(x), self.positional_encoding.pe[:, : x.size(1)], mask))


class FeedForward(nn.Module):
    def __init__(self, d, p):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.LayerNorm(d), Lin(d, d * 4), nn.SiLU(), nn.Dropout(p), Lin(d * 4, d), nn.Dropout(p))

    def forward(self, x, mask=None):
        return self.sequential(x)


class ConvModule(nn.Module):
    def __init__(self, d, p):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.LayerNorm(d), Swap(), Conv(d, d * 2, 1), nn.GLU(dim=1), Conv(d, d, 31, groups=d, bias=False),
            nn.BatchNorm1d(d), nn.SiLU(), Conv(d, d, 1), nn.Dropout(p))

    def forward(self, x, mask=None):
        if mask is not None:
            x = x.masked_fill(mask[..., None], 0)
        return self.sequential(x).transpose(1, 2)


class Residual(nn.Module):
    def __init__(self, m, f=1.0):
        super().__init__()
        self.module, self.f = m, f

    def forward(self, x, mask=None):
        return self.module(x, mask) * self.f + x


class Block(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.sequential = nn.Sequential(
            Residual(FeedForward(d, p), 0.5), Residual(SelfAttn(d, h, p)),
            Residual(ConvModule(d, p)), Residual(FeedForward(d, p), 0.5), nn.LayerNorm(d))

    def forward(self, x, mask=None):
        for m in self.sequential[:4]:
            x = m(x, mask)
        return self.sequential[4](x)


class Back(nn.Module):
    def __init__(self, n, d, h, p):
        super().__init__()
        self.layers = nn.Sequential(*[Block(d, h, p) for _ in range(n)])

    def forward(self, x, mask=None):
        for b in self.layers:
            x = b(x, mask)
        return x


class ResCell(nn.Module):
    def __init__(self, i, o, identity=False):
        super().__init__()
        st = 1 if identity else 2
        self.shortcut = nn.Identity() if identity else nn.Conv2d(i, o, 1, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(i, o, 3, stride=st, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())

    def forward(self, x):
        return self.conv(x) + self.shortcut(x)


def _res(i, o, identity=False):
    # 공개 코드의 둘째 칸은 identity 기본값(True)을 쓴다.
    return nn.Sequential(ResCell(i, o, identity), ResCell(o, o, True))


class Front(nn.Module):
    def __init__(self, d=512):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv3d(3, 64, (5, 7, 7), (1, 2, 2), (2, 0, 0)), nn.BatchNorm3d(64), nn.ReLU(),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2)))
        self.conv2, self.conv3 = _res(64, 64, True), _res(64, 128)
        self.conv4, self.conv5 = _res(128, 256), _res(256, d)

    def low(self, x):
        """(B, 3, T, 96, 96) → (B, T, 256, 6, 6). 누구에게나 같은 앞부분"""
        b, _, t = x.shape[:3]
        x = self.conv1(x).transpose(1, 2).flatten(0, 1)
        return self.conv4(self.conv3(self.conv2(x))).unflatten(0, (b, t))

    def high(self, x):
        """(B, T, 256, 6, 6) → (B, T, 512). 개인 학습 때 함께 맞추는 뒷부분"""
        return self.conv5(x.flatten(0, 1)).mean((2, 3)).unflatten(0, x.shape[:2])

    def forward(self, x):
        return self.high(self.low(x))


class Encoder(nn.Module):
    def __init__(self, n, d, h, p):
        super().__init__()
        self.front, self.back = Front(), Back(n, d, h, p)
        self.projection = nn.Linear(512, d)

    def forward(self, x, mask=None):
        return self.back(self.projection(self.front(x)), mask)


class Medium(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.linear_1, self.linear_2 = nn.Linear(d, d * 4), nn.Linear(d * 4, d)
        self.batchnorm = nn.BatchNorm1d(d * 4)

    def forward(self, x):
        return self.linear_2(F.relu(self.batchnorm(self.linear_1(x).transpose(1, 2)).transpose(1, 2)))


class AttDecoder(nn.Module):
    def __init__(self, d, h, n, p):
        super().__init__()
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, h, 2048, p, batch_first=True), n)
        self.fc = nn.Linear(d, VOCAB)


class CtcHead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc = nn.Linear(d, VOCAB)


class Decoder(nn.Module):
    def __init__(self, d, h, n, p):
        super().__init__()
        self.attdecoder, self.ctcdecoder = AttDecoder(d, h, n, p), CtcHead(d)


class LipNet(nn.Module):
    def __init__(self, d=256, h=8, n_enc=12, n_dec=6, p=0.1):
        super().__init__()
        self.embedder = nn.Linear(VOCAB, d)
        self.encoder = Encoder(n_enc, d, h, p)
        self.medium = Medium(d)
        self.decoder = Decoder(d, h, n_dec, p)

    def encode(self, video, mask=None):
        return self.medium(self.encoder(video, mask))

    def ctc(self, feat):
        return F.log_softmax(self.decoder.ctcdecoder.fc(feat), -1)

    def att(self, feat, tokens, mask=None):
        """tokens: <sos> 로 시작하는 번호열 (B, L). 다음 자모의 로그 확률 (B, L, 72)."""
        n = tokens.size(1)
        causal = torch.triu(torch.full((n, n), float("-inf"), device=feat.device), 1)
        y = self.embedder.weight.t()[tokens] + self.embedder.bias
        y = self.decoder.attdecoder.decoder(y, feat, tgt_mask=causal, memory_key_padding_mask=mask)
        return F.log_softmax(self.decoder.attdecoder.fc(y), -1)


def device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")


def load(path: str | Path, dev: torch.device | None = None) -> LipNet:
    sd = torch.load(path, map_location="cpu", weights_only=True)  # 파일 안의 코드는 실행하지 않는다.
    # 저장본에는 같은 층이 두 이름(conformer.layers / layers)으로 들어 있고, 쓰이지 않는 앞단도 섞여 있다.
    sd = {k: v for k, v in sd.items() if ".back.conformer." not in k and ".front.bn_relu." not in k}
    net = LipNet()
    miss, extra = net.load_state_dict(sd, strict=False)
    if miss or extra:
        raise RuntimeError(f"가중치와 구조가 맞지 않음: 빠짐 {miss[:5]} 남음 {extra[:5]}")
    return net.eval().to(dev or device())


def normalize(clip: np.ndarray) -> torch.Tensor:
    """(T, H, W, 3) BGR uint8 → (3, T, H, W). 학습 때와 같이 한 토막 전체의 평균·표준편차로 맞춘다."""
    x = torch.from_numpy(np.ascontiguousarray(clip)).float()
    return ((x - x.mean()) / (x.std() + 1e-5)).permute(3, 0, 1, 2)


def for_inference(net):
    """개인 보정까지 적용한 실행 전용 모델의 CPU 영상 앞단을 준비한다. 학습용 층은 바꾸지 않는다."""
    if next(net.parameters()).device.type != "cpu":
        return net
    front = net.encoder.front
    for layer in front.modules():
        if isinstance(layer, nn.Sequential):
            for i in range(len(layer) - 1):
                if isinstance(layer[i], (nn.Conv2d, nn.Conv3d)) and isinstance(layer[i+1], (nn.BatchNorm2d, nn.BatchNorm3d)):
                    layer[i] = nn.utils.fusion.fuse_conv_bn_eval(layer[i], layer[i+1])
                    layer[i+1] = nn.Identity()
    for m in front.modules():
        if isinstance(m, nn.Conv2d):
            m.to(memory_format=torch.channels_last)
        elif isinstance(m, nn.Conv3d):
            m.to(memory_format=torch.channels_last_3d)
    return net
