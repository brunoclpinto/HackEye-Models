"""HKM26.1 D4: phone depth student candidates (architecture only, no training here).

Every candidate maps an RGB image (float, 0..1, NCHW; ImageNet normalisation is inside) and an optional conditioning vector to the
**log of canonical depth** ``ln(depth_m * 300 / f)`` (f = mean focal length in pixels of the network input; the same canonical form the D2
teacher is trained in, ``teacher_geom.py``). ``canonical()`` is the exp of it; metres = canonical * f / 300 on the device or in the engine.

    (a) ``ZipDepthNPU``   ZipDepth-NPU encoder/decoder (MIT, github fabiotosi92/ZipDepth), width x1.0 / x1.5 / x2.0, output at 1/2 resolution (``upsample_out`` = ZipDepth's learned x2 to full resolution, off)
    (b) ``Da3SmallDPT``   DINOv2 ViT-S (DA3-SMALL layout: camera token, RoPE, qk-norm) + the DA3 DPT depth branch, initialised from
                          DA3-SMALL (Apache-2.0), fixed input size, output at 4/14 resolution
    (c) ``FastViTFPN``    timm FastViT (Apple) encoder + light FPN decoder, output at 1/4 resolution

Conditioning (``cond``, shape (B, COND_DIM)): camera height and pitch (``cond_features``), injected as FiLM (per-channel scale and shift,
zero-initialised so the model starts as the unconditioned one) at the decoder fusion points. ``cond=None`` = zeros = "no information".

Core ML rules followed (``learned/student/export_coreml.py`` patterns): no unfold / dynamic shapes, every resize is ``scale_factor=2``
(or a fixed ``size`` for the ViT, which is exported one fixed size per package), reductions over H and W are written with
``amax`` / ``sum`` (shape agnostic), attention is explicit matmul + softmax, and RoPE / position embeddings are constants.
CNN candidates take any (H, W) multiple of 32 and export with enumerated landscape / portrait shapes. The ViT bakes its grid in.

Licences (details in ``learned/docs/plans/HKM26.1-D4-prep.md``): ZipDepth code MIT, **its published weights are not used** (distilled
from DA2-L pseudo-labels, treated as non-commercial); the encoder has no ImageNet weights either (RepVGG-style, trained from scratch by
its authors), so (a) starts from random weights unless ``--warm-start-zip`` is chosen on purpose. DA3-SMALL Apache-2.0. FastViT:
Apple Sample Code License (code + ImageNet weights, notices retained; not OSI, personal non-exclusive licence).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

CANONICAL_FOCAL = 300.0
COND_DIM = 4
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HEIGHT_REF_M, HEIGHT_SCALE_M = 1.4, 0.5  # chest 1.3-1.4 m, head 1.7 m; the scale spreads 0.9-2.4 m over about +-1.5


def cond_features(height_m: Any, pitch_deg: Any) -> torch.Tensor:
    """Conditioning vector (..., COND_DIM) from camera height above the floor (m) and pitch below the horizon (deg, down = positive):
    ((h - 1.4) / 0.5, pitch / 30 deg, sin(pitch), cos(pitch) - 1). Accepts floats or tensors."""
    h = torch.as_tensor(height_m, dtype=torch.float32)
    p = torch.deg2rad(torch.as_tensor(pitch_deg, dtype=torch.float32))
    h, p = torch.broadcast_tensors(h, p)
    return torch.stack([(h - HEIGHT_REF_M) / HEIGHT_SCALE_M, p / math.radians(30.0), torch.sin(p), torch.cos(p) - 1.0], dim=-1)


def _linear_as_conv(lin: nn.Linear) -> nn.Conv2d:
    c = nn.Conv2d(lin.in_features, lin.out_features, 1)
    with torch.no_grad():
        c.weight.copy_(lin.weight[:, :, None, None])
        c.bias.copy_(lin.bias)
    return c


class CondTrunk(nn.Module):
    """cond (B, COND_DIM) -> shared hidden (B, hidden)."""

    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.fc = nn.Linear(COND_DIM, hidden)
        self.conv: nn.Conv2d | None = None

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        if self.conv is not None:  # export form: (B, COND_DIM) -> (B, COND_DIM, 1, 1) -> 1x1 conv -> (B, hidden, 1, 1)
            return F.relu(self.conv(cond.reshape(cond.shape[0], COND_DIM, 1, 1)))
        return F.relu(self.fc(cond))

    def to_conv(self) -> None:
        """Export form: the linear as a 1x1 conv on a (B, C, 1, 1) tensor (no standalone ``linear`` on a (1, 4) tensor in the Core ML graph)."""
        self.conv = _linear_as_conv(self.fc)


class FiLM(nn.Module):
    """x * (1 + gamma) + beta with (gamma, beta) per channel from the trunk output; the projection starts at zero (identity)."""

    def __init__(self, channels: int, hidden: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, 2 * channels)
        self.conv: nn.Conv2d | None = None
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def to_conv(self) -> None:
        """Export form: ``h`` arrives as (B, hidden, 1, 1) from the conv trunk and the projection is a 1x1 conv."""
        self.conv = _linear_as_conv(self.proj)

    def forward(self, x: torch.Tensor, h: torch.Tensor | None) -> torch.Tensor:
        if h is None:
            return x
        gb = self.conv(h) if self.conv is not None else self.proj(h)[:, :, None, None]
        g, b = gb.chunk(2, dim=1)
        return x * (1.0 + g) + b


class Base(nn.Module):
    """Common surface: ``forward(x, cond=None)`` -> log canonical depth (B, 1, h, w); ``canonical`` = exp of it."""

    name = "base"
    multiple = 32  # input sizes must be multiples of this
    out_stride = 4  # input pixels per output pixel (approximate for the ViT: 3.5)
    use_cond = True

    def _cond_hidden(self, x: torch.Tensor, cond: torch.Tensor | None) -> torch.Tensor | None:
        if not self.use_cond:
            return None
        if cond is None:
            cond = torch.zeros(x.shape[0], COND_DIM, dtype=x.dtype, device=x.device)
        return self.trunk(cond)

    def canonical(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        return torch.exp(self.forward(x, cond))

    def fuse_for_export(self) -> "Base":
        """Reparameterise (in place) and return self; called on a copy before an export."""
        return self.eval()

    def film_parameters(self) -> list[nn.Parameter]:
        return [p for n, p in self.named_parameters() if n.startswith(("trunk.", "film"))]


def _norm_input(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std


# ====================================================================================================== (a) ZipDepth NPU
# Architecture of ZipDepth (MIT, (c) 2026 Fabio Tosi), NPU path (no unfold). Changes: width multiplier, shape-agnostic global context,
# fixed scale-2 resizes, FiLM, output = log canonical depth (no ReLU), no pretrained weights.
ZIP_BASE = {"dims": [48, 96, 192, 384], "depths": [2, 2, 6, 2], "dec_ch": 96, "half_dec_ch": 32}


def _round8(v: float) -> int:
    return max(8, int(round(v / 8.0)) * 8)


class ConvBN(nn.Module):
    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1, act: bool = True) -> None:
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class RepBlock(nn.Module):
    """RepVGG block: 3x3 + 1x1 (+ identity) -> one 3x3 at inference (``fuse``)."""

    def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
        super().__init__()
        self.cin, self.cout, self.stride = cin, cout, stride
        self.identity = cin == cout and stride == 1
        self.branch_3x3 = nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout))
        self.branch_1x1 = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, 0, bias=False), nn.BatchNorm2d(cout))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "fused_conv"):
            return self.act(self.fused_conv(x))
        out = self.branch_3x3(x) + self.branch_1x1(x)
        if self.identity:
            out = out + x
        return self.act(out)

    @staticmethod
    def _fold(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
        std = (bn.running_var + bn.eps).sqrt()
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        return conv.weight * t, bn.bias - bn.running_mean * bn.weight / std

    @torch.no_grad()
    def fuse(self) -> None:
        if hasattr(self, "fused_conv"):
            return
        k3, b3 = self._fold(self.branch_3x3[0], self.branch_3x3[1])
        k1, b1 = self._fold(self.branch_1x1[0], self.branch_1x1[1])
        kernel, bias = k3 + F.pad(k1, [1, 1, 1, 1]), b3 + b1
        if self.identity:
            k_id = torch.zeros_like(kernel)
            for i in range(self.cin):
                k_id[i, i, 1, 1] = 1.0
            kernel = kernel + k_id
        conv = nn.Conv2d(self.cin, self.cout, 3, self.stride, 1, bias=True).to(kernel.device)
        conv.weight.copy_(kernel)
        conv.bias.copy_(bias)
        self.fused_conv = conv
        del self.branch_3x3, self.branch_1x1


class ChannelAttention(nn.Module):
    def __init__(self, dim: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(dim // reduction, 4)
        self.fc = nn.Sequential(nn.Conv2d(dim, hidden, 1, bias=False), nn.ReLU(inplace=True), nn.Conv2d(hidden, dim, 1, bias=False), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x.mean(dim=(2, 3), keepdim=True))


class StripPooling(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(dim, dim, 1, groups=dim, bias=False), nn.BatchNorm2d(dim), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x.mean(dim=3, keepdim=True) + x.mean(dim=2, keepdim=True))


class GlobalContext(nn.Module):
    """GCNet block. The spatial softmax is written with amax / exp / sum so it is shape agnostic (enumerated Core ML shapes)."""

    def __init__(self, dim: int, reduction: int = 4) -> None:
        super().__init__()
        self.context_weight = nn.Conv2d(dim, 1, 1)
        hidden = max(dim // reduction, 8)
        self.transform = nn.Sequential(nn.Conv2d(dim, hidden, 1), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True), nn.Conv2d(hidden, dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.context_weight(x)
        e = torch.exp(w - w.amax(dim=(2, 3), keepdim=True))
        ctx = (x * e).sum(dim=(2, 3), keepdim=True) / e.sum(dim=(2, 3), keepdim=True)
        return x + self.transform(ctx)


class MultiScale(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.branch1 = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False)
        self.branch2 = nn.Conv2d(dim, dim, 3, 1, 2, dilation=2, groups=dim, bias=False)
        self.bn = nn.BatchNorm2d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.bn(self.branch1(x) + self.branch2(x))


def _groups(a: int, b: int, g: int = 4) -> int:
    for k in (g, 2, 1):
        if a % k == 0 and b % k == 0:
            return k
    return 1


class CrossScale(nn.Module):
    def __init__(self, dim_high: int, dim_low: int) -> None:
        super().__init__()
        self.low_to_high = nn.Conv2d(dim_low, dim_high, 1, groups=_groups(dim_low, dim_high), bias=False)
        self.high_to_low = nn.Conv2d(dim_high, dim_low, 1, groups=_groups(dim_high, dim_low), bias=False)

    def forward(self, x_high: torch.Tensor, x_low: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        up = F.interpolate(self.low_to_high(x_low), scale_factor=2, mode="nearest")
        down = F.avg_pool2d(self.high_to_low(x_high), 2)
        return x_high + up * 0.3, x_low + down * 0.3


class SPPF(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        hid = c // 4
        self.cv1, self.cv2, self.m = ConvBN(c, hid, 1), ConvBN(hid * 4, c, 1), nn.MaxPool2d(5, 1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))


class Fusion(nn.Module):
    """proj(high) + proj(upsample2(low)) -> BN -> ReLU (1x1 grouped projections, as ZipDepth's UltraLightFusion)."""

    def __init__(self, high: int, low: int, out: int) -> None:
        super().__init__()
        self.proj_high = nn.Conv2d(high, out, 1, groups=_groups(high, out), bias=False)
        self.proj_low = nn.Conv2d(low, out, 1, groups=_groups(low, out), bias=False)
        self.bn = nn.BatchNorm2d(out)

    def forward(self, x_high: torch.Tensor, x_low: torch.Tensor) -> torch.Tensor:
        x_low = F.interpolate(x_low, scale_factor=2, mode="bilinear", align_corners=False)
        return F.relu(self.bn(self.proj_high(x_high) + self.proj_low(x_low)))


class ZipDepthNPU(Base):
    """ZipDepth-NPU, widened by ``width`` (channels of the encoder and decoder, rounded to multiples of 8); depths unchanged."""

    name = "zipdepth"
    multiple = 32
    out_stride = 2

    def __init__(self, width: float = 1.0, use_cond: bool = True, half_res: bool = True, upsample_out: bool = False) -> None:
        super().__init__()
        self.width, self.use_cond, self.half_res, self.upsample_out = width, use_cond, half_res, upsample_out
        dims = [_round8(d * width) for d in ZIP_BASE["dims"]]
        depths, dec, half_dec = ZIP_BASE["depths"], _round8(ZIP_BASE["dec_ch"] * width), _round8(ZIP_BASE["half_dec_ch"] * width)
        self.out_stride = (1 if upsample_out else 2) if half_res else 4
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.stem_half = ConvBN(3, dims[0] // 2, 3, 2)
        self.stem_quarter = ConvBN(dims[0] // 2, dims[0], 3, 2)
        self.stage1 = nn.Sequential(*[RepBlock(dims[0], dims[0]) for _ in range(depths[0])])
        s2: list[nn.Module] = []
        for i in range(depths[1]):
            s2.append(RepBlock(dims[1], dims[1]))
            if i == depths[1] - 1:
                s2 += [MultiScale(dims[1]), StripPooling(dims[1])]
        self.down2, self.stage2 = RepBlock(dims[0], dims[1], 2), nn.Sequential(*s2)
        s3: list[nn.Module] = []
        for i in range(depths[2]):
            s3.append(RepBlock(dims[2], dims[2]))
            if i == depths[2] - 1:
                s3 += [ChannelAttention(dims[2]), GlobalContext(dims[2])]
        self.down3, self.stage3 = RepBlock(dims[1], dims[2], 2), nn.Sequential(*s3)
        self.down4 = RepBlock(dims[2], dims[3], 2)
        self.stage4 = nn.Sequential(*[RepBlock(dims[3], dims[3]) for _ in range(depths[3])])
        self.spp, self.cross = SPPF(dims[3]), CrossScale(dims[2], dims[3])
        ch4, ch3, ch2, ch1 = dec * 3, dec * 2, int(dec * 1.5), dec
        self.proj4 = ConvBN(dims[3], ch4, 1)
        self.fuse3, self.fuse2, self.fuse1 = Fusion(dims[2], ch4, ch3), Fusion(dims[1], ch3, ch2), Fusion(dims[0], ch2, ch1)
        if half_res:
            self.fuse_half = Fusion(dims[0] // 2, ch1, half_dec)
            self.head = nn.Conv2d(half_dec, 1, 3, padding=1)
            if upsample_out:  # ZipDepth's learned x2 (nearest / bilinear blend); off by default: the engine samples a 120x68 grid
                hid = max(half_dec // 2, 8)
                self.where = nn.Sequential(nn.Conv2d(half_dec, hid, 1, bias=False), nn.BatchNorm2d(hid), nn.ReLU(inplace=True),
                                           nn.Conv2d(hid, hid, 5, padding=2, groups=hid, bias=False), nn.BatchNorm2d(hid), nn.ReLU(inplace=True),
                                           nn.Conv2d(hid, 1, 1, bias=False))
            film_ch = [ch3, ch2, ch1, half_dec]
        else:
            self.head = nn.Conv2d(ch1, 1, 3, padding=1)
            film_ch = [ch3, ch2, ch1]
        nn.init.constant_(self.head.bias, 1.0)  # ln canonical depth ~ ln 2.7 m at the start
        if use_cond:
            self.trunk = CondTrunk()
            self.film = nn.ModuleList([FiLM(c) for c in film_ch])
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        h = self._cond_hidden(x, cond)
        film = (lambda i, t: self.film[i](t, h)) if self.use_cond else (lambda i, t: t)
        x = _norm_input(x, self.mean, self.std)
        s_half = self.stem_half(x)
        s1 = self.stage1(self.stem_quarter(s_half))
        s2 = self.stage2(self.down2(s1))
        s3 = self.stage3(self.down3(s2))
        s4 = self.spp(self.stage4(self.down4(s3)))
        s3, s4 = self.cross(s3, s4)
        f3 = film(0, self.fuse3(s3, self.proj4(s4)))
        f2 = film(1, self.fuse2(s2, f3))
        f1 = film(2, self.fuse1(s1, f2))
        if not self.half_res:
            return F.interpolate(self.head(f1), scale_factor=4, mode="bilinear", align_corners=False)
        fh = film(3, self.fuse_half(s_half, f1))
        d = self.head(fh)
        if not self.upsample_out:
            return d
        nn_up = F.interpolate(d, scale_factor=2, mode="nearest")
        bi_up = F.interpolate(d, scale_factor=2, mode="bilinear", align_corners=False)
        alpha = torch.sigmoid(F.interpolate(self.where(fh), scale_factor=2, mode="bilinear", align_corners=False))
        return alpha * nn_up + (1.0 - alpha) * bi_up

    def fuse_for_export(self) -> "ZipDepthNPU":
        self.eval()
        for m in self.modules():
            if isinstance(m, RepBlock):
                m.fuse()
        return self


# ===================================================================================================== (b) DA3-SMALL ViT-S
class Attention(nn.Module):
    """Names as DA3's dinov2 Attention (qkv, q_norm, k_norm, proj); RoPE tables are passed in, attention is explicit matmul."""

    def __init__(self, dim: int, heads: int, qk_norm: bool) -> None:
        super().__init__()
        self.heads, self.hd, self.scale = heads, dim // heads, (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.q_norm = nn.LayerNorm(dim // heads) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(dim // heads) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim, bias=True)

    def _rope(self, t: torch.Tensor, tab: tuple[torch.Tensor, ...]) -> torch.Tensor:
        cy, sy, cx, sx = tab  # (1, 1, N, d/2) each
        d, q = self.hd // 2, self.hd // 4  # python ints: a shape read would trace to a run-time value
        ty, tx = t[..., :d], t[..., d:]

        def rot(u: torch.Tensor) -> torch.Tensor:
            return torch.cat((-u[..., q:], u[..., :q]), dim=-1)

        return torch.cat((ty * cy + rot(ty) * sy, tx * cx + rot(tx) * sx), dim=-1)

    def forward(self, x: torch.Tensor, tab: tuple[torch.Tensor, ...] | None) -> torch.Tensor:
        qkv = self.qkv(x).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)  # no x.shape reads: they trace to run-time ints
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]
        if tab is not None:
            q, k = self._rope(q, tab), self._rope(k, tab)
        a = (q * self.scale) @ k.transpose(-2, -1)
        out = (a.softmax(dim=-1) @ v).transpose(1, 2).flatten(2)
        return self.proj(out)


class LayerScale(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(self, dim: int, ratio: int = 4) -> None:
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, dim * ratio), nn.Linear(dim * ratio, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, qk_norm: bool) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn, self.mlp = Attention(dim, heads, qk_norm), Mlp(dim)
        self.ls1, self.ls2 = LayerScale(dim), LayerScale(dim)

    def forward(self, x: torch.Tensor, tab: tuple[torch.Tensor, ...] | None) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x), tab))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, patch: int, dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, patch, patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


def _rope_tables(gh: int, gw: int, head_dim: int, freq: float = 100.0, nodiff: bool = False) -> tuple[torch.Tensor, ...]:
    """(cos_y, sin_y, cos_x, sin_x), each (1, 1, 1 + gh*gw, head_dim/2): DA3's 2D RoPE; patch positions are (y, x) + 1, the camera token
    is at 0; ``nodiff`` (DA3's multi-view "global" layers) puts every patch at position 1."""
    d = head_dim // 2
    inv = 1.0 / (freq ** (torch.arange(0, d, 2).float() / d))
    ys, xs = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij")
    py = torch.cat([torch.zeros(1), (torch.ones(gh * gw) if nodiff else ys.reshape(-1).float() + 1)])
    px = torch.cat([torch.zeros(1), (torch.ones(gh * gw) if nodiff else xs.reshape(-1).float() + 1)])

    def tab(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ang = torch.cat([p[:, None] * inv[None], p[:, None] * inv[None]], dim=-1)
        return ang.cos()[None, None], ang.sin()[None, None]

    (cy, sy), (cx, sx) = tab(py), tab(px)
    return cy, sy, cx, sx


class ViTBackbone(nn.Module):
    """DA3-SMALL backbone for one view (names under ``pretrained`` as in the package). Layers 5/7/9/11 feed the head (local + global
    token halves concatenated, the second normed). With one view the "global" layers differ from the local ones only by the RoPE
    positions (``nodiff``)."""

    def __init__(self, gh: int, gw: int, dim: int = 384, depth: int = 12, heads: int = 6, patch: int = 14, grid0: int = 37,
                 out_layers: tuple[int, ...] = (5, 7, 9, 11), alt_start: int = 4, qk_start: int = 4, rope_start: int = 4) -> None:
        super().__init__()
        self.gh, self.gw, self.grid0, self.out_layers = gh, gw, grid0, out_layers
        self.alt_start, self.rope_start = alt_start, rope_start
        p = nn.Module()
        p.patch_embed = PatchEmbed(patch, dim)
        p.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        p.camera_token = nn.Parameter(torch.randn(1, 2, dim))
        p.pos_embed = nn.Parameter(torch.zeros(1, 1 + grid0 * grid0, dim))
        p.blocks = nn.ModuleList([Block(dim, heads, qk_norm=i >= qk_start) for i in range(depth)])
        p.norm = nn.LayerNorm(dim)
        self.pretrained = p
        hd = dim // heads
        for nm, nd in (("local", False), ("glob", True)):
            for i, t in enumerate(_rope_tables(gh, gw, hd, nodiff=nd)):
                self.register_buffer(f"rope_{nm}_{i}", t, persistent=False)

    def _pos(self) -> torch.Tensor:
        pe = self.pretrained.pos_embed
        if self.gh == self.grid0 and self.gw == self.grid0:
            return pe
        m = self.grid0
        grid = pe[:, 1:].reshape(1, m, m, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, scale_factor=((self.gh + 0.1) / m, (self.gw + 0.1) / m), mode="bicubic")
        assert grid.shape[-2:] == (self.gh, self.gw)
        return torch.cat([pe[:, :1], grid.permute(0, 2, 3, 1).reshape(1, self.gh * self.gw, -1)], dim=1)

    @torch.no_grad()
    def freeze_pos(self) -> None:
        """Replace the pos_embed interpolation by its constant result (export)."""
        self.register_buffer("pos_fixed", self._pos().detach().clone(), persistent=False)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        p = self.pretrained
        t = p.patch_embed(x)
        t = torch.cat([p.cls_token.expand(len(t), -1, -1), t], dim=1)
        t = t + (self.pos_fixed if hasattr(self, "pos_fixed") else self._pos())
        loc = tuple(getattr(self, f"rope_local_{i}") for i in range(4))
        glo = tuple(getattr(self, f"rope_glob_{i}") for i in range(4))
        outs: list[torch.Tensor] = []
        local_x = t
        for i, blk in enumerate(p.blocks):
            if i == self.alt_start:
                t = torch.cat([p.camera_token[:, :1].expand(len(t), -1, -1).to(t.dtype), t[:, 1:]], dim=1)
            is_global = i >= self.alt_start and i % 2 == 1
            tab = None if i < self.rope_start else (glo if is_global else loc)
            t = blk(t, tab)
            if not is_global:
                local_x = t
            if i in self.out_layers:
                normed = p.norm(t)
                outs.append(torch.cat([local_x, normed], dim=-1)[:, 1:])
        return outs


def _uv_embed(w: int, h: int, c: int, aspect: float, ratio: float = 0.1) -> torch.Tensor:
    """DA3 head's UV sin/cos position embedding for a (c, h, w) feature map (constant), scaled by ``ratio``."""
    diag = (aspect**2 + 1.0) ** 0.5
    sx, sy = aspect / diag, 1.0 / diag
    xs = torch.linspace(-sx * (w - 1) / w, sx * (w - 1) / w, w)
    ys = torch.linspace(-sy * (h - 1) / h, sy * (h - 1) / h, h)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([gx, gy], dim=-1).reshape(-1, 2)

    def sincos(dim: int, pos: torch.Tensor) -> torch.Tensor:
        om = 1.0 / (100.0 ** (torch.arange(dim // 2, dtype=torch.float32) / (dim / 2.0)))
        o = pos[:, None] * om[None]
        return torch.cat([o.sin(), o.cos()], dim=1)

    emb = torch.cat([sincos(c // 2, grid[:, 0]), sincos(c // 2, grid[:, 1])], dim=-1).view(h, w, c)
    return emb.permute(2, 0, 1)[None] * ratio


class RCU(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.conv1, self.conv2 = nn.Conv2d(c, c, 3, 1, 1), nn.Conv2d(c, c, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))


class FusionBlock(nn.Module):
    """DA3 / DPT feature fusion block (names as the package: resConfUnit1/2, out_conv); bilinear with align_corners=True to ``size``."""

    def __init__(self, c: int, has_residual: bool = True, up: bool = True) -> None:
        super().__init__()
        self.has_residual, self.up = has_residual, up
        if has_residual:
            self.resConfUnit1 = RCU(c)
        self.resConfUnit2 = RCU(c)
        self.out_conv = nn.Conv2d(c, c, 1)

    def forward(self, *xs: torch.Tensor, size: tuple[int, int] | None = None) -> torch.Tensor:
        y = xs[0]
        if self.has_residual and len(xs) > 1:
            y = y + self.resConfUnit1(xs[1])
        y = self.resConfUnit2(y)
        if self.up:
            y = F.interpolate(y, size=size, mode="bilinear", align_corners=True) if size is not None else F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=True)
        return self.out_conv(y)


class DPTDepthHead(nn.Module):
    """The depth branch of DA3's DualDPT (no ray / aux branch), ending at the fused resolution (4 x the patch grid) with ONE channel
    (the log-depth logit; the package's second channel is the confidence and is dropped)."""

    def __init__(self, gh: int, gw: int, dim_in: int = 768, features: int = 64, oc: tuple[int, ...] = (48, 96, 192, 384),
                 use_cond: bool = True) -> None:
        super().__init__()
        self.gh, self.gw, self.use_cond = gh, gw, use_cond
        self.norm = nn.LayerNorm(dim_in)
        self.projects = nn.ModuleList([nn.Conv2d(dim_in, c, 1) for c in oc])
        self.resize_layers = nn.ModuleList([nn.ConvTranspose2d(oc[0], oc[0], 4, 4), nn.ConvTranspose2d(oc[1], oc[1], 2, 2), nn.Identity(),
                                            nn.Conv2d(oc[3], oc[3], 3, 2, 1)])
        s = nn.Module()
        for i, c in enumerate(oc):
            setattr(s, f"layer{i + 1}_rn", nn.Conv2d(c, features, 3, 1, 1, bias=False))
        # refinenet1 keeps the 4x grid (the package's last x2 resize to 8x is dropped: 4x less work at the output convs)
        s.refinenet1, s.refinenet2, s.refinenet3 = FusionBlock(features, up=False), FusionBlock(features), FusionBlock(features)
        s.refinenet4 = FusionBlock(features, has_residual=False)
        s.output_conv1 = nn.Conv2d(features, features // 2, 3, 1, 1)
        s.output_conv2 = nn.Sequential(nn.Conv2d(features // 2, 32, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(32, 1, 1))
        self.scratch = s
        sizes = [(4 * gh, 4 * gw), (2 * gh, 2 * gw), (gh, gw), ((gh + 1) // 2, (gw + 1) // 2)]
        self.sizes = sizes
        aspect = gw / gh
        for i, ((hh, ww), c) in enumerate(zip(sizes, oc)):
            self.register_buffer(f"uv{i}", _uv_embed(gw, gh, c, aspect), persistent=False)  # added to the projected patch grid
        self.register_buffer("uv_out", _uv_embed(4 * gw, 4 * gh, features // 2, aspect), persistent=False)
        if use_cond:
            self.trunk = CondTrunk()
            self.film = nn.ModuleList([FiLM(features) for _ in range(4)] + [FiLM(features // 2)])

    def forward(self, feats: list[torch.Tensor], cond: torch.Tensor | None) -> torch.Tensor:
        gh, gw = self.gh, self.gw
        h = None
        if self.use_cond:
            if cond is None:
                cond = torch.zeros(feats[0].shape[0], COND_DIM, dtype=feats[0].dtype, device=feats[0].device)
            h = self.trunk(cond)
        film = (lambda i, t: self.film[i](t, h)) if self.use_cond else (lambda i, t: t)
        rs = []
        for i, f in enumerate(feats):
            f = self.norm(f).transpose(1, 2).unflatten(2, (gh, gw))
            f = self.projects[i](f) + getattr(self, f"uv{i}")
            rs.append(self.resize_layers[i](f))
        s = self.scratch
        l1, l2, l3, l4 = (s.layer1_rn(rs[0]), s.layer2_rn(rs[1]), s.layer3_rn(rs[2]), s.layer4_rn(rs[3]))
        o = film(0, s.refinenet4(l4, size=self.sizes[2]))
        o = film(1, s.refinenet3(o, l3, size=self.sizes[1]))
        o = film(2, s.refinenet2(o, l2, size=self.sizes[0]))
        o = film(3, s.refinenet1(o, l1))
        o = s.output_conv1(o) + self.uv_out
        return s.output_conv2(film(4, o))


class Da3SmallDPT(Base):
    """DA3-SMALL layout at a fixed input size (W, H multiples of 14), the depth branch only. ``load_da3_small`` initialises it."""

    name = "da3s"
    multiple = 14
    out_stride = 3.5  # type: ignore[assignment]

    def __init__(self, width: int, height: int, use_cond: bool = True) -> None:
        super().__init__()
        assert width % 14 == 0 and height % 14 == 0, "ViT input sizes are multiples of 14"
        self.use_cond, self.size = use_cond, (width, height)
        gh, gw = height // 14, width // 14
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.backbone = ViTBackbone(gh, gw)
        self.head = DPTDepthHead(gh, gw, use_cond=use_cond)
        nn.init.constant_(self.head.scratch.output_conv2[2].bias, 1.0)

    def _cond_hidden(self, x: torch.Tensor, cond: torch.Tensor | None) -> None:  # the head owns the trunk
        return None

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        assert x.shape[-2:] == (self.size[1], self.size[0]), f"this model takes {self.size[0]}x{self.size[1]}, got {tuple(x.shape[-2:])}"
        feats = self.backbone(_norm_input(x, self.mean, self.std))
        return self.head(feats, cond)

    def fuse_for_export(self) -> "Da3SmallDPT":
        self.eval()
        self.backbone.freeze_pos()
        return self

    def film_parameters(self) -> list[nn.Parameter]:
        return [p for n, p in self.named_parameters() if n.startswith(("head.trunk.", "head.film"))]


def load_da3_small(model: Da3SmallDPT, path: str | None = None) -> dict[str, list[str]]:
    """Copy DA3-SMALL weights (``model.`` prefix, backbone.* and head.*) into ``model``. The second output channel of output_conv2
    (confidence) is dropped; the aux / ray branch and the camera encoder / decoder are not used. Returns the unused / missing keys;
    the only missing ones may be the FiLM / trunk (new) ones."""
    import os

    from safetensors.torch import load_file

    if path is None:  # container: /base-models (= ~/models); host: ~/models
        root = next(r for r in (os.environ.get("HACKEYE_DEPTH_MODEL_ROOT", ""), "/base-models", os.path.expanduser("~/models")) if r and os.path.isdir(r))
        path = os.path.join(root, "depth-anything/DA3-SMALL/model.safetensors")
    sd = load_file(os.path.expanduser(path))
    sd = {(k[len("model."):] if k.startswith("model.") else k): v for k, v in sd.items()}
    own = model.state_dict()
    take: dict[str, torch.Tensor] = {}
    unused: list[str] = []
    for k, v in sd.items():
        if k == "head.scratch.output_conv2.2.weight":
            v = v[:1]
        elif k == "head.scratch.output_conv2.2.bias":
            v = v[:1]
        if k in own and own[k].shape == v.shape:
            take[k] = v
        else:
            unused.append(k)
    missing = [k for k in own if k not in take]
    model.load_state_dict(take, strict=False)
    return {"unused": unused, "missing": missing}


# =============================================================================================== (c) FastViT + FPN decoder
class FastViTFPN(Base):
    """timm FastViT encoder (strides 4/8/16/32) + FPN decoder with FiLM; output at 1/4. ``encoder`` = a timm name; the attention-free
    variants (t8 / t12 / s12) are the Core-ML-friendly ones (the ``sa`` ones reshape tokens with run-time shapes)."""

    name = "fastvit"
    multiple = 32
    out_stride = 4

    def __init__(self, encoder: str = "fastvit_s12", pretrained: bool = True, dec_ch: int = 96, use_cond: bool = True) -> None:
        super().__init__()
        import timm

        self.use_cond, self.encoder_name = use_cond, encoder
        self.prenorm = False  # True after ``fold_input_norm``: the input is pix - 255 * mean_c (the 1 / (255 std) is in the first conv)
        self.encoder = timm.create_model(encoder, pretrained=pretrained, features_only=True)
        chs = self.encoder.feature_info.channels()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.lateral = nn.ModuleList([nn.Conv2d(c, dec_ch, 1) for c in chs])
        self.smooth = nn.ModuleList([ConvBN(dec_ch, dec_ch, 3) for _ in range(3)])
        self.head = nn.Sequential(ConvBN(dec_ch, dec_ch // 2, 3), nn.Conv2d(dec_ch // 2, 1, 3, padding=1))
        nn.init.constant_(self.head[1].bias, 1.0)
        if use_cond:
            self.trunk = CondTrunk()
            self.film = nn.ModuleList([FiLM(dec_ch) for _ in range(3)])

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        h = self._cond_hidden(x, cond)
        film = (lambda i, t: self.film[i](t, h)) if self.use_cond else (lambda i, t: t)
        f1, f2, f3, f4 = self.encoder(x if self.prenorm else _norm_input(x, self.mean, self.std))
        p = self.lateral[3](f4)
        p = film(0, self.smooth[0](F.interpolate(p, scale_factor=2, mode="nearest") + self.lateral[2](f3)))
        p = film(1, self.smooth[1](F.interpolate(p, scale_factor=2, mode="nearest") + self.lateral[1](f2)))
        p = film(2, self.smooth[2](F.interpolate(p, scale_factor=2, mode="nearest") + self.lateral[0](f1)))
        return self.head(p)

    def fuse_for_export(self) -> "FastViTFPN":
        from timm.utils import reparameterize_model

        self.eval()
        self.encoder = reparameterize_model(self.encoder)
        return self

    def input_norm(self) -> tuple[float, list[float]]:
        """(scale, bias) of the Core ML ImageType for a 0..255 input in the folded form: scale 1 (an ImageType scale is a ``mul`` in the program) and
        the per-channel bias -255 * mean_c, i.e. the network takes z = pix - 255 * mean_c; see ``fold_input_norm``."""
        return 1.0, [-255.0 * float(m) for m in self.mean.flatten()]

    def fold_input_norm(self) -> "FastViTFPN":
        """Export form (call after ``fuse_for_export``): the network input is z = pix - 255 * mean_c (pix in 0..255) instead of (pix / 255 - mean_c) / std_c;
        the factor 1 / (255 std_c) goes into the input-channel weights of the first conv. Exact, zero padding included: the padded zeros are
        zero in both forms and the scaling is per input channel. The mean stays an ImageType bias (one ``add``); it cannot be folded into the conv
        bias without changing the border pixels (zero padding of z would no longer be zero padding of y)."""
        conv = next(m for m in self.encoder.modules() if isinstance(m, nn.Conv2d) and m.in_channels == 3)
        ratio = (1.0 / (255.0 * self.std.flatten())).to(conv.weight.dtype)
        with torch.no_grad():
            conv.weight.mul_(ratio.view(1, 3, 1, 1))
        self.prenorm = True
        return self

    def cond_to_conv(self) -> "FastViTFPN":
        """Export form: the conditioning path (trunk linear, FiLM projections) as 1x1 convs on (B, C, 1, 1) tensors."""
        if self.use_cond:
            self.trunk.to_conv()
            for f in self.film:
                f.to_conv()
        return self


# ================================================================================================================= registry
# id -> (factory(width, height) -> model, [(W, H) landscape sizes], orientations exported: both = enumerated landscape + portrait)
CANDIDATES: dict[str, dict[str, Any]] = {
    "zip10": {"label": "ZipDepth-NPU x1.0", "sizes": [(640, 352), (512, 288)], "both": True,
              "make": lambda w, h, **k: ZipDepthNPU(1.0, **k)},
    "zip15": {"label": "ZipDepth-NPU x1.5", "sizes": [(640, 352), (512, 288)], "both": True,
              "make": lambda w, h, **k: ZipDepthNPU(1.5, **k)},
    "zip20": {"label": "ZipDepth-NPU x2.0", "sizes": [(512, 288), (448, 256)], "both": True,
              "make": lambda w, h, **k: ZipDepthNPU(2.0, **k)},
    "fastvit": {"label": "FastViT-S12 + FPN", "sizes": [(640, 352), (512, 288)], "both": True,
                "make": lambda w, h, **k: FastViTFPN("fastvit_s12", **k)},
    "da3s": {"label": "DA3-SMALL ViT-S + DPT", "sizes": [(448, 252), (518, 294)], "both": False,
             "make": lambda w, h, **k: Da3SmallDPT(w, h, **k)},
}


def build(cid: str, width: int, height: int, **kw: Any) -> Base:
    """Candidate ``cid`` for an input of ``width`` x ``height`` (the CNNs accept any multiple of 32 afterwards)."""
    return CANDIDATES[cid]["make"](width, height, **kw)


def count_params(m: nn.Module) -> float:
    return sum(p.numel() for p in m.parameters()) / 1e6


def count_macs(m: nn.Module, width: int, height: int) -> float:
    """GMACs of one forward at (width, height), counted by torch's FlopCounterMode (conv, matmul, linear; half of the FLOPs)."""
    from torch.utils.flop_counter import FlopCounterMode

    m = m.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(torch.zeros(1, 3, height, width))
    return fc.get_total_flops() / 2e9
