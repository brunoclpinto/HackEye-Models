"""CPU tests of the D4 student candidates (HKM26.1): output shapes, conditioning (identity at init, effect after training), reparameterisation,
shape-agnostic blocks, DA3-SMALL parity of the ViT, the Core-ML-friendly rules, and the train_student pieces that need no data."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import pytest
import torch

import student as S



@pytest.fixture(autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


DA3_DIR = next((Path(r) / "depth-anything/DA3-SMALL" for r in (os.environ.get("HACKEYE_DEPTH_MODEL_ROOT", ""), "/base-models", str(Path.home() / "models"))
                if r and (Path(r) / "depth-anything/DA3-SMALL/model.safetensors").is_file()), None)


def _randomise_bn(m: torch.nn.Module) -> None:
    g = torch.Generator().manual_seed(0)
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.copy_(torch.randn(mod.running_mean.shape, generator=g) * 0.1)
            mod.running_var.copy_(torch.rand(mod.running_var.shape, generator=g) * 0.5 + 0.75)
            mod.weight.copy_(torch.rand(mod.weight.shape, generator=g) * 0.4 + 0.8)
            mod.bias.copy_(torch.randn(mod.bias.shape, generator=g) * 0.05)


def _models():
    return [("zip10", S.ZipDepthNPU(1.0), 128, 96, 2), ("zip15", S.ZipDepthNPU(1.5), 128, 96, 2), ("zip20", S.ZipDepthNPU(2.0), 64, 64, 2),
            ("zip-full", S.ZipDepthNPU(1.0, upsample_out=True), 128, 96, 1),
            ("fastvit", S.FastViTFPN("fastvit_s12", pretrained=False), 128, 96, 4), ("da3s", S.Da3SmallDPT(112, 84), 112, 84, 3.5)]


# ------------------------------------------------------------------------------------------------------------------------- shapes
@pytest.mark.parametrize("idx", range(6))
def test_output_shape_and_finite(idx):
    name, m, w, h, stride = _models()[idx]
    m.eval()
    y = m(torch.rand(2, 3, h, w))
    assert y.shape == (2, 1, round(h / stride), round(w / stride)), name
    assert torch.isfinite(y).all()
    x = torch.rand(1, 3, h, w)
    assert torch.allclose(m.canonical(x), torch.exp(m(x)))  # canonical depth = exp of the log output


def test_cnn_candidates_take_portrait_and_other_multiples_of_32():
    m = S.ZipDepthNPU(1.0).eval()
    assert m(torch.rand(1, 3, 96, 128)).shape[-2:] == (48, 64)
    assert m(torch.rand(1, 3, 128, 96)).shape[-2:] == (64, 48)  # portrait, same weights
    f = S.FastViTFPN("fastvit_s12", pretrained=False).eval()
    assert f(torch.rand(1, 3, 128, 96)).shape[-2:] == (32, 24)


def test_vit_is_fixed_size_and_multiple_of_14():
    with pytest.raises(AssertionError):
        S.Da3SmallDPT(450, 252)
    m = S.Da3SmallDPT(112, 84).eval()
    with pytest.raises(AssertionError):
        m(torch.rand(1, 3, 98, 112))


def test_params_and_macs_are_counted():
    m = S.ZipDepthNPU(1.0).eval()
    assert 5.0 < S.count_params(m) < 8.0  # ZipDepth-base is 6.1 M; ours adds FiLM + the changed head
    a, b = S.count_macs(m, 128, 96), S.count_macs(m, 256, 192)
    assert 3.5 < b / a < 4.5  # convolutional: MACs scale with the pixel count
    assert S.count_params(S.ZipDepthNPU(2.0)) > 2.5 * S.count_params(m)


# ------------------------------------------------------------------------------------------------------------------- conditioning
def test_cond_features():
    c = S.cond_features(1.4, 0.0)
    assert c.shape == (4,) and torch.allclose(c, torch.zeros(4), atol=1e-6)  # the reference mount (chest 1.4 m, level) is zero
    c2 = S.cond_features(torch.tensor([1.0, 1.7]), torch.tensor([10.0, -5.0]))
    assert c2.shape == (2, 4)
    assert c2[0, 1] > 0 > c2[1, 1] and c2[0, 0] < 0 < c2[1, 0]  # pitch down positive, height above 1.4 positive


@pytest.mark.parametrize("idx", range(6))
def test_conditioning_is_identity_at_init_and_acts_after_training(idx):
    name, m, w, h, _ = _models()[idx]
    m.eval()
    x = torch.rand(1, 3, h, w)
    c = S.cond_features(1.7, -8.0)[None]
    y0 = m(x)
    assert torch.equal(m(x, torch.zeros(1, S.COND_DIM)), y0), name  # no cond == zeros
    assert torch.allclose(m(x, c), y0, atol=1e-6), name  # FiLM projections start at zero: identity
    for mod in m.modules():
        if isinstance(mod, S.FiLM):
            torch.nn.init.normal_(mod.proj.weight, std=0.05)
    assert (m(x, c) - y0).abs().max() > 1e-4, name
    assert (m(x, c) - m(x, -c)).abs().max() > 1e-4, name  # the direction of the cue matters
    assert len(m.film_parameters()) > 0


def test_cond_off_has_no_film():
    m = S.ZipDepthNPU(1.0, use_cond=False)
    assert not any(isinstance(x, S.FiLM) for x in m.modules()) and m.film_parameters() == []
    assert m.eval()(torch.rand(1, 3, 64, 64), torch.zeros(1, 4)).shape[1] == 1


def test_batch_conditioning_per_sample():
    m = S.ZipDepthNPU(1.0).eval()
    for mod in m.modules():
        if isinstance(mod, S.FiLM):
            torch.nn.init.normal_(mod.proj.weight, std=0.05)
    x = torch.rand(1, 3, 64, 64).repeat(2, 1, 1, 1)
    y = m(x, S.cond_features(torch.tensor([1.2, 1.9]), torch.tensor([15.0, -10.0])))
    assert (y[0] - y[1]).abs().max() > 1e-4  # the same image, two mounts -> two outputs


# ------------------------------------------------------------------------------------------------------------- reparameterisation
def test_zipdepth_fuse_matches_training_form():
    m = S.ZipDepthNPU(1.0).eval()
    _randomise_bn(m)
    x = torch.rand(1, 3, 96, 128)
    ref = m(x)
    f = copy.deepcopy(m).fuse_for_export()
    assert torch.allclose(f(x), ref, rtol=1e-4, atol=1e-3 * ref.abs().max())  # uncalibrated output is in the thousands
    assert S.count_params(f) < S.count_params(m)
    assert not any(isinstance(mod, S.RepBlock) and hasattr(mod, "branch_3x3") for mod in f.modules())


def test_fastvit_fuse_matches_training_form():
    m = S.FastViTFPN("fastvit_s12", pretrained=False).eval()
    _randomise_bn(m)
    x = torch.rand(1, 3, 96, 128)
    ref = m(x)
    assert torch.allclose(copy.deepcopy(m).fuse_for_export()(x), ref, rtol=1e-3, atol=1e-3 * ref.abs().max())


def test_global_context_is_shape_agnostic_and_a_softmax_pool():
    g = S.GlobalContext(16).eval()
    x = torch.rand(1, 16, 6, 10)
    w = g.context_weight(x)
    sm = torch.softmax(w.flatten(2), dim=-1).view_as(w)
    ctx = (x * sm).sum(dim=(2, 3), keepdim=True)
    assert torch.allclose(g(x), x + g.transform(ctx), atol=1e-5)
    assert g(torch.rand(1, 16, 4, 4)).shape == (1, 16, 4, 4)


# ----------------------------------------------------------------------------------------------------------------- ViT details
def test_rope_tables():
    cy, sy, cx, sx = S._rope_tables(3, 5, 64)
    assert cy.shape == (1, 1, 1 + 15, 32)
    assert torch.allclose(cy[0, 0, 0], torch.ones(32)) and torch.allclose(sy[0, 0, 0], torch.zeros(32))  # the camera token sits at 0
    gcy, _, gcx, _ = S._rope_tables(3, 5, 64, nodiff=True)
    assert torch.equal(gcy[0, 0, 1], gcy[0, 0, 9]) and torch.equal(gcx[0, 0, 1], gcx[0, 0, 15])  # global layers: all patches at position 1


def test_uv_embed_shape():
    e = S._uv_embed(8, 6, 48, 8 / 6)
    assert e.shape == (1, 48, 6, 8)


def test_vit_pos_embed_interpolation_and_freeze():
    m = S.Da3SmallDPT(112, 84).eval()
    torch.nn.init.normal_(m.backbone.pretrained.pos_embed)
    x = torch.rand(1, 3, 84, 112)
    y = m(x)
    m.fuse_for_export()
    assert hasattr(m.backbone, "pos_fixed") and m.backbone.pos_fixed.shape == (1, 1 + 6 * 8, 384)
    assert torch.allclose(m(x), y, atol=1e-5)


@pytest.mark.skipif(DA3_DIR is None, reason="DA3-SMALL weights not available")
def test_da3_small_parity_with_the_package():
    os.environ.setdefault("DA3_LOG_LEVEL", "WARN")
    from depth_anything_3.api import DepthAnything3

    net = DepthAnything3.from_pretrained(str(DA3_DIR)).model.eval()
    m = S.Da3SmallDPT(224, 140).eval()
    info = S.load_da3_small(m, str(DA3_DIR / "model.safetensors"))
    assert [k for k in info["missing"] if not k.startswith(("head.trunk", "head.film"))] == []
    x = torch.rand(1, 3, 140, 224)
    xn = (x - m.mean) / m.std
    ref, _ = net.backbone(xn[None])
    for a, b in zip(ref, m.backbone(xn)):
        assert (a[0][0] - b).abs().max() < 2e-3
    cap: dict = {}
    hook = net.head.scratch.refinenet2.register_forward_hook(lambda mod, i, o: cap.__setitem__("ref", o))
    net.head(ref, 140, 224, patch_start_idx=0)
    hook.remove()
    hook = m.head.scratch.refinenet2.register_forward_hook(lambda mod, i, o: cap.__setitem__("mine", o))
    m(x)
    hook.remove()
    assert (cap["ref"] - cap["mine"]).abs().max() < 2e-3  # the shared part of the DPT head (the last x2 resize is dropped by design)


# -------------------------------------------------------------------------------------------------------------- export rules
def test_no_dynamic_or_unfold_ops_in_the_cnn_forward():
    import inspect

    src = inspect.getsource(S)
    code = "\n".join(line for line in src.splitlines() if not line.strip().startswith(("#", '"""')))
    assert "F.unfold" not in code and "adaptive_avg_pool2d" not in code
    assert "size=x_high.shape" not in code  # resizes are scale_factor=2 (the ViT head uses fixed python sizes)


# ------------------------------------------------------------------------------------------------------------------------ HKM26.1.5: ANE-clean export form
def _trained_like_fastvit(seed: int = 0) -> S.FastViTFPN:
    """Random but non-trivial: BN statistics, FiLM weights, a non-zero conditioning path (an untrained FiLM is the identity and would hide a wrong fold)."""
    g = torch.Generator().manual_seed(seed)
    m = S.FastViTFPN("fastvit_s12", pretrained=False).eval()
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.copy_(torch.randn(mod.running_mean.shape, generator=g) * 0.1)
            mod.running_var.copy_(torch.rand(mod.running_var.shape, generator=g) * 0.5 + 0.75)
        elif isinstance(mod, S.FiLM):
            mod.proj.weight.copy_(torch.randn(mod.proj.weight.shape, generator=g) * 0.05)
            mod.proj.bias.copy_(torch.randn(mod.proj.bias.shape, generator=g) * 0.05)
    return m


def test_ane_form_matches_the_training_form():
    """Input normalisation folded into the first conv (ImageType bias only) + 1x1-conv conditioning: the same depth to < 1e-3 relative, incl. zero padding."""
    m = _trained_like_fastvit()
    f = copy.deepcopy(m).fuse_for_export().fold_input_norm().cond_to_conv().eval()
    assert f.prenorm and f.trunk.conv is not None and all(fl.conv is not None for fl in f.film)
    x = torch.rand(2, 3, 96, 128, generator=torch.Generator().manual_seed(1))
    scale, bias = f.input_norm()
    assert scale == 1.0 and len(bias) == 3
    z = x * 255.0 * scale + torch.tensor(bias).view(1, 3, 1, 1)
    for cond in (torch.zeros(2, S.COND_DIM), S.cond_features(torch.tensor([1.35, 1.7]), torch.tensor([12.0, -5.0]))):
        ref = torch.exp(m(x, cond))
        got = torch.exp(f(z, cond))
        assert float(((got - ref).abs() / ref).max()) < 1e-3
    assert float((torch.exp(m(x, S.cond_features(1.7, -5.0)[None].expand(2, -1))) - torch.exp(m(x, torch.zeros(2, S.COND_DIM)))).abs().max()) > 1e-4  # the test sees the conditioning


def test_ane_form_has_no_linear_and_the_input_bias_is_the_mean():
    f = copy.deepcopy(_trained_like_fastvit()).fuse_for_export().fold_input_norm().cond_to_conv()
    used = [n for n, mod in f.named_modules() if isinstance(mod, torch.nn.Linear) and not n.endswith((".fc", ".proj"))]
    assert not used
    assert f.input_norm()[1] == pytest.approx([-255.0 * v for v in S.IMAGENET_MEAN])
