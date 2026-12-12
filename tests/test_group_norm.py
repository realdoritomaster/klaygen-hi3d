"""PointGroupNorm must normalise per batch element and group exactly like the published module, without
float32 copies of the whole cloud (KlayGen memory rewrite)."""
import pytest
import torch

from sparc3d.models.autoencoders.blocks import PointGroupNorm
from sparc3d.structures.point import Point

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _point(feat, batch):
    point = Point({"feat": feat, "batch": batch})
    point.is_sparsified = False
    return point


def _reference(feat, batch, gn):
    """float64 group norm with the published eps placement: mean = s/(n+eps), var = q/(n+eps) - mean^2."""
    x = feat.double()
    N, C = x.shape
    G, CP = gn.group, gn.channels_per_group
    out = torch.empty_like(x)
    for b in batch.unique():
        rows = batch == b
        xg = x[rows].view(-1, G, CP)
        n = xg.shape[0] * CP
        mean = xg.sum((0, 2)) / (n + gn.eps)
        var = xg.square().sum((0, 2)) / (n + gn.eps) - mean.square()
        out[rows] = ((xg - mean[None, :, None]) * torch.rsqrt(var + gn.eps)[None, :, None]).view(-1, C)
    return out * gn.weights.double() + gn.bias.double()


def _published(feat, batch, gn, split=8):
    """The published Hi3D v1.0 PointGroupNorm arithmetic (float32 moments via scatter_add), kept as the
    numerical reference: the decoder's occupancy pruning was tuned against exactly this."""
    feat = feat.float()
    N, C = feat.shape
    B = int(batch[-1] + 1)
    G, CP = gn.group, gn.channels_per_group
    fg = feat.view(N, G, CP)
    out = feat.new_zeros((N, G, CP))
    for start in range(0, G, split):
        end = min(start + split, G)
        sl = fg[:, start:end, :]
        idx = batch.view(-1, 1).expand(-1, end - start).long()
        sums = feat.new_zeros((B, end - start)).scatter_add(0, idx, sl.sum(dim=2))
        sums_sq = feat.new_zeros((B, end - start)).scatter_add(0, idx, sl.square().sum(dim=2))
        counts = torch.bincount(batch, minlength=B).float().view(B, 1) * CP
        mean = sums.div_(counts + gn.eps)
        var = sums_sq.div_(counts + gn.eps).sub_(mean.square())
        inv_std = torch.rsqrt(var + gn.eps)
        out[:, start:end, :] = sl.sub(mean.index_select(0, batch).unsqueeze(2)).mul_(inv_std.index_select(0, batch).unsqueeze(2))
    return out.view(N, C).mul_(gn.weights).add_(gn.bias)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_matches_published_arithmetic(dtype):
    torch.manual_seed(4)
    gn = PointGroupNorm(128).to(DEV)
    with torch.no_grad():
        gn.weights.uniform_(0.5, 1.5)
        gn.bias.uniform_(-0.2, 0.2)
    batch = torch.cat([torch.zeros(30_000, dtype=torch.long), torch.ones(50_000, dtype=torch.long)]).to(DEV)
    feat = (torch.randn(80_000, 128, device=DEV) + 0.5).to(dtype)  # realistic: cancellation noise stays small
    with torch.inference_mode():
        out = gn(_point(feat.clone(), batch)).feat
        ref = _published(feat, batch, gn).to(dtype)
    tol = 1e-3 if dtype == torch.float16 else 1e-5
    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_matches_reference_two_batches(dtype):
    torch.manual_seed(0)
    gn = PointGroupNorm(128).to(DEV)
    with torch.no_grad():
        gn.weights.uniform_(0.5, 1.5)
        gn.bias.uniform_(-0.2, 0.2)
    batch = torch.cat([torch.zeros(3000, dtype=torch.long), torch.ones(5000, dtype=torch.long)]).to(DEV)
    feat = (torch.randn(8000, 128, device=DEV) * 3 + 1).to(dtype)
    point = _point(feat.clone(), batch)
    with torch.inference_mode():
        out = gn(point).feat
    assert out.dtype == dtype
    tol = 2e-3 if dtype == torch.float16 else 1e-5
    torch.testing.assert_close(out.double(), _reference(feat, batch, gn), atol=tol, rtol=tol)


def test_groups_per_pass_does_not_change_results():
    torch.manual_seed(1)
    gn = PointGroupNorm(64).to(DEV)
    batch = torch.zeros(10_000, dtype=torch.long, device=DEV)
    feat = torch.randn(10_000, 64, device=DEV, dtype=torch.float16)
    with torch.inference_mode():
        a = gn(_point(feat.clone(), batch)).feat
        gn.groups_per_pass = 5
        b = gn(_point(feat.clone(), batch)).feat
    torch.testing.assert_close(a.float(), b.float(), atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(DEV != "cuda", reason="memory is measured on the GPU")
def test_no_float32_copy_of_the_cloud():
    gn = PointGroupNorm(128).to(DEV)
    batch = torch.zeros(1_000_000, dtype=torch.long, device=DEV)
    feat = torch.randn(1_000_000, 128, device=DEV, dtype=torch.float16)  # 256 MB
    point = _point(feat, batch)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with torch.inference_mode():
        gn(point)
    transient = torch.cuda.max_memory_allocated() - base
    assert transient < 1.5 * feat.numel() * feat.element_size()  # the fp16 output plus small chunks


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_input_features_left_untouched(dtype):
    """The residual block keeps ``point.feat`` as its shortcut, so normalising must not edit it in place."""
    gn = PointGroupNorm(64).to(DEV)
    batch = torch.zeros(5_000, dtype=torch.long, device=DEV)
    feat = torch.randn(5_000, 64, device=DEV, dtype=dtype)
    before = feat.clone()
    with torch.inference_mode():
        gn(_point(feat, batch))
    assert torch.equal(feat, before)
