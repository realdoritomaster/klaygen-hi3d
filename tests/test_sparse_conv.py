"""The low-memory submanifold convolution (KlayGen rewrite) must equal stock spconv in float32 arithmetic and
return the input's dtype without whole-cloud float32 copies; Swish must stay bit-identical."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="spconv needs CUDA")

from sparc3d.models.autoencoders.blocks import Swish  # noqa: E402
from sparc3d.ops import sparse_backend as sb  # noqa: E402


def _shell(n_side=48, seed=0):
    """Voxels of a sphere shell in an n_side^3 grid: realistic surface neighbourhoods."""
    g = torch.stack(torch.meshgrid(*[torch.arange(n_side)] * 3, indexing="ij"), -1).reshape(-1, 3)
    r = (g.float() - n_side / 2 + 0.5).norm(dim=1)
    g = g[(r > n_side * 0.35) & (r < n_side * 0.35 + 2.0)]
    coords = torch.cat([torch.zeros(len(g), 1, dtype=torch.int32), g.int()], 1).cuda()
    return coords


def _conv(cin=32, cout=48):
    torch.manual_seed(0)
    conv = sb.Conv3d(cin, cout, kernel_size=3).cuda()
    with torch.no_grad():
        conv.bias.uniform_(-0.1, 0.1)
    return conv


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_chunked_path_matches_stock_spconv(dtype, monkeypatch):
    coords = _shell()
    feats = torch.randn(len(coords), 32, device="cuda")
    conv = _conv()
    with torch.inference_mode():
        stock = conv(sb.sparse_tensor(feats.clone(), coords)).features          # small input: stock path, fp32
        monkeypatch.setattr(sb, "_CHUNKED_PATH_BYTES", 0)
        ours = conv(sb.sparse_tensor(feats.to(dtype), coords))
    assert ours.features.dtype == dtype
    tol = 2e-3 if dtype == torch.float16 else 1e-4
    ref = conv(sb.sparse_tensor(feats.to(dtype).float(), coords)).features if dtype == torch.float16 else stock
    torch.testing.assert_close(ours.features.float(), ref, atol=tol, rtol=tol)


def test_chunked_path_reuses_its_neighbour_table(monkeypatch):
    coords = _shell()
    conv = _conv(32, 32)
    monkeypatch.setattr(sb, "_CHUNKED_PATH_BYTES", 0)
    with torch.inference_mode():
        x = conv(sb.sparse_tensor(torch.randn(len(coords), 32, device="cuda"), coords))
        keys = set(x.indice_dict)
        y = conv(x)
    assert any("table" in str(k) for k in keys)
    assert set(y.indice_dict) == keys


def test_chunked_path_has_no_float32_copy_of_the_cloud(monkeypatch):
    coords = _shell(400)                                                       # ~490k voxels
    assert len(coords) > 400_000
    feats = torch.randn(len(coords), 128, device="cuda", dtype=torch.float16)
    conv = _conv(128, 128)
    monkeypatch.setattr(sb, "_CHUNKED_PATH_BYTES", 0)
    with torch.inference_mode():
        x = sb.sparse_tensor(feats, coords)
        conv(x)                                                                # builds and caches the table
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        conv(x)
    transient = torch.cuda.max_memory_allocated() - base
    out_bytes = feats.numel() * 2
    assert transient < out_bytes + 1.5 * sb._CHUNK_BYTES                         # the fp16 output plus bounded chunks


def test_swish_bit_identical_and_light():
    x = torch.randn(3_000_000, 16, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with torch.inference_mode():
        y = Swish()(x)
    transient = torch.cuda.max_memory_allocated() - base
    assert torch.equal(y, x * torch.sigmoid(x))
    assert transient < 1.25 * x.numel() * 2


def _sparse_point(feats, coords):
    from sparc3d.structures.point import Point
    p = Point({"feat": feats, "batch": coords[:, 0].long(), "grid_coord": coords[:, 1:].int()})
    p.is_sparsified = False
    p.is_serialized = False
    p.sparsify()
    return p


def test_conv_out_fused_matches_published(monkeypatch):
    """ConvOut (group norm, Swish, conv) fused per chunk must equal the published float32 route."""
    from sparc3d.models.autoencoders.blocks import ConvOut
    coords = _shell()
    torch.manual_seed(5)
    feats = (torch.randn(len(coords), 128, device="cuda") * 0.7 + 0.3).half()
    head = ConvOut(128, 40).cuda()
    with torch.no_grad():
        list(head.conv._modules.values())[0].weights.uniform_(0.5, 1.5)
        list(head.conv._modules.values())[0].bias.uniform_(-0.2, 0.2)
    with torch.inference_mode():
        ref = _sparse_point(feats.clone(), coords)
        ref.update_feat(ref.feat.float())
        ref = head.conv(ref)                                       # published route, stock conv path
        monkeypatch.setattr(sb, "_CHUNKED_PATH_BYTES", 0)
        out = head(_sparse_point(feats.clone(), coords))
    assert out.feat.dtype == torch.float32
    torch.testing.assert_close(out["sdf_sign"], ref.feat[:, :8], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out.feat, ref.feat[:, 8:], atol=1e-4, rtol=1e-4)


def test_conv_out_has_no_float32_copy_of_the_cloud(monkeypatch):
    from sparc3d.models.autoencoders.blocks import ConvOut
    coords = _shell(400)
    assert len(coords) > 400_000
    feats = torch.randn(len(coords), 128, device="cuda", dtype=torch.float16)
    head = ConvOut(128, 40).cuda()
    monkeypatch.setattr(sb, "_CHUNKED_PATH_BYTES", 0)
    with torch.inference_mode():
        p = _sparse_point(feats, coords)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        head(p)
    transient = torch.cuda.max_memory_allocated() - base
    table_bytes = len(coords) * 27 * 4
    out_bytes = len(coords) * 40 * 4
    pairs_bytes = 2 * table_bytes                                               # spconv pairs while the table is built
    assert transient < table_bytes + pairs_bytes + out_bytes + 1.5 * sb._CHUNK_BYTES


def _published_cls_head(head, point):
    """SparseClsHead as published: whole cloud to float32, then norm, Swish, conv."""
    from sparc3d.structures.point import Point
    p = Point(dict(feat=point.feat.float(), sparse_conv_feat=point.sparse_conv_feat.replace_feature(point.feat.float()),
                   batch=point.batch))
    p.is_sparsified = True
    return head.fc(p).feat


def test_cls_head_fused_matches_published(monkeypatch):
    from sparc3d.models.autoencoders.blocks import SparseClsHead
    coords = _shell()
    torch.manual_seed(6)
    feats = (torch.randn(len(coords), 64, device="cuda") * 0.8 - 0.2).half()
    head = SparseClsHead(64, 8).cuda()
    with torch.no_grad():
        for p in head.parameters():
            p.normal_(0, 0.2)
    with torch.inference_mode():
        ref = _published_cls_head(head, _sparse_point(feats.clone(), coords))
        monkeypatch.setattr(sb, "_CHUNKED_PATH_BYTES", 0)
        out = head(_sparse_point(feats.clone(), coords)).feat
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


def test_unpooling_matches_published(monkeypatch):
    """Occupancy first, then the projection in chunks keeping only occupied children: same children, same features."""
    from sparc3d.models.autoencoders.blocks import SerializedUnpooling
    coords = _shell(32)
    torch.manual_seed(7)
    feats = torch.randn(len(coords), 32, device="cuda").half()
    up = SerializedUnpooling(32).cuda()
    with torch.no_grad():
        for p in up.parameters():
            if p.dtype.is_floating_point:
                p.normal_(0, 0.2)
    monkeypatch.setattr(sb, "_CHUNKED_PATH_BYTES", 0)
    with torch.inference_mode(), torch.autocast("cuda"):
        src = _sparse_point(feats.clone(), coords)
        src["resolution"] = 32
        proj = up.proj(src.feat)                                              # published order: projection first
        logits = up.cls_head(src).feat
        mask = logits.flatten() > 0
        ref_feat = proj.view(-1, 32)[mask]
        ref_grid = (src.grid_coord.unsqueeze(1) * 2 + up.inv_grid_coord.unsqueeze(0)).view(-1, 3)[mask]
        up.chunk_parents = 100
        src2 = _sparse_point(feats.clone(), coords)
        src2["resolution"] = 32
        out = up(src2)
    assert 0 < mask.sum() < mask.numel()
    assert torch.equal(out.grid_coord, ref_grid)
    torch.testing.assert_close(out.feat.float(), ref_feat.float(), atol=1e-3, rtol=1e-3)


def _published_resnet(block, point):
    shortcut = block.res_conv(point.feat) if block.res_conv is not None else point.feat
    return shortcut + block.block(point).feat


@pytest.mark.parametrize("cin,cout", [(64, 64), (64, 32)])
def test_resnet_block_fused_matches_published(cin, cout, monkeypatch):
    from sparc3d.models.autoencoders.blocks import SparseResnetBlock
    coords = _shell()
    torch.manual_seed(8)
    feats = (torch.randn(len(coords), cin, device="cuda") * 0.9 + 0.1).half()
    block = SparseResnetBlock(cin, cout).cuda()
    with torch.no_grad():
        for p in block.parameters():
            p.normal_(0, 0.1)
    monkeypatch.setattr(sb, "_CHUNKED_PATH_BYTES", 0)                       # both routes use the chunked conv
    with torch.inference_mode(), torch.autocast("cuda"):                     # the decoder runs under autocast
        ref = _published_resnet(block, _sparse_point(feats.clone(), coords))
        out = block(_sparse_point(feats.clone(), coords)).feat
    assert out.dtype == torch.float16
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-3, rtol=2e-3)


def test_resnet_block_fused_memory(monkeypatch):
    from sparc3d.models.autoencoders.blocks import SparseResnetBlock
    coords = _shell(400)
    feats = torch.randn(len(coords), 512, device="cuda", dtype=torch.float16)  # ~490 MB: feature arrays dominate
    block = SparseResnetBlock(512, 512).cuda()
    monkeypatch.setattr(sb, "_CHUNKED_PATH_BYTES", 0)
    with torch.inference_mode():
        p = _sparse_point(feats, coords)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        block(p)
    transient = torch.cuda.max_memory_allocated() - base
    feat_bytes = feats.numel() * 2
    table_and_pairs = len(coords) * 27 * 4 * 3
    assert transient < 1.25 * feat_bytes + table_and_pairs + 1.5 * sb._CHUNK_BYTES  # the middle array, not three copies
