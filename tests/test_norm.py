"""LayerNorm32 (KlayGen: row chunks) must stay bit-identical to the published float32 formula, without whole-tensor
float32 copies."""
import pytest
import torch
import torch.nn.functional as F

from sparc3d.nn.norm import LayerNorm32

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_bit_identical_to_published(affine, dtype):
    torch.manual_seed(0)
    norm = LayerNorm32(96, elementwise_affine=affine, eps=1e-6).to(DEV)
    if affine:
        with torch.no_grad():
            norm.weight.uniform_(0.5, 1.5)
            norm.bias.uniform_(-0.3, 0.3)
    norm.chunk_rows = 1000
    x = (torch.randn(5_003, 96, device=DEV) * 2 + 0.5).to(dtype)
    with torch.inference_mode():
        ours = norm(x)
        published = F.layer_norm(x.float(), norm.normalized_shape, norm.weight, norm.bias, norm.eps).to(dtype)
    assert ours.dtype == dtype
    assert torch.equal(ours, published)


@pytest.mark.skipif(DEV != "cuda", reason="memory is measured on the GPU")
def test_no_float32_copy_of_the_whole_tensor():
    norm = LayerNorm32(4224, elementwise_affine=True, eps=1e-6).to(DEV)
    x = torch.randn(40_000, 4224, device=DEV, dtype=torch.float16)          # 338 MB
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with torch.inference_mode():
        norm(x)
    transient = torch.cuda.max_memory_allocated() - base
    assert transient < x.numel() * 2 + (160 << 20)                           # fp16 output plus bounded chunks


def _published_resblock_forward(block, x, embedding):
    """SparseResBlock3d.forward as published (out-of-place SiLU)."""
    scale, shift = block.emb_layers(embedding).to(x.dtype).chunk(2, dim=1)
    if block.updown is not None:
        x = block.updown(x)
    h = x.replace(block.norm1(x.feats))
    h = h.replace(F.silu(h.feats))
    h = block.conv1(h)
    h = h.replace(block.norm2(h.feats)) * (1 + scale) + shift
    h = h.replace(F.silu(h.feats))
    h = block.conv2(h)
    h = h.replace(F.silu(h.feats))
    return block.linear(h) + block.skip_connection(x)


@pytest.mark.skipif(DEV != "cuda", reason="sparse convolution needs CUDA")
def test_resblock_matches_published_and_keeps_input():
    from sparc3d.models.transformers.sparc3d_transformer import SparseResBlock3d
    from sparc3d.nn.sparse.basic import SparseTensor
    torch.manual_seed(1)
    from sparc3d.nn.utils import convert_module_to_f16
    block = SparseResBlock3d(64, 32, out_channels=48).to(DEV)
    with torch.no_grad():
        for p in block.parameters():
            p.normal_(0, 0.05)
    block.apply(convert_module_to_f16)                                        # as the transformer does
    g = torch.stack(torch.meshgrid(*[torch.arange(24)] * 3, indexing="ij"), -1).reshape(-1, 3)
    g = g[(g.float() - 11.5).norm(dim=1).sub(8).abs() < 1.5].int()
    coords = torch.cat([torch.zeros(len(g), 1, dtype=torch.int32), g], 1).to(DEV)
    feats = torch.randn(len(g), 64, device=DEV, dtype=torch.float16)
    emb = torch.randn(1, 32, device=DEV, dtype=torch.float16)               # the transformer passes it in fp16
    with torch.inference_mode():
        ref = _published_resblock_forward(block, SparseTensor(feats=feats.clone(), coords=coords), emb).feats
        before = feats.clone()
        ours = block(SparseTensor(feats=feats, coords=coords), emb).feats
    assert torch.equal(feats, before)
    assert torch.equal(ours, ref)
