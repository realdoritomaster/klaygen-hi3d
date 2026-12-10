"""Sparse attention without flash-attn must equal plain softmax attention per batch element."""
import math

import pytest
import torch

from sparc3d.nn.sparse.basic import SparseTensor
from sparc3d.nn.sparse.attention.full_attn import sparse_scaled_dot_product_attention

DEV = "cuda" if torch.cuda.is_available() else "cpu"
H, D = 4, 32
LENGTHS = [5, 7]


def _sparse(feats: torch.Tensor) -> SparseTensor:
    batch = torch.cat([torch.full((n,), b, dtype=torch.int32) for b, n in enumerate(LENGTHS)])
    xyz = torch.arange(sum(LENGTHS), dtype=torch.int32)[:, None].repeat(1, 3)
    return SparseTensor(feats=feats, coords=torch.cat([batch[:, None], xyz], 1).to(feats.device))


def _reference(q, k, v):
    """[L, H, D] each -> [Lq, H, D], float32 softmax attention."""
    w = torch.einsum("qhd,khd->hqk", q.float(), k.float()) / math.sqrt(q.shape[-1])
    return torch.einsum("hqk,khd->qhd", w.softmax(-1), v.float())


def test_self_attention_matches_reference():
    torch.manual_seed(0)
    qkv = torch.randn(sum(LENGTHS), 3, H, D, device=DEV, dtype=torch.float16)
    out = sparse_scaled_dot_product_attention(_sparse(qkv)).feats
    start = 0
    for n in LENGTHS:
        q, k, v = qkv[start:start + n].unbind(1)
        torch.testing.assert_close(out[start:start + n].float(), _reference(q, k, v), atol=3e-3, rtol=3e-3)
        start += n


def test_cross_attention_matches_reference():
    torch.manual_seed(1)
    query = torch.randn(sum(LENGTHS), H, D, device=DEV, dtype=torch.float16)
    kv = torch.randn(len(LENGTHS), 9, 2, H, D, device=DEV, dtype=torch.float16)
    out = sparse_scaled_dot_product_attention(_sparse(query), kv).feats
    start = 0
    for b, n in enumerate(LENGTHS):
        k, v = kv[b].unbind(1)
        torch.testing.assert_close(out[start:start + n].float(), _reference(query[start:start + n], k, v),
                                   atol=3e-3, rtol=3e-3)
        start += n


def test_batch_mismatch_rejected():
    query = torch.randn(sum(LENGTHS), H, D, device=DEV, dtype=torch.float16)
    kv = torch.randn(3, 9, 2, H, D, device=DEV, dtype=torch.float16)
    with pytest.raises(ValueError):
        sparse_scaled_dot_product_attention(_sparse(query), kv)


def _windowed_reference(qkv, cu_seqlens):
    out = []
    for a, b in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
        q, k, v = qkv[a:b].unbind(1)
        out.append(_reference(q, k, v))
    return torch.cat(out, 0)


@pytest.mark.parametrize("lengths", [[48, 48, 48], [30], [48, 48, 17]])
def test_window_attention_matches_reference(lengths):
    from sparc3d.models.autoencoders.blocks import window_attention
    torch.manual_seed(2)
    qkv = torch.randn(sum(lengths), 3, H, D, device=DEV, dtype=torch.float16)
    cu = torch.tensor([0, *lengths], device=DEV, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    out = window_attention(qkv, cu, patch_size=48, chunk=2)
    torch.testing.assert_close(out.float(), _windowed_reference(qkv, cu), atol=3e-3, rtol=3e-3)


@pytest.mark.parametrize("kernel", ["xformers", "sdpa"])
def test_each_kernel_matches_reference(kernel):
    import sparc3d.nn.sparse.attention.full_attn as fa
    if kernel == "xformers":
        pytest.importorskip("xformers.ops")
    fn = {"xformers": fa._xformers_attend, "sdpa": fa._sdpa_attend}[kernel]
    torch.manual_seed(3)
    q, k, v = torch.randn(3, 300, H, D, device=DEV, dtype=torch.float16).unbind(0)
    torch.testing.assert_close(fn(q, k, v).float(), _reference(q, k, v), atol=3e-3, rtol=3e-3)
