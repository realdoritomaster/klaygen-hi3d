"""Variable-length full flash attention for sparse feature sequences."""

# Adapted from Microsoft TRELLIS under the MIT License.
# Modified for SPARC3D: variable-length flash attention only.
# KlayGen modification (klaygen-hi3d): flash-attn replaced by xformers (or PyTorch SDPA when xformers is
# absent), one call per batch element, so no compiled flash-attn wheel is needed on Windows.

from __future__ import annotations

import torch

from ..basic import SparseTensor


import torch.nn.functional as F


def _lengths(tensor: SparseTensor) -> list[int]:
    return [span.stop - span.start for span in tensor.layout]


def _xformers_attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """[Lq, H, D], [Lk, H, D], [Lk, H, D] -> [Lq, H, D] with xformers (FlashAttention-2 on Windows)."""
    import xformers.ops as xops

    return xops.memory_efficient_attention(q[None], k[None], v[None])[0]


def _sdpa_attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """[Lq, H, D], [Lk, H, D], [Lk, H, D] -> [Lq, H, D] with PyTorch SDPA, cuDNN kernel first."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    backends = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    with sdpa_kernel(backends):
        out = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])
    return out[0].transpose(0, 1)


def _pick_kernel():
    try:
        import xformers.ops  # noqa: F401
    except ImportError:
        return _sdpa_attend
    return _xformers_attend


_attend = _pick_kernel()


def sparse_scaled_dot_product_attention(
    query: SparseTensor, kv: torch.Tensor | None = None
) -> SparseTensor:
    """Apply full attention over each batch element of sparse queries.

    Args:
        query: Packed sparse ``qkv`` of shape ``[N, 3, H, D]`` for self-attention,
            or sparse queries ``[N, H, D]`` when ``kv`` is given.
        kv: Dense packed keys and values ``[B, L, 2, H, D]`` for cross-attention;
            ``None`` selects self-attention over the packed ``query``.

    Returns:
        Sparse output over the query's coordinates.

    Raises:
        TypeError: ``query`` is not sparse.
        ValueError: ``kv`` does not share the query's batch size.
    """
    if not isinstance(query, SparseTensor):
        raise TypeError("Sparc3D sparse attention requires sparse queries")
    feats = query.feats
    if kv is None:
        parts = [_attend(*feats[span].unbind(1)) for span in query.layout]
        return query.replace(torch.cat(parts, 0))
    if kv.shape[0] != query.shape[0]:
        raise ValueError("query and context batch sizes must match")
    parts = [_attend(feats[span], *kv[b].unbind(1)) for b, span in enumerate(query.layout)]
    return query.replace(torch.cat(parts, 0))
