"""Numerically stable normalization layers for the sparse transformer."""

# Adapted from Microsoft TRELLIS under the MIT License.
# Modified for SPARC3D to retain float32 layer normalization only.

from __future__ import annotations

import torch
from torch import nn


class LayerNorm32(nn.LayerNorm):
    """Layer normalization with float32 statistics and input-dtype output."""

    chunk_rows: int | None = None
    """Rows per chunk; ``None`` picks about 16M elements. Rows are independent, so results are unchanged."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize ``x`` in float32 and restore its dtype.

        KlayGen modification (klaygen-hi3d): row chunks written straight into an output of the
        input dtype, instead of float32 copies of the whole tensor (3.4 GB at the
        transformer's 81k-voxel, 4224-channel output block).
        """
        if x.dtype == torch.float32 or (self.chunk_rows is None and x.numel() <= (1 << 24)):
            return super().forward(x.float()).to(x.dtype)
        flat = x.reshape(-1, x.shape[-1])
        out = torch.empty_like(flat)
        rows = self.chunk_rows or max(1, (1 << 24) // x.shape[-1])
        for start in range(0, flat.shape[0], rows):
            out[start:start + rows] = super().forward(flat[start:start + rows].float())
        return out.view(x.shape)
