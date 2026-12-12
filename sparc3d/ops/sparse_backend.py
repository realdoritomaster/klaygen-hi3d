"""Sparse-convolution primitives built on spconv."""

from __future__ import annotations

from math import prod
from typing import Any, Optional, Tuple

import torch
from torch import nn

_SPARSE_CONV_FLAG = "_sparc3d_sparse_conv"
"""Instance attribute marking a module that consumes and returns a sparse tensor."""

_SPCONV_INT32_BYTE_LIMIT = 2**31 - 1
"""Largest input matrix spconv's implicit-GEMM indexing can address."""

_CHUNKED_PATH_BYTES = 512 << 20
"""KlayGen: convolutions whose float32 feature matrix reaches this size take the chunked path (always below
the int32 limit above, so the published large-input path is no longer needed)."""

_CHUNK_BYTES = 96 << 20
"""KlayGen: bytes of gathered neighbours (input dtype plus float32 copy) per chunk."""

_spconv_conv_class: Optional[type] = None


def _spconv():
    """Import spconv's PyTorch namespace, with an actionable error if it is absent."""
    try:
        import spconv.pytorch as spconv
    except ImportError as error:
        raise ImportError(
            "the sparse autoencoder needs spconv; install sparc3d[inference]"
        ) from error
    return spconv


def _submanifold_conv_class() -> type:
    """Build (once) a submanifold convolution that ignores autocast and preserves dtype.

    The released weights require a convolution that returns whatever precision its input
    features carry and casts its kernel to match, regardless of any enclosing autocast
    context. Stock spconv does the opposite: it downcasts under autocast, and outside one
    it has no kernel for half features at all. The subclass restores the required
    behaviour, at the cost of running the GEMM in the weight's precision.
    """
    global _spconv_conv_class
    if _spconv_conv_class is not None:
        return _spconv_conv_class

    spconv = _spconv()

    class SubMConv3d(spconv.SubMConv3d):
        def _neighbour_table(self, input: Any) -> torch.Tensor:
            """``[N, K]`` int32 input row feeding each output row through each kernel offset, ``-1`` if none.

            Built once from spconv's native submanifold pairs, which list each offset below
            the centre once and imply its mirror offset.
            """
            from spconv.pytorch import ops

            _, pairs, pair_counts = ops.get_indice_pairs(
                input.indices,
                input.batch_size,
                input.spatial_shape,
                _spconv().ConvAlgo.Native,
                self.kernel_size,
                self.stride,
                self.padding,
                self.dilation,
                self.output_padding,
                True,
                False,
            )
            n = input.indices.shape[0]
            kernel_volume = prod(self.kernel_size)
            center = kernel_volume // 2
            table = torch.full((n, kernel_volume), -1, dtype=torch.int32, device=input.indices.device)
            table[:, center] = torch.arange(n, dtype=torch.int32, device=table.device)
            for offset in range(center):
                count = int(pair_counts[offset])
                source = pairs[0, offset, :count].long()
                target = pairs[1, offset, :count].long()
                table[target, offset] = source.int()
                table[source, kernel_volume - 1 - offset] = target.int()
            del pairs
            return table

        def chunked(
            self,
            input: Any,
            prepare: Optional[Any] = None,
            out_dtype: Optional[torch.dtype] = None,
            add_to: Optional[torch.Tensor] = None,
        ) -> Any:
            """Submanifold convolution in float32 arithmetic, chunked over output rows.

            KlayGen modification (klaygen-hi3d): replaces casting the whole cloud to float32, a float32
            output and a cast back (about 5x the feature bytes at a 1024 decode). Each chunk
            gathers its neighbours in the input dtype, multiplies in the weight's precision and is
            written straight into an output of the input dtype.

            Args:
                input: spconv sparse tensor.
                prepare: Optional ``prepare(gathered, idx)`` that edits the float32 neighbour
                    features ``[n, K, C]`` in place before the multiply (a fused norm and
                    activation); ``idx`` holds their rows. Missing neighbours are zeroed after it.
                out_dtype: Output dtype; the input's when ``None``.
                add_to: Optional ``[N, out_channels]`` tensor the result is added into, in
                    place, after rounding to ``out_dtype`` (a residual shortcut that is not
                    needed afterwards); it is returned as the features.
            """
            key = f"{self.indice_key}_table"
            cached = input.indice_dict.get(key)
            if cached is not None and cached[0] == input.indices.data_ptr() and cached[1].shape[0] == input.indices.shape[0]:
                table = cached[1]
            else:
                table = self._neighbour_table(input)
                input.indice_dict[key] = (input.indices.data_ptr(), table)
            feats = input.features
            n = feats.shape[0]
            kernel_volume = prod(self.kernel_size)
            weight = self.weight.reshape(self.out_channels, kernel_volume * self.in_channels).float().t().contiguous()
            bias = self.bias.float() if self.bias is not None else None
            out_dtype = out_dtype or feats.dtype
            out = add_to if add_to is not None else torch.empty((n, self.out_channels), dtype=out_dtype, device=feats.device)
            per_row = kernel_volume * self.in_channels * (feats.element_size() + (8 if prepare else 4))
            rows = max(1, _CHUNK_BYTES // per_row)
            for start in range(0, n, rows):
                idx = table[start:start + rows].long()
                missing = (idx < 0).unsqueeze(-1)
                idx.clamp_(min=0)
                gathered = feats[idx].to(torch.float32)
                if prepare is not None:
                    prepare(gathered, idx)
                gathered.masked_fill_(missing, 0)
                product = gathered.reshape(idx.shape[0], -1) @ weight
                del gathered, missing
                if bias is not None:
                    product.add_(bias)
                if add_to is not None:
                    out[start:start + rows].add_(product.to(out_dtype))
                else:
                    out[start:start + rows].copy_(product)
                del product, idx
            return input.replace_feature(out)

        def forward(self, input: Any) -> Any:
            feats_dtype = input.features.dtype
            float_bytes = input.features.numel() * max(4, self.weight.element_size())
            with torch.autocast("cuda", enabled=False):
                if float_bytes >= _CHUNKED_PATH_BYTES:
                    return self.chunked(input)
                if feats_dtype != self.weight.dtype:
                    input = input.replace_feature(input.features.to(self.weight.dtype))
                out = super().forward(input)
                if out.features.dtype != feats_dtype:
                    out = out.replace_feature(out.features.to(feats_dtype))
            return out

    _spconv_conv_class = SubMConv3d
    return _spconv_conv_class


def Conv3d(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: Optional[int] = None,
    bias: bool = True,
) -> nn.Module:
    """Build a submanifold sparse convolution.

    A submanifold convolution keeps the input's occupied coordinates and their row
    order, which is what lets the surrounding code index features positionally.

    Args:
        in_channels: Input channels.
        out_channels: Output channels.
        kernel_size: Cubic kernel extent; must be odd.
        stride: Only ``1`` is supported; a strided convolution would change the
            occupied set and is not part of this architecture.
        padding: Only the submanifold value ``kernel_size // 2`` (or ``None``, which
            means the same) is supported.
        bias: Whether to add a per-output-channel bias.

    Returns:
        A module taking and returning an spconv sparse tensor.

    Raises:
        ValueError: ``kernel_size`` is even, or ``stride``/``padding`` are not the
            submanifold configuration.
    """
    if kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be odd, got {kernel_size}")
    if stride != 1:
        raise ValueError(f"only stride 1 is supported, got {stride}")
    if padding is not None and padding != kernel_size // 2:
        raise ValueError(
            f"only submanifold padding {kernel_size // 2} is supported, got {padding}"
        )

    conv = _submanifold_conv_class()(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        bias=bias,
        # Submanifold output coordinates always equal the input's, so every
        # convolution over one tensor lineage can share the cached index pairs.
        indice_key=f"subm{kernel_size}",
    )
    setattr(conv, _SPARSE_CONV_FLAG, True)
    return conv


def is_sparse_conv(module: nn.Module) -> bool:
    """Return whether ``module`` was built by :func:`Conv3d`."""
    return getattr(module, _SPARSE_CONV_FLAG, False)


def sparse_tensor(
    feats: torch.Tensor,
    coords: torch.Tensor,
    spatial_shape: Optional[Tuple[int, int, int]] = None,
) -> Any:
    """Wrap features and coordinates in an spconv sparse tensor.

    Args:
        feats: Features ``[N, C]``.
        coords: Integer coordinates ``[N, 4]`` laid out as ``[batch, x, y, z]``.
        spatial_shape: Grid extent per axis; derived from ``coords`` when ``None``.

    Returns:
        The spconv sparse tensor.

    Raises:
        ValueError: ``coords`` is not ``[N, 4]``, holds negative entries, or exceeds
            ``spatial_shape``.
    """
    if coords.ndim != 2 or coords.shape[1] != 4:
        raise ValueError(f"expected coords [N, 4], got {tuple(coords.shape)}")
    coords = coords.int().contiguous()

    spconv = _spconv()
    grid = coords[:, 1:]
    if int(grid.min()) < 0:
        raise ValueError("grid coordinates must be non-negative")
    extent = (grid.max(dim=0).values + 1).tolist()
    if spatial_shape is None:
        spatial_shape = tuple(extent)
    elif any(bound < size for bound, size in zip(spatial_shape, extent)):
        raise ValueError(
            f"grid coordinates reach {extent}, outside spatial_shape {spatial_shape}"
        )
    return spconv.SparseConvTensor(
        features=feats,
        indices=coords,
        spatial_shape=list(spatial_shape),
        batch_size=int(coords[:, 0].max()) + 1,
    )


def get_feats(tensor: Any) -> torch.Tensor:
    """Return the feature matrix of a sparse tensor."""
    return tensor.features


def replace_feats(tensor: Any, feats: torch.Tensor) -> Any:
    """Return a sparse tensor with the same coordinates and new features.

    spconv rejects assignment to ``features``, so the result may be a different
    object than ``tensor``; callers must use the returned value.

    Args:
        tensor: Sparse tensor.
        feats: Replacement features ``[N, C]``, one row per coordinate.

    Returns:
        The updated sparse tensor.

    Raises:
        ValueError: ``feats`` has a different number of rows than the tensor holds.
    """
    current = get_feats(tensor)
    if feats.shape[0] != current.shape[0]:
        raise ValueError(
            f"expected {current.shape[0]} rows to match the coordinates, "
            f"got {feats.shape[0]}"
        )
    return tensor.replace_feature(feats)
