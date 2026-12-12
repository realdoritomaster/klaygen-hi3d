"""Sparse PTv3 building blocks: norms, residual blocks, serialized attention, resampling.

Module and parameter names are load-bearing: they define the checkpoint key layout.
"""

# Adapted from Pointcept / Point Transformer V3 (Xiaoyang Wu et al.) under the
# MIT License. Modified for SPARC3D: specialized for the sparse mesh
# autoencoder, with the training paths and drop-path removed.

from __future__ import annotations

import warnings

import torch
from torch import nn

from sparc3d.ops import sparse_backend
from sparc3d.structures.point import Point
from sparc3d.structures.point_modules import PointModule, PointSequential
from sparc3d.utils.misc import batch2offset, offset2bincount
from sparc3d.utils.precision import force_fp32


def window_attention(
    qkv: torch.Tensor, cu_seqlens: torch.Tensor, patch_size: int, chunk: int = 32768
) -> torch.Tensor:
    """Self-attention within each window ``cu_seqlens[i]:cu_seqlens[i+1]`` of packed ``qkv``.

    KlayGen modification (klaygen-hi3d): replaces flash-attn's varlen kernel with PyTorch
    scaled_dot_product_attention. Full windows (``patch_size`` long) run batched,
    ``chunk`` windows at a time; any shorter window runs on its own.

    Args:
        qkv: ``[N, 3, H, D]`` packed queries, keys and values.
        cu_seqlens: ``[W + 1]`` int32 window boundaries.
        patch_size: Length of a full window.
        chunk: Full windows per SDPA call, bounding peak memory.

    Returns:
        ``[N, H, D]`` attention output.
    """
    import torch.nn.functional as F

    out = torch.empty_like(qkv[:, 0])
    bounds = cu_seqlens.tolist()
    full = [a for a, b in zip(bounds[:-1], bounds[1:]) if b - a == patch_size]
    rest = [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a != patch_size]
    if full:
        starts = torch.tensor(full, device=qkv.device)
        offsets = torch.arange(patch_size, device=qkv.device)
        for i in range(0, len(full), chunk):
            rows = (starts[i:i + chunk, None] + offsets).reshape(-1)
            q, k, v = qkv[rows].view(-1, patch_size, *qkv.shape[1:]).permute(2, 0, 3, 1, 4)
            out[rows] = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(-1, *qkv.shape[2:])
    for a, b in rest:
        q, k, v = qkv[a:b].permute(1, 2, 0, 3)[:, None]
        out[a:b] = F.scaled_dot_product_attention(q, k, v)[0].transpose(0, 1)
    return out


_RESNET_SKIP_POINTS = 12_000_000
"""Default ``SparseResnetBlock.skip_points``: above this token count the residual
blocks pass the point through untouched and warn. The 1024 path can exceed what a
full residual pass fits in memory, and the released weights were measured with this
guard active, so it is reproduced behavior rather than a tuning knob.

Deliberately the same number as ``pipelines.sparc3d_pipeline.DECODE_FEATURE_CEILING``,
but a different policy: this one degrades a single block, while the pipeline raises
when a *completed* decode is too large to feed another pass."""

_GROUP_NORM_SPLIT = 8
"""Groups normalized per iteration. Group statistics are independent, so this only
bounds the temporaries, not the result."""


class Swish(nn.Module):
    """``x * sigmoid(x)``."""

    chunk: int = 1 << 22
    """Elements per chunk (KlayGen modification: same arithmetic, no full-size sigmoid temporary)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the Swish activation elementwise."""
        flat = x.reshape(-1)
        out = torch.empty_like(flat)
        for start in range(0, flat.numel(), self.chunk):
            part = flat[start:start + self.chunk]
            torch.mul(part, torch.sigmoid(part), out=out[start:start + self.chunk])
        return out.view(x.shape)


class PointGroupNorm(PointModule):
    """Group normalization over the points of each batch element of a sparse point cloud."""

    def __init__(
        self,
        channels: int,
        group: int = 32,
        min_group_channels: int = 4,
        eps: float = 1e-6,
    ):
        """
        Args:
            channels: Feature channels.
            group: Requested number of groups; reduced when ``channels`` is too small
                to give every group ``min_group_channels`` channels.
            min_group_channels: Minimum channels per group.
            eps: Variance floor.

        Raises:
            ValueError: ``channels`` is not divisible by the resolved group count.
        """
        super().__init__()
        self.eps = eps
        self.group = group
        self.channels = channels
        self.min_group_channels = min_group_channels

        if self.min_group_channels * self.group > channels:
            self.group = channels // self.min_group_channels
        if self.group < 1 or channels % self.group != 0:
            raise ValueError(
                f"channels {channels} must be divisible by group {self.group}"
            )
        self.channels_per_group = channels // self.group

        self.weights = nn.Parameter(torch.ones(1, channels))
        self.bias = nn.Parameter(torch.zeros(1, channels))

    groups_per_pass: int = 2
    """Groups normalised per pass. Groups are independent, so this changes memory, not results."""

    def moments(self, feat: torch.Tensor, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per (batch element, group) mean and inverse std, ``[B, G]`` float32, published arithmetic.

        Float32 moments accumulated with ``scatter_add`` and ``E[x^2] - mean^2``, a couple of
        groups at a time. The decoder's occupancy pruning is sensitive to these exact numerics.
        """
        N, C = feat.shape
        B = int(batch[-1] + 1)
        G = self.group
        CP = self.channels_per_group
        feat_group = feat.view(N, G, CP)
        counts = torch.bincount(batch, minlength=B).float().view(B, 1) * CP
        means, inv_stds = [], []
        with torch.amp.autocast(device_type=feat.device.type, enabled=False):
            for start in range(0, G, self.groups_per_pass):
                end = min(start + self.groups_per_pass, G)
                feat_slice = feat_group[:, start:end, :].float()
                batch_idx = batch.view(-1, 1).expand(-1, end - start).long()
                sums = feat_slice.new_zeros((B, end - start)).scatter_add(0, batch_idx, feat_slice.sum(dim=2))
                sums_sq = feat_slice.new_zeros((B, end - start)).scatter_add(
                    0, batch_idx, feat_slice.square().sum(dim=2)
                )
                del feat_slice
                mean = sums.div_(counts + self.eps)
                var = sums_sq.div_(counts + self.eps).sub_(mean.square())
                means.append(mean)
                inv_stds.append(torch.rsqrt(var + self.eps))
        return torch.cat(means, 1), torch.cat(inv_stds, 1)

    def normalize_(
        self, x: torch.Tensor, rows: torch.Tensor, mean: torch.Tensor, inv_std: torch.Tensor
    ) -> torch.Tensor:
        """Normalise float32 ``x`` ``[n, C]`` in place; ``rows`` holds each row's batch element."""
        G, CP = self.group, self.channels_per_group
        xg = x.view(-1, G, CP)
        xg.sub_(mean.index_select(0, rows).unsqueeze(2))
        xg.mul_(inv_std.index_select(0, rows).unsqueeze(2))
        xg.mul_(self.weights.float().view(1, G, CP)).add_(self.bias.float().view(1, G, CP))
        return x

    def forward(self, point: Point) -> Point:
        """Normalize ``point.feat`` per batch element and group, in float32.

        KlayGen modification (klaygen-hi3d): the published arithmetic unchanged, but run a couple of
        groups at a time and written straight into an output of the input dtype, instead of
        float32 copies of the whole cloud.
        """
        feat = point.feat
        batch = point.batch.detach().clone().long()
        N, C = feat.shape
        G, CP = self.group, self.channels_per_group
        mean, inv_std = self.moments(feat, batch)
        out = torch.empty_like(feat)
        out_group = out.view(N, G, CP)
        feat_group = feat.view(N, G, CP)
        weight = self.weights.float().view(1, G, CP)
        bias = self.bias.float().view(1, G, CP)
        with torch.amp.autocast(device_type=feat.device.type, enabled=False):
            for start in range(0, G, self.groups_per_pass):
                end = min(start + self.groups_per_pass, G)
                feat_slice = feat_group[:, start:end, :].to(torch.float32, copy=True)
                feat_slice.sub_(mean[:, start:end].index_select(0, batch).unsqueeze(2))
                feat_slice.mul_(inv_std[:, start:end].index_select(0, batch).unsqueeze(2))
                feat_slice.mul_(weight[:, start:end]).add_(bias[:, start:end])
                out_group[:, start:end, :] = feat_slice
                del feat_slice
        point.update_feat(out)
        return point



def _chunked(feat: torch.Tensor) -> bool:
    """Whether a convolution over ``feat`` takes the chunked path (KlayGen): fusion is used only there."""
    return feat.numel() * 4 >= sparse_backend._CHUNKED_PATH_BYTES


def _norm_swish_conv(
    norm: "PointGroupNorm",
    conv: nn.Module,
    sparse,
    feat: torch.Tensor,
    batch: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    act_dtype: torch.dtype | None = None,
    add_to: torch.Tensor | None = None,
):
    """``conv(Swish(norm(feat)))`` with the norm and Swish applied to each chunk's gathered neighbours.

    KlayGen addition (klaygen-hi3d). ``act_dtype`` is the dtype the published route stores the norm
    and Swish outputs in (they are rounded to it here too); ``None`` keeps them in float32, as
    the float32 heads do. Run with autocast disabled.
    """
    mean, inv_std = norm.moments(feat, batch)

    def prepare(gathered: torch.Tensor, idx: torch.Tensor) -> None:
        norm.normalize_(gathered.view(-1, gathered.shape[-1]), batch[idx].reshape(-1), mean, inv_std)
        if act_dtype is None or act_dtype == torch.float32:
            gathered.mul_(torch.sigmoid(gathered))
        else:
            stored = gathered.to(act_dtype)
            gathered.copy_(stored * torch.sigmoid(stored))

    return conv.chunked(sparse, prepare=prepare, out_dtype=out_dtype, add_to=add_to)


class LayerNormFP32(nn.LayerNorm):
    """Layer norm that always computes in float32, then restores the input dtype."""

    @force_fp32(mode="convert_back")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize the last dimension of ``x`` in float32."""
        return super().forward(x)


class MLP(nn.Module):
    """Two-layer feed-forward block."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int | None = None,
        out_channels: int | None = None,
        act_layer: type[nn.Module] = nn.GELU,
    ):
        """
        Args:
            in_channels: Input channels.
            hidden_channels: Width of the hidden layer; defaults to ``in_channels``.
            out_channels: Output channels; defaults to ``in_channels``.
            act_layer: Activation constructed between the two linear layers.
        """
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or in_channels
        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``x`` through the hidden layer and back."""
        return self.fc2(self.act(self.fc1(x)))


class SparseClsHead(PointModule):
    """Per-voxel classification head, used to predict octree occupancy on upsampling."""

    def __init__(self, in_channels: int, out_channels: int):
        """
        Args:
            in_channels: Input feature channels.
            out_channels: Logits emitted per voxel; eight for octree occupancy.
        """
        super().__init__()
        self.fc = PointSequential(
            PointGroupNorm(in_channels),
            Swish(),
            sparse_backend.Conv3d(
                in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True
            ),
        )

    def forward(self, point: Point) -> Point:
        """Return a point whose ``feat`` holds the per-voxel occupancy logits."""
        # KlayGen modification (klaygen-hi3d): on large clouds the float32 norm and Swish are applied
        # per convolution chunk instead of converting the whole cloud to float32 (which also
        # converted the caller's point in place). Same float32 arithmetic.
        if _chunked(point.feat):
            norm, _, conv = self.fc._modules.values()
            with torch.amp.autocast(device_type=point.feat.device.type, enabled=False):
                sparse = _norm_swish_conv(norm, conv, point.sparse_conv_feat, point.feat, point.batch.long(),
                                          out_dtype=torch.float32)
            head_point = Point(dict(feat=sparse_backend.get_feats(sparse), sparse_conv_feat=sparse, batch=point.batch))
            head_point.is_sparsified = True
            return head_point
        return self._published_forward(point)

    @force_fp32(mode="convert")
    def _published_forward(self, point: Point) -> Point:
        # Wrap only the tensors the head reads; cloning the whole point here would
        # keep every intermediate of the calling stage alive.
        head_point = Point(
            dict(
                feat=point.feat,
                sparse_conv_feat=point.sparse_conv_feat,
                batch=point.batch,
            )
        )
        head_point.is_sparsified = True
        return self.fc(head_point)


class ConvOut(PointModule):
    """Output projection that splits off the eight per-corner SDF sign logits."""

    def __init__(self, in_channels: int, out_channels: int):
        """
        Args:
            in_channels: Input feature channels.
            out_channels: Output channels, the first eight being the SDF sign logits.
        """
        super().__init__()
        self.conv = PointSequential(
            PointGroupNorm(in_channels),
            Swish(),
            sparse_backend.Conv3d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=True,
            ),
        )

    def forward(self, point: Point) -> Point:
        """Split the projection into ``point["sdf_sign"]`` and the remaining features.

        KlayGen modification (klaygen-hi3d): the published route converts the whole cloud to float32
        and keeps float32 group-norm and Swish outputs. Here each convolution chunk normalises
        and activates the neighbours it gathers instead: the same float32 arithmetic per
        element, without full-size float32 arrays.
        """
        if _chunked(point.feat):
            norm, _, conv = self._modules["conv"]._modules.values()
            with torch.amp.autocast(device_type=point.feat.device.type, enabled=False):
                sparse = _norm_swish_conv(norm, conv, point.sparse_conv_feat, point.feat, point.batch.long(),
                                          out_dtype=torch.float32)
            point.sparse_conv_feat = sparse
            point.feat = sparse_backend.get_feats(sparse)
        else:
            point.update_feat(point.feat.float())
            with torch.amp.autocast(device_type=point.feat.device.type, enabled=False):
                point = self.conv(point)
        point["sdf_sign"] = point.feat[:, :8]
        point.update_feat(point.feat[:, 8:])
        return point


class SparseZToF(PointModule):
    """Project latent channels back to decoder features."""

    def __init__(self, in_channels: int, out_channels: int):
        """
        Args:
            in_channels: Latent channels arriving from the transformer.
            out_channels: Decoder feature channels at the coarsest stage.
        """
        super().__init__()
        self.conv = PointSequential(
            sparse_backend.Conv3d(
                in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True
            )
        )

    @force_fp32(mode="enforce")
    def forward(self, point: Point) -> Point:
        """Project latent channels up to the decoder's feature width."""
        return self.conv(point)


class SparseResnetBlock(PointModule):
    """Pre-norm residual block of two sparse 3x3x3 convolutions."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        skip_points: int = _RESNET_SKIP_POINTS,
    ):
        """
        Args:
            in_channels: Input channels.
            out_channels: Output channels.
            skip_points: Token count above which the block passes its input through
                unchanged. Defaults to the product's own guard.
        """
        super().__init__()
        self.skip_points = skip_points
        self.block = PointSequential(
            PointGroupNorm(in_channels),
            Swish(),
            sparse_backend.Conv3d(
                in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True
            ),
            PointGroupNorm(out_channels),
            Swish(),
            sparse_backend.Conv3d(
                out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True
            ),
        )

        # A PointSequential shortcut would alias and then overwrite point.feat.
        if in_channels != out_channels:
            self.res_conv = nn.Linear(in_channels, out_channels)
        else:
            self.res_conv = None

    def forward(self, point: Point) -> Point:
        """Add the residual branch to ``point``, or pass it through when oversized."""
        if point.feat.shape[0] > self.skip_points:
            warnings.warn(
                f"SparseResnetBlock skipped: {point.feat.shape[0]} points exceeds the "
                f"skip_points budget of {self.skip_points}. The block is a no-op, so "
                "the output is the input; raise skip_points to run it.",
                stacklevel=2,
            )
            return point
        if self.res_conv is not None:
            shortcut = self.res_conv(point.feat)
        else:
            shortcut = point.feat
        if not _chunked(point.feat):
            point.update_feat(shortcut + self.block(point).feat)
            return point
        # KlayGen modification (klaygen-hi3d): on large clouds each norm and Swish is applied per
        # chunk of the following convolution (rounded to the feature dtype, as published), and
        # the second convolution adds straight into the shortcut, which is not needed
        # afterwards. Peak memory: input, middle and output instead of five full arrays.
        norm1, _, conv1, norm2, _, conv2 = self.block._modules.values()
        feat, batch = point.feat, point.batch.long()
        with torch.amp.autocast(device_type=feat.device.type, enabled=False):
            middle = _norm_swish_conv(norm1, conv1, point.sparse_conv_feat, feat, batch,
                                      out_dtype=feat.dtype, act_dtype=feat.dtype)
            hidden = sparse_backend.get_feats(middle)
            out = _norm_swish_conv(norm2, conv2, middle, hidden, batch, out_dtype=hidden.dtype,
                                   act_dtype=hidden.dtype, add_to=shortcut)
            del middle, hidden
        point.update_feat(sparse_backend.get_feats(out))
        return point


class SerializedAttention(PointModule):
    """Windowed self-attention over patches of a space-filling-curve ordering."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        patch_size: int,
        order_index: int = 0,
    ):
        """
        Args:
            channels: Feature channels; must be divisible by ``num_heads``.
            num_heads: Attention heads.
            patch_size: Points per attention window.
            order_index: Which of the point's serialized orders to attend along.

        Raises:
            ValueError: ``channels`` is not divisible by ``num_heads``.
        """
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(
                f"channels {channels} must be divisible by num_heads {num_heads}"
            )
        self.channels = channels
        self.num_heads = num_heads
        self.scale = (channels // num_heads)**-0.5
        self.order_index = order_index
        self.patch_size = patch_size

        self.qkv = torch.nn.Linear(channels, channels * 3, bias=True)
        self.proj = torch.nn.Linear(channels, channels)

    @torch.no_grad()
    def get_padding_and_inverse(self, point: Point):
        """Return, and cache on ``point``, the patch padding maps and sequence bounds.

        Each batch element is padded up to a whole number of patches by repeating its
        last full patch, so attention never needs a mask.

        Returns:
            ``(pad, unpad, cu_seqlens)``: the padded gather index, its inverse, and
            the cumulative patch boundaries flash attention expects.
        """
        pad_key = "pad"
        unpad_key = "unpad"
        cu_seqlens_key = "cu_seqlens_key"
        if (
            pad_key not in point.keys()
            or unpad_key not in point.keys()
            or cu_seqlens_key not in point.keys()
        ):
            offset = point.offset
            bincount = offset2bincount(offset)
            bincount_pad = (
                torch.div(
                    bincount + self.patch_size - 1,
                    self.patch_size,
                    rounding_mode="trunc",
                )
                * self.patch_size
            )
            # Only pad an element when it has more points than one patch.
            mask_pad = bincount > self.patch_size
            bincount_pad = ~mask_pad * bincount + mask_pad * bincount_pad
            _offset = nn.functional.pad(offset, (1, 0))
            _offset_pad = nn.functional.pad(torch.cumsum(bincount_pad, dim=0), (1, 0))
            pad = torch.arange(_offset_pad[-1], device=offset.device)
            unpad = torch.arange(_offset[-1], device=offset.device)
            cu_seqlens = []
            for i in range(len(offset)):
                # yapf: disable
                unpad[_offset[i] : _offset[i + 1]] += _offset_pad[i] - _offset[i]
                if bincount[i] != bincount_pad[i]:
                    pad[_offset_pad[i + 1] - self.patch_size + (bincount[i] % self.patch_size) : _offset_pad[i + 1]] = \
                        pad[_offset_pad[i + 1] - 2 * self.patch_size + (bincount[i] % self.patch_size) : _offset_pad[i + 1] - self.patch_size]
                pad[_offset_pad[i] : _offset_pad[i + 1]] -= _offset_pad[i] - _offset[i]
                # yapf: enable
                cu_seqlens.append(
                    torch.arange(
                        _offset_pad[i],
                        _offset_pad[i + 1],
                        step=self.patch_size,
                        dtype=torch.int32,
                        device=offset.device,
                    )
                )
            point[pad_key] = pad
            point[unpad_key] = unpad
            point[cu_seqlens_key] = nn.functional.pad(
                torch.concat(cu_seqlens), (0, 1), value=_offset_pad[-1]
            )
        return point[pad_key], point[unpad_key], point[cu_seqlens_key]

    def forward(self, point: Point) -> Point:
        """Attend within each patch of the serialized ordering and project the result."""
        H = self.num_heads
        C = self.channels

        pad, unpad, cu_seqlens = self.get_padding_and_inverse(point)

        order = point.serialized_order[self.order_index][pad]
        inverse = unpad[point.serialized_inverse[self.order_index]]

        qkv = self.qkv(point.feat)[order]

        feat = window_attention(
            qkv.half().reshape(-1, 3, H, C // H), cu_seqlens, self.patch_size
        ).reshape(-1, C)
        feat = feat.to(qkv.dtype)[inverse]

        point.feat = self.proj(feat)
        return point


class SparseAttentionBlock(PointModule):
    """Serialized attention block with a sparse conditional position encoding and MLP."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        patch_size: int = 48,
        mlp_ratio: float = 4.0,
        order_index: int = 0,
    ):
        """
        Args:
            channels: Feature channels, preserved across the block.
            num_heads: Attention heads.
            patch_size: Points per attention window.
            mlp_ratio: Hidden width of the MLP as a multiple of ``channels``.
            order_index: Which of the point's serialized orders to attend along.
        """
        super().__init__()
        self.channels = channels

        norm_layer = LayerNormFP32
        act_layer = nn.GELU

        self.cpe = PointSequential(
            sparse_backend.Conv3d(channels, channels, kernel_size=3, bias=True),
            nn.Linear(channels, channels),
            norm_layer(channels),
        )

        self.norm1 = PointSequential(norm_layer(channels))
        self.attn = SerializedAttention(
            channels=channels,
            patch_size=patch_size,
            num_heads=num_heads,
            order_index=order_index,
        )
        self.norm2 = PointSequential(norm_layer(channels))
        self.mlp = PointSequential(
            MLP(
                in_channels=channels,
                hidden_channels=int(channels * mlp_ratio),
                out_channels=channels,
                act_layer=act_layer,
            )
        )

    def forward(self, point: Point) -> Point:
        """Apply the position encoding, attention and MLP residual branches in turn."""
        shortcut = point.feat
        point = self.cpe(point)
        point.feat = shortcut + point.feat
        shortcut = point.feat
        point = self.norm1(point)
        point = self.attn(point)
        point.feat = shortcut + point.feat

        shortcut = point.feat
        point = self.norm2(point)
        point = self.mlp(point)
        point.feat = shortcut + point.feat
        # Everything above touched only feat; resync the sparse view once.
        point.sparse_conv_feat = sparse_backend.replace_feats(
            point.sparse_conv_feat, point.feat
        )
        return point


class SerializedUnpooling(PointModule):
    """Double the grid resolution, keeping the children the occupancy head predicts."""

    def __init__(self, channels: int):
        """
        Args:
            channels: Feature channels, preserved across the resolution doubling.
        """
        super().__init__()
        self.cls_head = SparseClsHead(channels, 8)
        self.proj = nn.Linear(channels, channels * 8, bias=False)
        self.inv_grid_coord = nn.Parameter(
            torch.tensor(
                [
                    [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
                    [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1],
                ]
            ),
            requires_grad=False,
        )

    chunk_parents: int | None = None
    """Parents projected per chunk; ``None`` picks about 16M child features (KlayGen)."""

    def forward(self, point: Point) -> Point:
        """Split each voxel into eight children and keep the ones predicted occupied."""
        # KlayGen modification (klaygen-hi3d): occupancy first, then the eightfold projection in
        # chunks of parents, keeping only occupied children, instead of projecting every child
        # (3 GB at a 1024 decode) and discarding most of them.
        source = point.feat
        pred_octree = self.cls_head(point).feat
        m, c = source.shape[0], self.proj.out_features // 8
        mask = pred_octree.flatten() > 0
        rows = self.chunk_parents or max(1, (1 << 24) // (8 * c))
        feat = None
        filled = 0
        for start in range(0, m, rows):
            part = self.proj(source[start:start + rows]).view(-1, c)[mask[start * 8:(start + rows) * 8]]
            if feat is None:
                feat = torch.empty((int(mask.sum()), c), dtype=part.dtype, device=part.device)
            feat[filled:filled + part.shape[0]] = part
            filled += part.shape[0]
            del part
        del source
        grid_coord = point.grid_coord.unsqueeze(1) * 2 + self.inv_grid_coord.unsqueeze(0)
        grid_coord = grid_coord.view(-1, 3)[mask]
        batch = point.batch.unsqueeze(1).expand(-1, 8).flatten()[mask]

        point = point.clone(
            feat=feat,
            grid_coord=grid_coord,
            resolution=point.resolution * 2,
            batch=batch,
            offset=batch2offset(batch),
        )
        point.sparsify()
        return point


class Upsample(PointModule):
    """Stage-boundary upsampling by serialized unpooling."""

    def __init__(self, channels: int):
        """
        Args:
            channels: Feature channels, preserved across the upsampling.
        """
        super().__init__()
        self.upsample = SerializedUnpooling(channels)

    def forward(self, point: Point) -> Point:
        """Double the grid resolution of ``point``."""
        # The point count grows up to eightfold here; release the freed stage first.
        torch.cuda.empty_cache()
        return self.upsample(point)
