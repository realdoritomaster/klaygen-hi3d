# Modifications

This repository redistributes the SPARC3D source from the official Hi3D v1.0 release
(https://github.com/hi3d-official/Hi3Dv1.0, under the Hi3D Open License Agreement
Version 1.0, see `LICENSE`) with the changes below, made for the KlayGen Blender add-on so the
refiner runs on Windows and on 8 GB graphics cards. Each changed spot is marked in the
code with a `KlayGen modification (klaygen-hi3d)` comment. The first commit of this repository
is the official source, unmodified, so `git diff <first commit>` shows every change.
Until 1.0.0 the add-on was called Kiln and the comments said so; 1.0.1 changes only the name.

Modified files:

| File | Change |
|---|---|
| `sparc3d/nn/sparse/attention/full_attn.py` | flash-attn replaced by xformers, or PyTorch SDPA (cuDNN first) when xformers is absent |
| `sparc3d/models/autoencoders/blocks.py` | VAE windowed attention via batched PyTorch SDPA instead of flash-attn; `PointGroupNorm` keeps the published float32 arithmetic but runs a couple of groups at a time into an output of the input dtype; `Swish` in chunks; on large clouds `SparseResnetBlock`, `SparseClsHead` and `ConvOut` apply their group norm and Swish to each convolution chunk (rounded as published) and the residual add goes straight into the shortcut; `SerializedUnpooling` predicts occupancy first and projects only the occupied children, in chunks |
| `sparc3d/ops/sparse_backend.py` | large submanifold convolutions run chunked over output rows from a cached neighbour table, in float32 arithmetic, written straight into the input dtype (replaces the published large-input path) |
| `sparc3d/sparcubes/extract.py` | `point_to_mesh(..., consume=True)` frees inputs and intermediates as it goes; same operations |
| `sparc3d/nn/norm.py` | `LayerNorm32` in row chunks for large inputs; bit-identical |
| `sparc3d/models/transformers/sparc3d_transformer.py` | the first SiLU of `SparseResBlock3d` runs in place on the norm's fresh output |
| `pyproject.toml` | renamed `klaygen-hi3d` (`kiln-hi3d` in 1.0.0), `klaygen_hi3d` package added (`kiln_hi3d` in 1.0.0), Windows inference stack (spconv-cu126, xformers, triton-windows) instead of flash-attn and spconv-cu120 |

Added files (KlayGen's own, under the same licence as the rest of this repository):

- `klaygen_hi3d/` — sets `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256` by default on import
  (fragmentation), and `Hi3DRefiner`: a GPU memory budget per call (the allocator is capped,
  so on Windows it reuses its cache instead of spilling into shared memory), one component on
  the GPU at a time, any contiguous run of
  passes (`[1024]`, `[512, 1024]`, ...), output fitted to the input's bounds, progress and
  cancellation hooks, no 1M-face pyfqmr pass (KlayGen reduces the mesh itself).
- `tests/` — parity tests for every modification above and GPU reference checks.
