"""klaygen-hi3d: Hi3D v1.0 refinement for KlayGen (Hi3D Open License 1.0)."""
import os

# Keep large cached blocks whole so the 1-1.5 GB feature arrays of a 1024 decode can reuse
# freed space; without it an 8 GB card fails on fragmentation with gigabytes nominally free.
# Only takes effect before the process first uses CUDA, so it is set on import.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")

from .refiner import Cancelled, Hi3DRefiner  # noqa: E402

__all__ = ["Cancelled", "Hi3DRefiner"]
