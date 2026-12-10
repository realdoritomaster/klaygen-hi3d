import os

# Same allocator setting kiln_hi3d applies on import, before any test touches CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")
