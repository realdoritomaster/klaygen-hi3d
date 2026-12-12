import os

# Same allocator setting klaygen_hi3d applies on import, before any test touches CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")
