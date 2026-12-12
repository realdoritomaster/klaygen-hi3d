"""KlayGen's entry point to Hi3D v1.0: refine an existing mesh with the official SPARC3D pipeline.

KlayGen addition (klaygen-hi3d), licensed with the rest of this repository under the Hi3D Open License 1.0.
Differences from calling ``Sparc3DPipeline`` directly:
- one component on the GPU at a time (encoders, then each transformer, then the VAE), so 8 GB cards fit;
- any contiguous run of passes, e.g. ``[1024]`` (a single pass) or ``[512, 1024]`` (built up from 512);
- the result is the full extracted surface (no 1M-face pyfqmr pass, which opens holes), fitted back to the
  input mesh's bounds; KlayGen drops flecks and reduces it itself;
- progress and cancellation hooks for KlayGen's worker.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import trimesh


_EXTRACT_FIELDS = ("feat", "grid_coord", "batch", "offset", "resolution", "sdf_sign", "layouts", "matrix")


def _extract(decoded) -> trimesh.Trimesh:
    """The pipeline's ``_extract_mesh`` on a slimmed point, freeing as it goes.

    Only the fields extraction reads are kept (``sdf_sign`` is copied out of the output
    convolution's 40-channel buffer so that buffer can go), the decoder's caches are
    dropped, and extraction consumes the point.
    """
    from sparc3d.sparcubes.extract import point_to_mesh
    from sparc3d.sparcubes.fill_hole import fill_mesh_holes
    from sparc3d.structures.point import Point

    slim = Point({k: (decoded[k].clone() if k == "sdf_sign" else decoded[k]) for k in _EXTRACT_FIELDS if k in decoded})
    decoded.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    mesh = point_to_mesh(slim, consume=True)
    del slim
    mesh = fill_mesh_holes(mesh)
    if not mesh.success:
        raise RuntimeError("mesh extraction produced an empty isosurface")
    return trimesh.Trimesh(vertices=mesh.vertices.detach().cpu().numpy(), faces=mesh.faces.detach().cpu().numpy(),
                           process=False)


_BUDGET_MARGIN = 512 << 20


@contextmanager
def _memory_budget(budget_mb: Optional[int]):
    """Cap PyTorch's allocator for the duration, then lift the cap.

    On Windows a full card does not refuse memory: the driver spills into shared system
    memory, so the caching allocator would keep growing (11-13 GB reserved for a 5.4 GB
    working set) instead of reusing its cache, and an 8 GB card would slow to a crawl. With a
    cap it frees and reuses cached blocks. ``None`` uses the free memory now, minus 512 MB.
    Yields the cap in bytes.
    """
    if not torch.cuda.is_available():
        yield None
        return
    total = torch.cuda.get_device_properties(0).total_memory
    if budget_mb is None:
        torch.cuda.empty_cache()
        cap = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - _BUDGET_MARGIN
    else:
        cap = int(budget_mb) << 20
    cap = max(1 << 30, min(cap, total))
    torch.cuda.set_per_process_memory_fraction(cap / total)
    try:
        yield cap
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
        torch.cuda.empty_cache()


class Cancelled(Exception):
    """Raised from inside the sampler when ``is_cancelled()`` turns true."""


class Hi3DRefiner:
    def __init__(self, model_dir: Path, dino_dir: Path, clip_dir: Path, device: str = "cuda"):
        from sparc3d.pipelines.sparc3d_pipeline import Sparc3DPipeline

        self.pipe = Sparc3DPipeline.from_pretrained(
            str(model_dir), local_files_only=True, dino_model_id=str(dino_dir), clip_model_id=str(clip_dir))
        self.device = torch.device(device)
        self.pipe._device = self.device          # components move per stage, see _on_gpu

    @contextmanager
    def _on_gpu(self, module):
        module.to(self.device)
        try:
            yield module
        finally:
            module.to("cpu")
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    @staticmethod
    def _ladder(resolutions: list[int]) -> list[int]:
        from sparc3d.pipelines.sparc3d_pipeline import OUTPUT_RESOLUTIONS
        idx = [OUTPUT_RESOLUTIONS.index(int(r)) for r in resolutions]
        if not idx or idx != list(range(idx[0], idx[0] + len(idx))):
            raise ValueError(f"resolutions must be a contiguous run of {OUTPUT_RESOLUTIONS}, got {resolutions}")
        return idx

    def count_voxels(self, vertices: np.ndarray, faces: np.ndarray, resolution: int) -> int:
        """Sparse tokens the first pass at ``resolution`` would use (for KlayGen's memory estimate)."""
        from sparc3d.pipelines.sparc3d_pipeline import PASS_BUDGETS, STRUCTURE_RESOLUTIONS
        from sparc3d.sparcubes.postprocess import validate_mesh
        i = self._ladder([resolution])[0]
        mesh = validate_mesh(trimesh.Trimesh(vertices, faces, process=False))
        return int(self.pipe._adaptive_voxelize(mesh, STRUCTURE_RESOLUTIONS[i], PASS_BUDGETS[i]).shape[0])

    @torch.inference_mode()
    def refine(self, vertices: np.ndarray, faces: np.ndarray, image, resolutions: list[int], steps: int = 25,
               seed: int = 0, progress: Optional[Callable[[float, str], None]] = None,
               is_cancelled: Optional[Callable[[], bool]] = None,
               memory_budget_mb: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
        """Refine a mesh against ``image`` through the passes in ``resolutions``.

        ``memory_budget_mb`` caps GPU memory for the call (allocator only; the CUDA context
        and library handles, ~0.3 GB, come on top); ``None`` uses the free memory now minus
        512 MB. Returns vertices and faces fitted to the input's bounds.
        """
        with _memory_budget(memory_budget_mb):
            return self._refine(vertices, faces, image, resolutions, steps, seed, progress, is_cancelled)

    def _refine(self, vertices, faces, image, resolutions, steps, seed, progress, is_cancelled):
        from sparc3d.pipelines.sparc3d_pipeline import PASS_BUDGETS, STRUCTURE_RESOLUTIONS
        from sparc3d.sparcubes.postprocess import validate_mesh
        from sparc3d.utils.image import prepare_image

        ladder = self._ladder(resolutions)
        source = trimesh.Trimesh(np.asarray(vertices, np.float64), np.asarray(faces), process=False)
        lo, hi = source.bounds
        pipe = self.pipe
        n_pass = len(ladder)

        def on_event(event):
            if is_cancelled is not None and is_cancelled():
                raise Cancelled()
            if progress is not None:
                done = (event.pass_index + event.step / max(event.num_inference_steps, 1)) / event.num_passes
                progress(done, f"pass {event.pass_index + 1}/{event.num_passes}")
        pipe.progress_callback = on_event

        prepared = prepare_image(image)
        with self._on_gpu(pipe.conditioner):
            condition = pipe.conditioner(prepared).to(self.device)
        mesh = validate_mesh(source)
        coords = pipe._adaptive_voxelize(mesh, STRUCTURE_RESOLUTIONS[ladder[0]], PASS_BUDGETS[ladder[0]])
        generator = pipe._resolve_generator(None, seed)
        for k, i in enumerate(ladder):
            structure = STRUCTURE_RESOLUTIONS[i]
            transformer = pipe.transformer_512 if structure == 64 else pipe.transformer_1024
            with self._on_gpu(transformer):
                latents = pipe._sample_latents(transformer, condition, coords, structure, steps, generator,
                                               pass_index=k, num_passes=n_pass)
            with self._on_gpu(pipe.vae):
                decoded = pipe._decode_latents(latents, structure)
            del latents
            mesh = _extract(decoded)
            del decoded
            if k + 1 < n_pass:
                coords = pipe._adaptive_voxelize(mesh, STRUCTURE_RESOLUTIONS[ladder[k + 1]], PASS_BUDGETS[ladder[k + 1]])
        v = np.asarray(mesh.vertices, np.float64)
        vlo, vhi = v.min(0), v.max(0)
        v = (v - (vlo + vhi) / 2) * ((hi - lo).max() / (vhi - vlo).max()) + (lo + hi) / 2
        return v, np.asarray(mesh.faces)
