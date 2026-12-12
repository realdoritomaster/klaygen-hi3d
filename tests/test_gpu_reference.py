"""GPU gate: the standalone refiner reproduces the bake-off's Hi3D results and fits an 8 GB card.

Set KLAYGEN_REFS to a folder holding:
- bakeoff/: inputs, remeshed bases and the bake-off's Hi3D outputs;
- hi3d-weights/: the official Hi3Dv1.0, dinov2-large and clip-vit-large-patch14 snapshots.
Skipped without KLAYGEN_REFS or a CUDA GPU.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("KLAYGEN_REFS"),
                                reason="needs a CUDA GPU and KLAYGEN_REFS")

REFS = Path(os.environ.get("KLAYGEN_REFS", "."))
W = REFS / "hi3d-weights"
B = REFS / "bakeoff"
LOG = REFS / "hi3d-gate.jsonl"


def _load(path):
    m = trimesh.load(path, force="mesh", process=False)
    m.merge_vertices()
    return m


def _open_edges(m):
    _, counts = np.unique(m.edges_sorted, axis=0, return_counts=True)
    return int((counts == 1).sum())


def _chamfer(a, b, n=200_000):
    pa, pb = a.sample(n), b.sample(n)
    d1, _ = cKDTree(pb).query(pa, workers=-1)
    d2, _ = cKDTree(pa).query(pb, workers=-1)
    return float((d1.mean() + d2.mean()) / 2 / np.linalg.norm(b.extents))


@pytest.fixture(scope="module")
def refiner():
    from klaygen_hi3d import Hi3DRefiner
    return Hi3DRefiner(W / "Hi3Dv1.0", W / "dinov2-large", W / "clip-vit-large-patch14")


class _DevicePeak:
    """Card-level used memory sampled in the background (catches the CUDA context, cuBLAS/cuDNN workspaces and
    anything outside PyTorch's allocator, which an allocator cap does not)."""

    def __init__(self):
        import threading
        self.base = self._used()
        self.peak = self.base
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    @staticmethod
    def _used():
        free, total = torch.cuda.mem_get_info()
        return total - free

    def _loop(self):
        while not self._stop.wait(0.05):
            self.peak = max(self.peak, self._used())

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def _run(refiner, case, resolutions, reference, cap_gb=None):
    base = _load(B / "results" / case / "remeshed.glb")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    import time
    free_at_start = torch.cuda.mem_get_info()[0]
    started = time.time()
    with _DevicePeak() as dev:
        v, f = refiner.refine(np.asarray(base.vertices), np.asarray(base.faces),
                              Image.open(B / "inputs" / "orc_white.png"), resolutions, steps=25, seed=42,
                              memory_budget_mb=int(cap_gb * 1024) if cap_gb else None)
    seconds = time.time() - started
    out = trimesh.Trimesh(v, f, process=False)
    out.merge_vertices()
    ref = _load(B / "results" / case / reference)
    row = {"case": case, "resolutions": resolutions, "cap_gb": cap_gb, "faces": int(len(f)),
           "open_edges": _open_edges(out), "chamfer": _chamfer(out, ref),
           "reserved_peak_mb": int(torch.cuda.max_memory_reserved() / 2**20),
           "allocated_peak_mb": int(torch.cuda.max_memory_allocated() / 2**20),
           "device_delta_mb": int((dev.peak - dev.base) / 2**20), "seconds": round(seconds),
           "free_at_start_mb": int(free_at_start / 2**20),
           "bounds_err": float(np.abs(out.bounds - base.bounds).max() / np.linalg.norm(base.extents))}
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    return row


def test_triposplat_orc_build_matches_bakeoff(refiner):
    r = _run(refiner, "orc_ts", [512, 1024], "hi3d_1024.glb")
    assert r["open_edges"] == 0
    assert r["chamfer"] <= 0.004
    assert r["bounds_err"] <= 0.01


def test_trellis2_orc_single_matches_bakeoff(refiner):
    r = _run(refiner, "orc_t2", [1024], "hi3d_1024_cap8_direct1024.glb")
    assert r["open_edges"] == 0
    assert r["chamfer"] <= 0.004
    assert r["bounds_err"] <= 0.01


def test_count_voxels_matches_the_pass(refiner):
    """The token count KlayGen's memory estimate uses is the one the pass itself voxelizes."""
    base = _load(B / "results" / "orc_t2" / "remeshed.glb")
    v, f = np.asarray(base.vertices), np.asarray(base.faces)
    assert refiner.count_voxels(v, f, 1024) == 81248
    assert refiner.count_voxels(v, f, 512) == 16706


def test_fits_8gb_card(refiner):
    """An 8 GB card: 8192 MB minus ~600 MB for the desktop and ~280 MB for this process's CUDA context and library
    handles leaves ~7.3 GB. The refiner's budget caps the allocator at 6.6 GB; card-level growth stays within 7.0 GB."""
    for case, res, ref in (("orc_ts", [512, 1024], "hi3d_1024.glb"), ("orc_t2", [1024], "hi3d_1024_cap8_direct1024.glb")):
        r = _run(refiner, case, res, ref, cap_gb=6.6)
        assert r["open_edges"] == 0
        assert r["chamfer"] <= 0.004
        assert r["device_delta_mb"] <= 7.0 * 1024


def _decoded_crop(case="orc_t2", box=48):
    """A real decoded point (saved 1024-pass latents), cropped to a box of cubes."""
    from sparc3d.pipelines import loader
    from sparc3d.pipelines.sparc3d_pipeline import Sparc3DPipeline
    from sparc3d.nn.sparse.basic import SparseTensor
    from sparc3d.structures.point import Point
    lat_file = REFS / f"latents_{case}.pt"
    if not lat_file.exists():
        pytest.skip(f"{lat_file} not saved")
    root = loader.resolve_model_directory(str(W / "Hi3Dv1.0"), local_files_only=True, defer_transformer_1024=True,
                                          revision=None, cache_dir=None)
    pipe = Sparc3DPipeline.__new__(Sparc3DPipeline)
    pipe.vae = loader.load_vae(root).cuda()
    pipe._device = torch.device("cuda")
    d = torch.load(lat_file)
    with torch.inference_mode():
        dec = pipe._decode_latents(SparseTensor(feats=d["feats"].cuda(), coords=d["coords"].cuda()), d["structure"])
    del pipe
    g = dec["grid_coord"]
    lo = g[len(g) // 2].long() - box // 2                                      # centred on a surface cube
    keep = ((g >= lo) & (g < lo + box)).all(1)
    crop = {k: dec[k][keep] for k in ("feat", "grid_coord", "batch", "sdf_sign")}
    crop.update({k: dec[k] for k in ("resolution", "layouts", "matrix")})
    return crop


def test_extraction_consume_is_identical():
    from sparc3d.sparcubes.extract import point_to_mesh
    from sparc3d.structures.point import Point
    crop = _decoded_crop()
    with torch.inference_mode():
        a = point_to_mesh(Point(dict(crop)))
        b = point_to_mesh(Point(dict(crop)), consume=True)
    assert a.faces.shape[0] > 10_000
    assert torch.equal(a.faces, b.faces)
    torch.testing.assert_close(a.vertices, b.vertices, atol=1e-5, rtol=0)    # FlexiCubes atomics: ~1 float32 ulp run to run
