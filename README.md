# klaygen-hi3d

Hi3D v1.0 mesh refinement for the KlayGen Blender add-on: the official
SPARC3D code, modified to run on Windows and on 8 GB graphics cards. KlayGen downloads this
repository at install time, after the user accepts the Hi3D licence in KlayGen's Setup.

KlayGen was called Kiln until 2026-12-11, and this repository `kiln-hi3d`. Version 1.0.1 is 1.0.0 under the new
name: the package is now `klaygen_hi3d`, and nothing else changed.

**[Powered by Hi3D 1.0](http://hi3d.ai/)**

## Licence

Everything here, KlayGen's additions included, is licensed under the **Hi3D Open License
Agreement Version 1.0** (`LICENSE`). Use is subject to its **Acceptable Use Policy**
(Schedule 1 of `LICENSE`), which binds every recipient and user. Third-party components
keep their own licences (`NOTICE`, `THIRD_PARTY_LICENSES.md`). This repository contains no
model weights: KlayGen downloads them from the official
[`hi3d-official/Hi3Dv1.0`](https://huggingface.co/hi3d-official/Hi3Dv1.0) repository.

KlayGen and this repository are not created, certified, endorsed or supported by OCEANO HK
HOLDING LIMITED, and are not official Hi3D products. The changes from the official source
are listed in `MODIFICATIONS.md`.

## Use

```python
from klaygen_hi3d import Hi3DRefiner

refiner = Hi3DRefiner(model_dir, dino_dir, clip_dir)       # local snapshots
vertices, faces = refiner.refine(vertices, faces, image, resolutions=[1024], steps=25, seed=0,
                                 memory_budget_mb=6758)        # optional GPU cap; default: free memory - 512 MB
```

A single 1024 pass peaks at about 5.4 GB allocated and fits a 6.6 GB budget (an 8 GB card
with the desktop on it); the output is the full extracted surface (about 11M faces for a
character), watertight, for the caller to reduce.

Tested with Python 3.10, torch 2.7.0+cu128, spconv-cu126 2.3.8, triton-windows 3.3.1,
xformers 0.0.30 and transformers 4.46.3 on an RTX 5070 Ti (Windows 11).
