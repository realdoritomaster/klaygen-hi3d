"""Guards: the release sampling recipe stays as published, and the Windows (triton-windows) voxelize path runs."""
import pytest
import torch
import trimesh

from sparc3d.schedulers.schedule import SIGMA_MIN, FlowMatchSchedule, effective_guidance_scale


def test_guidance_schedule():
    assert effective_guidance_scale(1.0) == pytest.approx(4.0)
    assert effective_guidance_scale(0.8) == pytest.approx(6.4)
    assert effective_guidance_scale(0.6) == pytest.approx(1.0)


def test_sigma_schedule_shape_and_bounds():
    s = FlowMatchSchedule(num_inference_steps=25)
    s.set_timesteps(num_tokens=20_000)
    assert SIGMA_MIN == 0.002
    assert len(s.sigmas) == 26
    assert float(s.sigmas[0]) == pytest.approx(1.0)
    assert float(s.sigmas[-1]) == pytest.approx(SIGMA_MIN)
    assert torch.all(s.sigmas[:-1] >= s.sigmas[1:])


def test_token_warp_is_clamped():
    s = FlowMatchSchedule(num_inference_steps=25)
    s.set_timesteps(num_tokens=1_000)
    assert s.token_warp_factor == pytest.approx(1.0)
    s.set_timesteps(num_tokens=10_000_000)
    assert s.token_warp_factor == pytest.approx(5.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="voxelize runs on the GPU")
def test_voxelize_runs_on_windows_triton():
    from sparc3d.ops import adaptive_vox
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    a = adaptive_vox(box, resolution=64, target_num=50_000, device="cuda")
    b = adaptive_vox(box, resolution=64, target_num=50_000, device="cuda")
    assert a.shape[0] > 1000 and a.shape[1] in (3, 4)
    assert torch.equal(a.cpu(), b.cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="budget is a CUDA allocator setting")
def test_memory_budget_resolves_and_restores():
    from klaygen_hi3d.refiner import _memory_budget
    total = torch.cuda.get_device_properties(0).total_memory
    with _memory_budget(4096) as cap:
        assert cap == 4096 << 20
    torch.cuda.empty_cache()
    usable = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved()   # free plus what this process holds
    with _memory_budget(None) as cap:
        assert abs(cap - (usable - (512 << 20))) < (64 << 20)            # minus a 512 MB margin
    with _memory_budget(10 ** 9) as cap:
        assert cap <= total
    x = torch.empty(int(1.5 * (1 << 30)), dtype=torch.uint8, device="cuda")  # unrestricted again afterwards
    del x
