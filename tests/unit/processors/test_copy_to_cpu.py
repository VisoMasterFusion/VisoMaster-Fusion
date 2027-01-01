"""copy_to_cpu gives exactly what tensor.cpu() gives."""

import pytest
import torch

from app.processors.utils.platform_support import (
    _clone_on_one_core,
    copy_many_to_cpu,
    copy_to_cpu,
)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU"),
        ),
    ],
)
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32, torch.float16])
def test_same_values_shape_and_type(device, dtype):
    image = (torch.rand(3, 37, 53, device=device) * 255).to(dtype)
    for tensor in (image, image[:, 5:20, 7:40].permute(1, 2, 0), image[:, :0]):
        copy = copy_to_cpu(tensor)
        assert copy.device.type == "cpu" and copy.dtype == dtype
        assert torch.equal(copy, tensor.cpu())
        assert copy.numpy().shape == tuple(tensor.shape)


@pytest.mark.parametrize(
    "dtype", [torch.uint8, torch.bool, torch.float16, torch.float32, torch.int64]
)
@pytest.mark.parametrize("shape", [(), (7,), (120, 280, 3)])
def test_clone_on_one_core_is_an_independent_copy(dtype, shape):
    host = (torch.rand(shape) * 255).to(dtype)
    expected = host.clone()
    copy = _clone_on_one_core(host)
    host.zero_()
    assert copy.dtype == dtype and copy.shape == expected.shape
    assert torch.equal(copy, expected)


@pytest.mark.parametrize("size", [0, 3])
def test_a_tensor_with_gradient_gives_a_usable_array(size):
    assert copy_to_cpu(torch.ones(size, requires_grad=True)).numpy().shape == (size,)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU"),
        ),
    ],
)
def test_copy_many_to_cpu_batches_mixed_dtypes_and_slices(device):
    boxes = torch.rand(4, 4, device=device, dtype=torch.float32)
    kpss = torch.rand(4, 5, 2, device=device, dtype=torch.float16)
    scores = (torch.rand(4, device=device) * 255).to(torch.uint8)
    non_contig = torch.rand(3, 24, 30, device=device, dtype=torch.float32)[
        :, 2:18, 4:26
    ].permute(1, 2, 0)
    empty = torch.empty((0, 4), device=device, dtype=torch.float32)

    b_cpu, k_cpu, s_cpu, nc_cpu, e_cpu = copy_many_to_cpu(
        boxes, kpss, scores, non_contig, empty
    )
    assert torch.equal(b_cpu, boxes.cpu())
    assert torch.equal(k_cpu, kpss.cpu())
    assert torch.equal(s_cpu, scores.cpu())
    assert torch.equal(nc_cpu, non_contig.cpu())
    assert e_cpu.shape == (0, 4) and e_cpu.device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_copy_to_cpu_variable_shapes_never_alias_staging_buffer():
    """Repeated variable-shape copies reuse pinned staging without overwriting earlier results."""
    a_gpu = torch.full((19, 31, 3), 42, dtype=torch.uint8, device="cuda")
    b_gpu = torch.full((47, 63, 3), 211, dtype=torch.uint8, device="cuda")
    a_np = copy_to_cpu(a_gpu).numpy()
    b_np = copy_to_cpu(b_gpu).numpy()
    # Mutating b_np or issuing another copy must never alter a_np
    b_np[...] = 0
    _ = copy_to_cpu(torch.full((12, 12, 3), 99, dtype=torch.uint8, device="cuda"))
    assert int(a_np.min()) == 42 and int(a_np.max()) == 42


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_copy_many_to_cpu_edge_cases_cuda():
    """Verify > _PINNED_STAGING_MAX_BYTES, 0-D scalars, bool/int64/float64, odd-byte
    alignment padding, and mixed CPU+CUDA tensors."""
    from app.processors.utils import platform_support

    # 1. Mixed CPU+CUDA, 0-D scalars, bool/int64/float64, and odd-byte alignment padding
    cpu_t = torch.tensor([1, 2, 3], dtype=torch.int32)
    odd_u8 = torch.tensor([7, 13, 29], dtype=torch.uint8, device="cuda")
    i64 = torch.tensor([10**12, -(10**12), 42], dtype=torch.int64, device="cuda")
    scalar_f = torch.tensor(3.25, dtype=torch.float32, device="cuda")
    scalar_b = torch.tensor(True, dtype=torch.bool, device="cuda")
    f64 = torch.tensor([1.5, -2.25], dtype=torch.float64, device="cuda")
    flags = torch.tensor([True, False, True, False, True], dtype=torch.bool, device="cuda")

    out = copy_many_to_cpu(cpu_t, odd_u8, i64, scalar_f, scalar_b, f64, flags)
    for res, orig in zip(out, (cpu_t, odd_u8, i64, scalar_f, scalar_b, f64, flags)):
        assert res.device.type == "cpu"
        assert res.dtype == orig.dtype
        assert res.shape == orig.shape
        assert torch.equal(res, orig.cpu())

    # 2. Exceeding _PINNED_STAGING_MAX_BYTES (> 512 KB) falls back cleanly to per-tensor hosts
    half_elems = (platform_support._PINNED_STAGING_MAX_BYTES // 4) + 1024
    big_a = torch.arange(half_elems, dtype=torch.float32, device="cuda")
    big_b = torch.full((half_elems,), 9.5, dtype=torch.float32, device="cuda")
    a_cpu, b_cpu = copy_many_to_cpu(big_a, big_b)
    assert torch.equal(a_cpu, big_a.cpu())
    assert torch.equal(b_cpu, big_b.cpu())


@pytest.mark.parametrize("use_staging", [True, False])
def test_copy_many_to_cpu_syncs_in_finally_on_mid_loop_failure(monkeypatch, use_staging):
    """If item k > 0 raises during copy_, devices queued for items 0..k-1 are still synced."""
    from types import SimpleNamespace
    from app.processors.utils import platform_support

    class _FakeCudaTensor:
        def __init__(self, nbytes: int, dev_index: int = 0):
            self.device = SimpleNamespace(type="cuda", index=dev_index)
            self.dtype = torch.uint8
            self.shape = (nbytes,)
            self._nbytes = nbytes

        def detach(self):
            return self

        def numel(self):
            return self._nbytes

        def element_size(self):
            return 1

        def is_contiguous(self):
            return True

    synced_devices: list[int | None] = []
    monkeypatch.setattr(
        platform_support,
        "blocking_stream_sync",
        lambda stream=None, device=None: synced_devices.append(device),
    )

    copy_calls = 0

    class _FakeTargetView:
        def __init__(self, fail_on_second: bool = True):
            self._fail = fail_on_second

        def view(self, *_a):
            return self

        def copy_(self, _src, non_blocking=False):
            nonlocal copy_calls
            copy_calls += 1
            if self._fail and copy_calls == 2:
                raise RuntimeError("simulated mid-loop DMA failure")

        def clone(self):
            return torch.zeros(1, dtype=torch.uint8)

    if use_staging:
        item_size = 64

        class _FakeStagingBuf:
            def __getitem__(self, _slc):
                return _FakeTargetView(fail_on_second=True)

        fake_slot = platform_support._StagingSlot()
        fake_slot.buf = torch.zeros(16, dtype=torch.uint8)
        monkeypatch.setattr(
            platform_support,
            "_get_tls_pinned_staging",
            lambda _n: (_FakeStagingBuf(), fake_slot),
        )
    else:
        item_size = platform_support._PINNED_STAGING_MAX_BYTES + 64
        monkeypatch.setattr(
            platform_support.torch,
            "empty",
            lambda *_a, **_kw: _FakeTargetView(fail_on_second=True),
        )

    t0 = _FakeCudaTensor(item_size, dev_index=0)
    t1 = _FakeCudaTensor(item_size, dev_index=1)
    with pytest.raises(RuntimeError, match="simulated mid-loop DMA failure"):
        copy_many_to_cpu(t0, t1)

    assert copy_calls == 2
    assert set(synced_devices) == {0, 1}


def test_copy_many_to_cpu_alloc_failure_issues_no_partial_dma(monkeypatch):
    """Allocation/view failure on item 1 before copy_ loop must not enqueue DMA for item 0."""
    from types import SimpleNamespace
    from app.processors.utils import platform_support

    class _FakeCudaTensor:
        def __init__(self, nbytes: int):
            self.device = SimpleNamespace(type="cuda", index=0)
            self.dtype = torch.uint8
            self.shape = (nbytes,)
            self._nbytes = nbytes

        def detach(self):
            return self

        def numel(self):
            return self._nbytes

        def element_size(self):
            return 1

        def is_contiguous(self):
            return True

    copy_calls = 0
    synced: list[int | None] = []
    monkeypatch.setattr(
        platform_support,
        "blocking_stream_sync",
        lambda stream=None, device=None: synced.append(device),
    )

    alloc_count = 0

    class _NeverCopied:
        def copy_(self, *_a, **_kw):
            nonlocal copy_calls
            copy_calls += 1

    def _fail_second_alloc(*_a, **_kw):
        nonlocal alloc_count
        alloc_count += 1
        if alloc_count == 2:
            raise MemoryError("simulated host OOM")
        return _NeverCopied()

    monkeypatch.setattr(platform_support.torch, "empty", _fail_second_alloc)

    big = platform_support._PINNED_STAGING_MAX_BYTES + 64
    with pytest.raises(MemoryError, match="simulated host OOM"):
        copy_many_to_cpu(_FakeCudaTensor(big), _FakeCudaTensor(big))

    assert copy_calls == 0
    assert synced == []


def test_copy_to_cpu_syncs_in_finally_and_detaches_slot_on_sync_error(monkeypatch):
    """copy_to_cpu syncs in finally when copy_ raises and detaches staging slot if sync raises."""
    from types import SimpleNamespace
    from app.processors.utils import platform_support

    class _FakeCudaTensor:
        device = SimpleNamespace(type="cuda", index=0)
        dtype = torch.uint8
        shape = (16,)

        def detach(self):
            return self

        def numel(self):
            return 16

        def element_size(self):
            return 1

        def is_contiguous(self):
            return True

    fake_slot = platform_support._StagingSlot()
    fake_slot.buf = torch.zeros(64, dtype=torch.uint8)

    class _ViewRaiseCopy:
        def view(self, *_a):
            return self

        def copy_(self, *_a, **_kw):
            raise RuntimeError("copy boom")

    class _FakeStaging:
        def __getitem__(self, _slc):
            return _ViewRaiseCopy()

    synced: list[int | None] = []
    monkeypatch.setattr(
        platform_support,
        "_get_tls_pinned_staging",
        lambda _n: (_FakeStaging(), fake_slot),
    )
    monkeypatch.setattr(
        platform_support,
        "blocking_stream_sync",
        lambda stream=None, device=None: synced.append(device),
    )

    with pytest.raises(RuntimeError, match="copy boom"):
        copy_to_cpu(_FakeCudaTensor())
    assert synced == [0]
    assert fake_slot.buf is not None

    # If blocking_stream_sync itself raises, the staging slot must be detached
    class _ViewOkCopy:
        def view(self, *_a):
            return self

        def copy_(self, *_a, **_kw):
            return None

    class _FakeStagingOk:
        def __getitem__(self, _slc):
            return _ViewOkCopy()

    monkeypatch.setattr(
        platform_support,
        "_get_tls_pinned_staging",
        lambda _n: (_FakeStagingOk(), fake_slot),
    )
    monkeypatch.setattr(
        platform_support,
        "blocking_stream_sync",
        lambda stream=None, device=None: (_ for _ in ()).throw(
            RuntimeError("sync boom")
        ),
    )

    with pytest.raises(RuntimeError, match="sync boom"):
        copy_to_cpu(_FakeCudaTensor())
    assert fake_slot.buf is None


def test_clear_all_vram_caches_clears_staging_slots_across_threads(monkeypatch):
    """clear_all_vram_caches() on the UI thread reclaims staging buffers on worker threads."""
    import threading
    from app.processors.utils import platform_support

    orig_empty = torch.empty

    def _cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(platform_support.torch, "empty", _cpu_empty)

    ready = threading.Event()
    release = threading.Event()
    worker_slot_holder: list[platform_support._StagingSlot] = []

    def _worker():
        buf, slot = platform_support._get_tls_pinned_staging(1024)
        assert buf.numel() >= 1024
        assert slot.buf is buf
        worker_slot_holder.append(slot)
        ready.set()
        release.wait(timeout=5.0)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    try:
        assert ready.wait(timeout=5.0)
        assert len(worker_slot_holder) == 1
        assert worker_slot_holder[0].buf is not None

        platform_support.clear_all_vram_caches()
        assert worker_slot_holder[0].buf is None
    finally:
        release.set()
        t.join(timeout=5.0)
