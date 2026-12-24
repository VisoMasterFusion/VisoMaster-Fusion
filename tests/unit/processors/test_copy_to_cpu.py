"""copy_to_cpu gives exactly what tensor.cpu() gives."""

import pytest
import torch

from app.processors.utils.platform_support import copy_many_to_cpu, copy_to_cpu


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
