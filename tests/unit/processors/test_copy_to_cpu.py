"""copy_to_cpu gives exactly what tensor.cpu() gives."""

import pytest
import torch

from app.processors.utils.platform_support import copy_to_cpu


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
