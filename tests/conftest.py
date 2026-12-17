from typing import Any, Callable, Tuple

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter
from skimage.data import shepp_logan_phantom
from skimage.transform import resize


def _make_phantom(size: int = 200) -> np.ndarray:
    """Shepp-Logan phantom with whole-number intensities 0..250.

    The values fit into uint8 and are exact in float16, so the same image can be stored in every input type.
    """
    phantom = resize(shepp_logan_phantom(), (size, size), order=1, anti_aliasing=True)
    return np.round(phantom / phantom.max() * 250).astype(np.float64)


def _make_image_pair(size: int = 200, min_value: int = 0, max_value: int = 250) -> Tuple[np.ndarray, np.ndarray]:
    """Reference phantom and a blurred, noisy copy, both with whole-number intensities min_value..max_value."""
    value_range = max_value - min_value
    image_true = np.round(min_value + _make_phantom(size) / 250 * value_range)
    noise = np.random.default_rng(1234).normal(0, 0.012 * value_range, image_true.shape)
    image_test = np.clip(np.round(gaussian_filter(image_true, 1.5) + noise), min_value, max_value)
    return image_true, image_test


@pytest.fixture
def make_phantom() -> Callable[[int], np.ndarray]:
    """Factory fixture: make_phantom(size) returns a size x size phantom."""
    return _make_phantom


@pytest.fixture
def make_image_pair() -> Callable[[int], Tuple[np.ndarray, np.ndarray]]:
    """Factory fixture: make_image_pair(size) returns a size x size image pair."""
    return _make_image_pair


@pytest.fixture
def image_pair() -> Tuple[np.ndarray, np.ndarray]:
    return _make_image_pair(200)


@pytest.fixture
def normalized_image_pair() -> Tuple[np.ndarray, np.ndarray]:
    """Image pair scaled to [0, 1], the input range expected by LPIPS and DISTS."""
    image_true, image_test = _make_image_pair(200)
    return image_true / 250, image_test / 250


# Input types that previously could overflow or lose precision (issue #5), each with the intensity range used in the
# test: MR-like intensities 0..4000, wide signed ranges, 0..250 for uint8 and 0..2000 for float16 (whole numbers are
# exact in float16 only up to 2048).
INPUT_TYPES = {
    "uint8": (np.uint8, 0, 250),
    "uint16": (np.uint16, 0, 4000),
    "int16": (np.int16, 0, 4000),
    "int16-wide": (np.int16, -30000, 30000),
    "int32-wide": (np.int32, -(10**9), 10**9),
    "float16": (np.float16, 0, 2000),
}


@pytest.fixture(params=INPUT_TYPES.values(), ids=INPUT_TYPES.keys())
def typed_image_pair(
    request: pytest.FixtureRequest,
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """The same image pair twice: as float64 arrays, and stored in the tested input type (same pixel values)."""
    dtype, min_value, max_value = request.param
    image_true, image_test = _make_image_pair(200, min_value, max_value)
    return (image_true, image_test), (image_true.astype(dtype), image_test.astype(dtype))


@pytest.fixture
def no_tf32(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use full float32 precision for GPU convolutions, so that GPU and CPU results can be compared closely."""
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)


@pytest.fixture
def fails_only_when_copying_back() -> Any:
    """Check the GPU code path on machines without a GPU, using PyTorch's "meta" device.

    Tensors on the "meta" device have no data, so a computation on it can only fail when the result is copied back to
    the CPU. Any other error, e.g. because a tensor was left on the CPU (issue #6), makes the test fail.
    """
    return pytest.raises(
        (NotImplementedError, RuntimeError), match="Cannot copy out of meta tensor|cannot be called on meta tensors"
    )
