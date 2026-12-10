"""Tests for CW-SSIM (medimetrics/metrics/cwssim.py).

Small images are used, because building the pyramid filters for large images is slow.
"""

import pytest
import torch

from medimetrics.metrics import CWSSIM

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_uses_cpu_by_default_even_if_a_gpu_is_available(make_image_pair, monkeypatch) -> None:
    """The GPU is only used when it is requested with device="cuda"."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    metric = CWSSIM()
    assert metric.device == torch.device("cpu")
    assert 0 < metric.compute(*make_image_pair(64)) < 1


def test_one_instance_can_be_used_for_different_image_sizes(make_image_pair) -> None:
    """Issue #7: the pyramid filters were built only for the first image size, so other sizes crashed."""
    small = make_image_pair(64)  # padded to 64 x 64
    large = make_image_pair(100)  # padded to 128 x 128
    expected_small, expected_large = CWSSIM().compute(*small), CWSSIM().compute(*large)

    metric = CWSSIM()
    assert metric.compute(*small) == expected_small
    assert metric.compute(*large) == expected_large
    assert metric.compute(*small) == expected_small


@pytest.mark.parametrize(
    "size, forward, expected",
    [(4, True, [3, 0, 1, 2]), (4, False, [1, 2, 3, 0]), (5, True, [3, 4, 0, 1, 2]), (5, False, [2, 3, 4, 0, 1])],
)
def test_freq_shift_indices(size, forward, expected) -> None:
    """Issue #6: freq_shift was rewritten so that it also works on a GPU; the indices must not change."""
    indices = CWSSIM().freq_shift(size, forward, torch.device("cpu"))
    assert indices.dtype == torch.long
    assert indices.tolist() == expected


def test_freq_shift_creates_indices_on_the_selected_device() -> None:
    """Issue #6: freq_shift called np.array() on a GPU tensor, which fails."""
    assert CWSSIM().freq_shift(8, True, torch.device("meta")).device.type == "meta"


def test_runs_entirely_on_the_selected_device(make_image_pair, fails_only_when_copying_back) -> None:
    """Issue #6: CW-SSIM crashed on a GPU."""
    with fails_only_when_copying_back:
        CWSSIM(device="meta").compute(*make_image_pair(64))


@requires_cuda
def test_gpu_gives_same_result_as_cpu(make_image_pair, no_tf32) -> None:
    """Issue #6: CW-SSIM crashed on a GPU."""
    image_pair = make_image_pair(64)
    expected = CWSSIM().compute(*image_pair)
    assert CWSSIM(device="cuda").compute(*image_pair) == pytest.approx(expected, rel=1e-3)
