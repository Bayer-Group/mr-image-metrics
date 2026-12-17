"""Tests for LPIPS (medimetrics/metrics/lpips.py)."""

import pytest
import torch

from medimetrics.metrics import LPIPS

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_identical_images_give_zero(normalized_image_pair) -> None:
    image, _ = normalized_image_pair
    assert LPIPS().compute(image, image) == pytest.approx(0.0, abs=1e-6)


def test_uses_cpu_by_default_even_if_a_gpu_is_available(normalized_image_pair, monkeypatch) -> None:
    """The GPU is only used when it is requested with device="cuda"."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    metric = LPIPS()
    assert metric.device == torch.device("cpu")
    assert metric.compute(*normalized_image_pair) > 0


def test_runs_entirely_on_the_selected_device(normalized_image_pair, fails_only_when_copying_back) -> None:
    with fails_only_when_copying_back:
        LPIPS(device="meta").compute(*normalized_image_pair)


@requires_cuda
def test_gpu_gives_same_result_as_cpu(normalized_image_pair, no_tf32) -> None:
    expected = LPIPS().compute(*normalized_image_pair)
    assert LPIPS(device="cuda").compute(*normalized_image_pair) == pytest.approx(expected, rel=1e-3)
