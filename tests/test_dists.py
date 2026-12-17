"""Tests for DISTS (medimetrics/metrics/dists.py)."""

import pytest
import torch

from medimetrics.metrics import DISTS

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_identical_images_give_zero(normalized_image_pair) -> None:
    image, _ = normalized_image_pair
    assert DISTS().compute(image, image) == pytest.approx(0.0, abs=1e-5)


def test_uses_cpu_by_default_even_if_a_gpu_is_available(normalized_image_pair, monkeypatch) -> None:
    """The GPU is only used when it is requested with device="cuda"."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    metric = DISTS()
    assert metric.device == torch.device("cpu")
    assert metric.compute(*normalized_image_pair) > 0


def test_runs_entirely_on_the_selected_device(normalized_image_pair, fails_only_when_copying_back) -> None:
    """Issue #6: DISTS crashed on a GPU, because the input images stayed on the CPU."""
    with fails_only_when_copying_back:
        DISTS(device="meta").compute(*normalized_image_pair)


@requires_cuda
def test_gpu_gives_same_result_as_cpu(normalized_image_pair, no_tf32) -> None:
    expected = DISTS().compute(*normalized_image_pair)
    assert DISTS(device="cuda").compute(*normalized_image_pair) == pytest.approx(expected, rel=1e-3)
