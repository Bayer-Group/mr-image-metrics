"""Tests for SSIM and MS-SSIM (medimetrics/metrics/ssim.py)."""

import pytest
import torch

from medimetrics.metrics import MSSSIM, SSIM

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

THREE_SCALES = [0.0448, 0.2856, 0.3001]


@pytest.mark.parametrize("metric_class", [SSIM, MSSSIM])
def test_integer_input_gives_same_result_as_float(metric_class, typed_image_pair) -> None:
    """Issue #5: for SSIM, the data range of signed integer images could overflow (e.g. int16 from -30000 to 30000)."""
    (image_true, image_test), (typed_true, typed_test) = typed_image_pair
    expected = metric_class().compute(image_true, image_test)
    assert metric_class().compute(typed_true, typed_test) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("metric_class", [SSIM, MSSSIM])
def test_uses_cpu_by_default_even_if_a_gpu_is_available(metric_class, image_pair, monkeypatch) -> None:
    """The GPU is only used when it is requested with device="cuda"."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    metric = metric_class()
    assert metric.device == torch.device("cpu")
    assert 0 < metric.compute(*image_pair) < 1


def test_msssim_raises_clear_error_for_too_small_images(make_image_pair) -> None:
    """Issue #8: images smaller than 176 px returned NaN or crashed in the padding."""
    with pytest.raises(ValueError, match="at least 176 x 176 pixels"):
        MSSSIM().compute(*make_image_pair(175))


def test_msssim_works_from_the_minimum_image_size(make_image_pair) -> None:
    assert 0 < MSSSIM().compute(*make_image_pair(176)) < 1


@pytest.mark.parametrize("kernel_size", [8, 11])
def test_msssim_minimum_size_is_kernel_size_at_the_coarsest_scale(kernel_size, make_image_pair) -> None:
    """With 5 scales, the minimum is kernel_size * 16 pixels per side, also for even kernel sizes."""
    min_size = kernel_size * 16
    assert 0 < MSSSIM().compute(*make_image_pair(min_size), kernel_size=kernel_size) < 1
    with pytest.raises(ValueError, match=f"at least {min_size} x {min_size} pixels"):
        MSSSIM().compute(*make_image_pair(min_size - 1), kernel_size=kernel_size)


def test_msssim_small_images_work_with_fewer_scales(make_image_pair) -> None:
    image_true, image_test = make_image_pair(64)
    assert MSSSIM().compute(image_true, image_true, betas=THREE_SCALES) == pytest.approx(1.0)
    assert 0 < MSSSIM().compute(image_true, image_test, betas=THREE_SCALES) < 1


def test_msssim_inverted_contrast_gives_zero_and_not_nan(make_phantom) -> None:
    """Issue #8: a negative contrast value raised to a fractional power gave NaN."""
    image = make_phantom(256)
    assert MSSSIM().compute(image, image.max() - image) == 0.0


@pytest.mark.parametrize("metric_class", [SSIM, MSSSIM])
def test_runs_entirely_on_the_selected_device(
    metric_class, normalized_image_pair, fails_only_when_copying_back
) -> None:
    with fails_only_when_copying_back:
        metric_class(device="meta").compute(*normalized_image_pair)


@requires_cuda
@pytest.mark.parametrize("metric_class", [SSIM, MSSSIM])
def test_gpu_gives_same_result_as_cpu(metric_class, normalized_image_pair, no_tf32) -> None:
    expected = metric_class().compute(*normalized_image_pair)
    assert metric_class(device="cuda").compute(*normalized_image_pair) == pytest.approx(expected, rel=1e-3)
