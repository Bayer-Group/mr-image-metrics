"""Tests for BlurEffect (medimetrics/metrics/blur_effect.py)."""

import pytest
from scipy.ndimage import gaussian_filter

from medimetrics.metrics import BlurEffect


def test_more_blur_gives_higher_value(image_pair) -> None:
    image, _ = image_pair
    values = [BlurEffect().compute(gaussian_filter(image, sigma)) for sigma in (0.5, 1, 2, 4)]
    assert values == sorted(values)


def test_integer_input_gives_same_result_as_float(typed_image_pair) -> None:
    """Issue #5: integer input was rounded inside the uniform filter, and float16 input raised an error."""
    (_, image), (_, typed_image) = typed_image_pair
    assert BlurEffect().compute(typed_image) == pytest.approx(BlurEffect().compute(image), rel=1e-6)
