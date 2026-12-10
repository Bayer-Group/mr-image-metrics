"""Tests for BlurRatio and MeanBlur (medimetrics/metrics/blur_ratio.py)."""

import pytest

from medimetrics.metrics import BlurRatio, MeanBlur


@pytest.mark.parametrize("metric_class", [BlurRatio, MeanBlur])
def test_integer_input_gives_same_result_as_float(metric_class, typed_image_pair) -> None:
    """Issue #5: differences (uint16) and sums of neighbors (uint8) overflowed for integer input."""
    (_, image), (_, typed_image) = typed_image_pair
    assert metric_class().compute(typed_image) == pytest.approx(metric_class().compute(image), rel=1e-6)
