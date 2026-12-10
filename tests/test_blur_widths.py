"""Tests for BlurJNB, BlurCPBD and BlurWidths (medimetrics/metrics/blur_widths.py)."""

import numpy as np
import pytest

from medimetrics.metrics import BlurCPBD, BlurJNB, BlurWidths


@pytest.mark.parametrize("metric_class", [BlurJNB, BlurCPBD, BlurWidths])
def test_integer_input_gives_same_result_as_float(metric_class, typed_image_pair) -> None:
    """Issue #5: float16 input gave a different BlurJNB value."""
    (_, image), (_, typed_image) = typed_image_pair
    assert metric_class().compute(typed_image) == pytest.approx(metric_class().compute(image), rel=1e-6)


@pytest.mark.parametrize("shape", [(128, 256), (256, 128), (256, 192), (192, 256)])
def test_jnb_examines_the_whole_non_square_image(shape, make_phantom) -> None:
    """Issue #12: for non-square images, row and column block indices were swapped and part of the image was
    never examined. The same anatomy must give the same value wherever it is placed in the image."""
    phantom = make_phantom(128)
    values = []
    for row, col in [(0, 0), (shape[0] - 128, shape[1] - 128)]:  # top-left and bottom-right corner
        image = np.zeros(shape)
        image[row : row + 128, col : col + 128] = phantom
        values.append(BlurJNB().compute(image))
    assert np.isfinite(values[0])
    assert values[1] == pytest.approx(values[0])
