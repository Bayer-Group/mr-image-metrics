"""Tests for NMSE (medimetrics/metrics/nmse.py)."""

import numpy as np
import pytest

from medimetrics.metrics import NMSE


def test_known_value() -> None:
    image_true = np.array([[10.0, 20.0], [30.0, 40.0]])
    image_test = np.array([[20.0, 10.0], [30.0, 44.0]])
    # MSE divided by the corrected standard deviation of the reference (paper, Supplementary Eq. 37)
    expected = 54.0 / np.std([10.0, 20.0, 30.0, 40.0], ddof=1)
    assert NMSE().compute(image_true, image_test) == pytest.approx(expected)


def test_integer_input_gives_same_result_as_float(typed_image_pair) -> None:
    """Issue #5: differences and squares overflowed for integer input."""
    (image_true, image_test), (typed_true, typed_test) = typed_image_pair
    expected = NMSE().compute(image_true, image_test)
    assert NMSE().compute(typed_true, typed_test) == pytest.approx(expected, rel=1e-6)
