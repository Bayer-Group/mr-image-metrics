"""Tests for MAE (medimetrics/metrics/mae.py)."""

import numpy as np
import pytest

from medimetrics.metrics import MAE


def test_known_value() -> None:
    image_true = np.array([[10.0, 20.0], [30.0, 40.0]])
    image_test = np.array([[20.0, 10.0], [30.0, 44.0]])
    # absolute differences: 10, 10, 0, 4
    assert MAE().compute(image_true, image_test) == pytest.approx(6.0)


def test_integer_input_gives_same_result_as_float(typed_image_pair) -> None:
    """Issue #5: uint16 input gave 32768 instead of 10 because negative differences wrapped around."""
    (image_true, image_test), (typed_true, typed_test) = typed_image_pair
    expected = MAE().compute(image_true, image_test)
    assert MAE().compute(typed_true, typed_test) == pytest.approx(expected, rel=1e-6)
