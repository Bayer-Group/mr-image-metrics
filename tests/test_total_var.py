"""Tests for MeanTotalVar (medimetrics/metrics/total_var.py)."""

import numpy as np
import pytest

from medimetrics.metrics import MeanTotalVar


def test_constant_image_has_no_variation() -> None:
    assert MeanTotalVar().compute(np.full((32, 32), 7.0)) == 0.0


def test_integer_input_gives_same_result_as_float(typed_image_pair) -> None:
    """Issue #5: uint16 input gave wrong values and int16 input gave NaN (overflow)."""
    (_, image), (_, typed_image) = typed_image_pair
    assert MeanTotalVar().compute(typed_image) == pytest.approx(MeanTotalVar().compute(image), rel=1e-6)
