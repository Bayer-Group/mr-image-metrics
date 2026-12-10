"""Tests for VarLaplace (medimetrics/metrics/var_laplace.py)."""

import numpy as np
import pytest

from medimetrics.metrics import VarLaplace


def test_constant_image_gives_zero() -> None:
    assert VarLaplace().compute(np.full((32, 32), 7.0)) == 0.0


def test_integer_input_gives_same_result_as_float(typed_image_pair) -> None:
    """Issue #5: skimage rescaled integer images to [0, 1] or [-1, 1], so the result depended on the data type."""
    (_, image), (_, typed_image) = typed_image_pair
    assert VarLaplace().compute(typed_image) == pytest.approx(VarLaplace().compute(image), rel=1e-6)
