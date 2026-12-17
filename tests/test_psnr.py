"""Tests for PSNR (medimetrics/metrics/psnr.py)."""

import numpy as np
import pytest

from medimetrics.metrics import PSNR


def test_known_value() -> None:
    image_true = np.array([[10.0, 20.0], [30.0, 40.0]])
    image_test = np.array([[20.0, 10.0], [30.0, 44.0]])
    # MSE = 54, data range = 44 - 10 = 34
    expected = 10 * np.log10(34.0**2 / 54.0)
    assert PSNR().compute(image_true, image_test) == pytest.approx(expected)


def test_identical_images_give_infinity(image_pair) -> None:
    image_true, _ = image_pair
    assert PSNR().compute(image_true, image_true) == np.inf


def test_integer_input_gives_same_result_as_float(typed_image_pair) -> None:
    """Issue #5: uint16 input gave a negative PSNR because negative differences wrapped around."""
    (image_true, image_test), (typed_true, typed_test) = typed_image_pair
    expected = PSNR().compute(image_true, image_test)
    assert PSNR().compute(typed_true, typed_test) == pytest.approx(expected, rel=1e-6)
