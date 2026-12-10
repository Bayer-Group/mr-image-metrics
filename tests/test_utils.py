"""Tests for as_float_image (medimetrics/utils/utils.py), used by the metrics to handle all input types (issue #5)."""

import numpy as np
import pytest

from medimetrics.utils import as_float_image


@pytest.mark.parametrize("dtype", [np.bool_, np.uint8, np.uint16, np.int8, np.int16, np.int32, np.int64, np.float16])
def test_integer_bool_and_float16_images_are_converted_to_float64(dtype) -> None:
    image = np.array([[0, 1], [1, 0]]).astype(dtype)
    result = as_float_image(image)
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, image.astype(np.float64))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, ">f4", ">f8", np.complex128])
def test_other_images_are_returned_unchanged(dtype) -> None:
    """float32 and float64 (also big-endian) and complex images must not be changed, so metric values stay the same."""
    image = np.array([[0.5, 1.5], [2.5, 3.5]], dtype=dtype)
    assert as_float_image(image) is image


def test_masked_arrays_keep_their_mask() -> None:
    image = np.ma.masked_array([[1, 2], [3, 4]], mask=[[0, 1], [0, 0]], dtype=np.uint16)
    result = as_float_image(image)
    assert isinstance(result, np.ma.MaskedArray)
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result.mask, image.mask)
    float_image = np.ma.masked_array([[1.0, 2.0]], mask=[[0, 1]])
    assert as_float_image(float_image) is float_image
