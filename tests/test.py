import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Type, Union

import numpy as np
import pytest
from pytest import approx
from skimage.data import shepp_logan_phantom

from medimetrics.base import Distortion, FullRefMetric, NonRefMetric
from medimetrics.distortions import (
    BiasField,
    ElasticDeformation,
    GammaHigh,
    GammaLow,
    GaussianBlur,
    GaussianNoise,
    Ghosting,
    ReplaceArtifact,
    ShiftIntensity,
    Stripes,
    Translation,
)
from medimetrics.metrics import (
    BRISQUE,
    CWSSIM,
    DICE,
    DISTS,
    LPIPS,
    MAE,
    MLC,
    MSE,
    MSLC,
    MSSSIM,
    NIQE,
    NMI,
    NMSE,
    PCC,
    PSNR,
    SSIM,
    BlurCPBD,
    BlurEffect,
    BlurJNB,
    BlurRatio,
    BlurWidths,
    MeanBlur,
    MeanTotalVar,
    VarLaplace,
)


def test_all_metrics() -> None:
    full_ref_metrics: Dict[Type[FullRefMetric], float] = {
        SSIM: 0.0921228,
        MSSSIM: 0.1670256858,
        CWSSIM: 0.54867559671,
        PSNR: 7.586984038,
        MSE: 875072500.0,
        MAE: 23379.537,
        NMSE: 43265.363,
        LPIPS: 0.93677061,
        DISTS: 0.29267913,
        NMI: 1.03907630,
        PCC: 0.4285577,
    }

    non_ref_metrics: Dict[Type[NonRefMetric], float] = {
        BlurWidths: 3.434210777,
        BlurJNB: 38.511730,
        BlurCPBD: 0.7203690,
        MeanTotalVar: 5091.3994,
        VarLaplace: 124426790.0,
        NIQE: 34.750538,
        BRISQUE: 36.781788,
        MeanBlur: 0.15132087,
        BlurEffect: 0.194720,
        BlurRatio: 2.1108674,
        MLC: 0.8189621684,
        MSLC: 0.46369055353,
    }
    seg_metrics: Dict[Type[FullRefMetric], float] = {DICE: 0.9925010017752876}

    # create test images:
    np.random.seed(1234)
    image_true = np.random.randint(0, np.iinfo(np.uint16).max, size=(240, 240)).astype(np.float32)
    blur = GaussianBlur(5)
    gamma = GammaLow(5)
    trans = Translation(5)
    image_test = blur(gamma(trans(image_true, 3), 5), 3)

    coords = [(x, y) for x in list(range(10)) + list(range(230, 240)) for y in list(range(10)) + list(range(230, 240))]
    image_true[coords] = 0
    image_test[coords] = 0

    # create segmentations:
    image_true_seg = image_true > 1000
    image_test_seg = image_test > 1000

    for full_ref_metric, result_value in full_ref_metrics.items():
        # check results on reference images:
        FR = full_ref_metric()
        result = FR.compute(image_true, image_test)
        print(FR.__class__.__name__, ": ", result, ",")
        assert result == approx(result_value, rel=1e-5)

    for non_ref_metric, result_value in non_ref_metrics.items():
        # check results on reference images:
        NR = non_ref_metric()
        result = NR.compute(image_test)
        print(NR.__class__.__name__, ": ", result, ",")
        assert result == approx(result_value, rel=1e-5)

    for seg_metric, result_value in seg_metrics.items():
        # check results on reference images:
        SM = seg_metric()
        result = SM.compute(image_test_seg, image_true_seg)
        print(SM.__class__.__name__, ": ", result)
        assert result == approx(result_value, rel=1e-5)


def test_all_distortions() -> None:
    # create test image:
    np.random.seed(1234)
    image_true = np.random.randint(0, np.iinfo(np.uint16).max, size=(240, 240)).astype(np.float32)
    blur = GaussianBlur(5)
    gamma = GammaLow(5)
    trans = Translation(5)
    image_test = blur(gamma(trans(image_true, 3), 5), 3)

    coords = [(x, y) for x in list(range(10)) + list(range(230, 240)) for y in list(range(10)) + list(range(230, 240))]
    image_test[coords] = 0

    distortions: Dict[Type[Distortion], Tuple[Type[FullRefMetric], float]] = {
        BiasField: (MSE, 2651162400.0),
        Stripes: (MSE, 571848806.9771347),
        Ghosting: (MSE, 891331.2441304654),
        GaussianNoise: (MSE, 42687096.0),
        GaussianBlur: (MSE, 16478158.0),
        GammaLow: (MSE, 64989510.0),
        GammaHigh: (MSE, 233713710.0),
        ShiftIntensity: (MSE, 313777950.0),
        ReplaceArtifact: (MSE, 20263744.0),
        Translation: (MSE, 567287200.0),
        ElasticDeformation: (MSE, 70412070.0),
    }

    for distortion, result in distortions.items():
        D = distortion(5)
        M = result[0]()
        np.random.seed(42)
        diff = M.compute(image_test, D(image_test, 5))
        print(D.__class__.__name__, ": ", diff, ",")
        assert diff == approx(result[1], rel=1e-5)


# Regression test on a structured image: every metric is evaluated on a Shepp-Logan phantom under every
# distortion and compared against stored reference values, so that dependency upgrades (torch, Pillow, ...)
# which change metric values are detected. Regenerate the reference file with:
#     python tests/test.py --update-golden
GOLDEN_FILE = Path(__file__).parent / "data" / "phantom_golden.json"

FULL_REF_METRICS: List[Type[FullRefMetric]] = [SSIM, MSSSIM, CWSSIM, PSNR, MSE, MAE, NMSE, LPIPS, DISTS, NMI, PCC]
NON_REF_METRICS: List[Type[NonRefMetric]] = [
    BlurWidths,
    BlurJNB,
    BlurCPBD,
    MeanTotalVar,
    VarLaplace,
    NIQE,
    BRISQUE,
    MeanBlur,
    BlurEffect,
    BlurRatio,
    MLC,
    MSLC,
]
SEG_METRICS: List[Type[FullRefMetric]] = [DICE]
ALL_METRICS = FULL_REF_METRICS + NON_REF_METRICS + SEG_METRICS
DISTORTIONS: List[Type[Distortion]] = [
    BiasField,
    Stripes,
    Ghosting,
    GaussianNoise,
    GaussianBlur,
    GammaLow,
    GammaHigh,
    ShiftIntensity,
    ReplaceArtifact,
    Translation,
    ElasticDeformation,
]
SEG_THRESHOLD = 1000


def make_phantom_cases() -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """(reference, distorted) pairs: 200x200 Shepp-Logan phantom with MR-like intensities, each distortion at
    strength 3 of 5."""
    phantom = shepp_logan_phantom().reshape(200, 2, 200, 2).mean(axis=(1, 3))  # 400x400 -> 200x200
    image_true = (phantom * 4000).astype(np.float32)
    cases = {}
    for distortion in DISTORTIONS:
        np.random.seed(42)
        cases[distortion.__name__] = (image_true, distortion(5)(image_true.copy(), 3).astype(np.float32))
    return cases


def compute_metric(
    metric_class: Union[Type[FullRefMetric], Type[NonRefMetric]], cases: Dict[str, Tuple[np.ndarray, np.ndarray]]
) -> Dict[str, float]:
    metric = metric_class()  # one instance for all cases: CWSSIM builds its filter pyramid only once (~30 s)
    results = {}
    for name, (image_true, image_test) in cases.items():
        if metric_class in SEG_METRICS:
            value = metric.compute(image_true > SEG_THRESHOLD, image_test > SEG_THRESHOLD)
        elif issubclass(metric_class, NonRefMetric):
            value = metric.compute(image_test)
        else:
            value = metric.compute(image_true, image_test)
        results[name] = float(value)
    return results


@pytest.fixture(scope="module")
def phantom_cases() -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    return make_phantom_cases()


@pytest.mark.parametrize("metric_class", ALL_METRICS, ids=lambda m: m.__name__)
def test_metric_regression_phantom(
    metric_class: Union[Type[FullRefMetric], Type[NonRefMetric]], phantom_cases: Dict[str, Tuple[np.ndarray, np.ndarray]]
) -> None:
    expected = json.loads(GOLDEN_FILE.read_text())[metric_class.__name__]
    assert compute_metric(metric_class, phantom_cases) == approx(expected, rel=1e-5)


def update_golden() -> None:
    cases = make_phantom_cases()
    golden = {metric_class.__name__: compute_metric(metric_class, cases) for metric_class in ALL_METRICS}
    GOLDEN_FILE.parent.mkdir(exist_ok=True)
    GOLDEN_FILE.write_text(json.dumps(golden, indent=2) + "\n")
    print(f"Wrote {GOLDEN_FILE}")


if __name__ == "__main__":
    if "--update-golden" in sys.argv:
        update_golden()
    else:
        test_all_metrics()
        test_all_distortions()
