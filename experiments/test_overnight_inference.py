"""TTA 좌표 구성과 입력 대응을 GPU 없이 검사한다."""
import numpy as np

from experiments.geometry_robustness import transform_points
from experiments.overnight_inference import comparison_views, variant_points


def test_clean_and_z90_tta_use_identical_input_sets():
    views = comparison_views()["yaw_tta4"]
    assert set(views["clean"]) == set(views["rotate_z90"])
    xyz = np.random.default_rng(23).normal(size=(24, 3)).astype(np.float32)
    clean = sorted(views["clean"])
    turned = sorted(views["rotate_z90"])
    for a, b in zip(clean, turned, strict=True):
        np.testing.assert_array_equal(variant_points(xyz, a), variant_points(xyz, b))


def test_tta_composes_after_input_disturbance_and_keeps_point_order():
    xyz = (np.random.default_rng(27).normal(size=(32, 3)) * [2, 1, .5]).astype(np.float32)
    for condition in ("rotate_x90", "anisotropic_xz"):
        variant = comparison_views()["yaw_tta4"][condition][1]
        actual = variant_points(xyz, variant)
        expected = transform_points(transform_points(xyz, condition), "rotate_z90")
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == np.float32
    xyz_snapshot = xyz.copy()
    for strategy in comparison_views().values():
        for variants in strategy.values():
            for variant in variants:
                assert variant_points(xyz, variant).shape == xyz.shape
    np.testing.assert_array_equal(xyz, xyz_snapshot)
