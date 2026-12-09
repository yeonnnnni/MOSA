"""기하 변환의 라벨 보존·대응·정규화 통제를 CPU에서 검사한다."""
import copy
import itertools

import numpy as np
import pytest

from experiments.geometry_robustness import (
    SCENE_CONDITIONS, apply_transform, bbox_normalize, pca_diagnostics, transform_points, transform_scene,
)


def make_scene(layout="apart"):
    points = np.array([[-0.6,-0.1,0.2], [-0.2,0.3,-0.1], [0.9,0.1,0.3], [0.1,-0.2,-0.3]], dtype=np.float32)
    isolated = np.stack([points, points * [0.8, 1.1, 0.9]]).astype(np.float32)
    gap = 0.4 if layout == "apart" else 0.0
    translation = isolated[0][np.argmax(isolated[0,:,0])] - isolated[1][np.argmin(isolated[1,:,0])] + [gap,0,0]
    xyz = np.concatenate([isolated[0], isolated[1]+translation]).astype(np.float32)
    center = xyz.mean(0)
    xyz -= center
    matrices = np.tile(np.eye(4), (2,1,1))
    matrices[0,:3,3] = -center
    matrices[1,:3,3] = translation-center
    return dict(xyz=xyz, isolated_xyz=isolated, isolated_to_scene=matrices,
                n_objects=2, object_index=np.repeat(np.arange(2),4), object_ids=["a","b"],
                heatmap=np.array([0,1,1,0,0,0,0,0],dtype=np.float32),
                isolated_heatmap=np.array([[0,1,1,0],[0,0,0,0]],dtype=np.float32),
                target_mask=np.array([1,1,1,1,0,0,0,0],dtype=bool), target_objects=np.array([1,0],dtype=bool),
                original_point_index=np.arange(8), source_centers=np.array([[1,2,3],[2,3,4]],dtype=np.float32),
                source_scales=np.array([2,3],dtype=np.float32), layout=layout, text="test query",
                scene_id="test-0",family_id="family-0")


def test_rotation_and_anisotropy_have_expected_geometry():
    points = np.array([[1.,0,0], [-1,0,0], [0,2,0], [0,-2,0]])
    expected = points @ np.array([[0,-1,0],[1,0,0],[0,0,1]]).T
    np.testing.assert_allclose(transform_points(points,"rotate_z90"),expected,atol=1e-10)
    for _ in range(4):
        points=transform_points(points,"rotate_z90")
    np.testing.assert_allclose(points,np.array([[1.,0,0],[-1,0,0],[0,2,0],[0,-2,0]]),atol=1e-10)
    altered=transform_points(points,"anisotropic_train")
    np.testing.assert_allclose(np.ptp(altered,axis=0),np.ptp(points,axis=0)*[1.2,1.,.85])


def test_global_uniform_scale_cancels_in_normalization():
    points=np.random.default_rng(4).normal(size=(200,3)).astype(np.float32)+[2,5,-3]
    for condition in ("uniform_scale_0.5","uniform_scale_2"):
        np.testing.assert_allclose(bbox_normalize(transform_points(points,condition)),bbox_normalize(points),atol=2e-6)


def test_training_tilts_preserve_float32_and_invert_each_other():
    points = np.random.default_rng(12).normal(size=(64, 3)).astype(np.float32)
    moved = transform_points(points, "rotate_x45")
    assert moved.dtype == np.float32
    assert not np.allclose(moved, points)
    np.testing.assert_allclose(transform_points(moved, "rotate_x_m45"), points, atol=2e-7)


@pytest.mark.parametrize("condition",SCENE_CONDITIONS)
def test_scene_preserves_labels_order_and_coordinate_contract(condition):
    original=make_scene()
    snapshot=copy.deepcopy(original)
    changed=transform_scene(original,condition)
    for key in ("heatmap","isolated_heatmap","target_mask","target_objects","original_point_index","object_index"):
        np.testing.assert_array_equal(changed[key],original[key])
    assert changed["scene_id"]==original["scene_id"] and changed["text"]==original["text"]
    np.testing.assert_array_equal(original["xyz"],snapshot["xyz"])
    np.testing.assert_array_equal(original["isolated_xyz"],snapshot["isolated_xyz"])
    for obj in range(2):
        np.testing.assert_allclose(apply_transform(changed["isolated_xyz"][obj],changed["isolated_to_scene"][obj]),
                                   changed["xyz"][changed["object_index"]==obj],atol=3e-5)
        source=original["isolated_xyz"][obj]*original["source_scales"][obj]+original["source_centers"][obj]
        np.testing.assert_allclose(apply_transform(source,changed["source_to_isolated"][obj]),changed["isolated_xyz"][obj],atol=3e-5)
    bounds=changed["geometry_transform"]["bounds_after"]
    np.testing.assert_allclose(bounds["minimum"],changed["xyz"].min(0))
    np.testing.assert_allclose(bounds["maximum"],changed["xyz"].max(0))


@pytest.mark.parametrize("layout",["apart","touching"])
def test_relative_transform_rebuilds_contact_and_is_deterministic(layout):
    item=make_scene(layout)
    for condition in ("object_scale","object_rotate_z"):
        one=transform_scene(item,condition,seed=9)
        two=transform_scene(item,condition,seed=9)
        np.testing.assert_array_equal(one["xyz"],two["xyz"])
        first=one["xyz"][:4];second=one["xyz"][4:]
        right=first[np.argmax(first[:,0])];left=second[np.argmin(second[:,0])]
        np.testing.assert_allclose(left-right,[.4 if layout=="apart" else 0,0,0],atol=1e-6)
        assert all(.75<=row["scale"]<=1.25 for row in one["geometry_transform"]["parameters"])


def test_combined_uses_same_object_factors_as_individual_controls():
    item=make_scene()
    scale=transform_scene(item,"object_scale")["geometry_transform"]["parameters"]
    rotation=transform_scene(item,"object_rotate_z")["geometry_transform"]["parameters"]
    combined=transform_scene(item,"combined")["geometry_transform"]["parameters"]
    for a,b,c in zip(scale,rotation,combined):
        assert a["scale"]==c["scale"]
        assert b["rotation_z_degrees"]==c["rotation_z_degrees"]


def test_noncontiguous_group_order_is_preserved():
    item=make_scene()
    order=np.array([0,4,1,5,2,6,3,7])
    for key in ("xyz","heatmap","target_mask","object_index","original_point_index"):
        item[key]=item[key][order]
    changed=transform_scene(item,"object_rotate_z")
    np.testing.assert_array_equal(changed["original_point_index"],order)
    np.testing.assert_array_equal(changed["heatmap"],item["heatmap"])


def test_pca_is_proper_rotation_with_documented_degenerate_case():
    rng=np.random.default_rng(3)
    points=(rng.exponential(size=(300,3))*[3,1,.2]).astype(np.float64)
    canonical,matrix=transform_points(points,"pca_canonical",return_transform=True)
    assert np.linalg.det(matrix[:3,:3])==pytest.approx(1)
    np.testing.assert_allclose(canonical.mean(0),0,atol=1e-12)
    for condition in ("pca_rotate_z90","pca_rotate_x90"):
        np.testing.assert_allclose(transform_points(points,condition),canonical,atol=1e-10)
    cube=np.array(list(itertools.product([-1.,1.],repeat=3)))
    assert pca_diagnostics(cube)["degenerate_axes"]
    with pytest.warns(RuntimeWarning,match="퇴화"):
        transformed=transform_points(cube,"pca_canonical")
    assert np.isfinite(transformed).all()
