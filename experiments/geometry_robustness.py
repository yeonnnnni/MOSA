"""라벨과 점 대응을 유지하는 결정적 기하 변환. NumPy만 사용한다.

Instance 정보는 합성 장면의 물체 변환·재배치에만 사용한다. 모델 입력에 instance
정답을 추가하지 않는다. 기능 라벨을 유지한 좌표 교란이며 중력·접촉 물리의 재평가는 아니다.
"""
from __future__ import annotations

import copy
import hashlib
import json
import warnings

import numpy as np


POINT_CONDITIONS = (
    "identity", "rotate_z90", "rotate_z180", "rotate_z270", "rotate_z_m45", "rotate_z45", "rotate_x90",
    "rotate_x45", "rotate_x_m45",
    "uniform_scale_0.5", "uniform_scale_2", "anisotropic_train", "anisotropic_xz",
    "rotate_z90_anisotropic_xz",
    "pca_canonical", "pca_rotate_z90", "pca_rotate_x90", "pca_anisotropic_xz",
)
SCENE_CONDITIONS = POINT_CONDITIONS + ("object_scale", "object_rotate_z", "combined")


def _points(xyz):
    value = np.asarray(xyz)
    if value.ndim != 2 or value.shape[1] != 3 or not len(value) or not np.isfinite(value).all():
        raise ValueError("xyz는 유한한 값의 비어 있지 않은 (N,3) 배열이어야 합니다.")
    return value


def _rotation(axis, degrees):
    angle = np.deg2rad(degrees)
    cosine, sine = np.cos(angle), np.sin(angle)
    if abs(cosine) < 1e-14:
        cosine = 0.0
    if abs(sine) < 1e-14:
        sine = 0.0
    if axis == "z":
        return np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]], dtype=np.float64)
    if axis == "x":
        return np.array([[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]], dtype=np.float64)
    raise ValueError(f"지원하지 않는 회전축: {axis}")


def _linear(condition):
    if condition == "identity":
        return np.eye(3)
    rotations = {"rotate_z90": ("z", 90), "rotate_z180": ("z", 180), "rotate_z270": ("z", 270), "rotate_z_m45": ("z", -45),
                 "rotate_z45": ("z", 45), "rotate_x90": ("x", 90),
                 "rotate_x45": ("x", 45), "rotate_x_m45": ("x", -45)}
    if condition in rotations:
        return _rotation(*rotations[condition])
    if condition in ("uniform_scale_0.5", "uniform_scale_2"):
        return np.eye(3) * (0.5 if condition.endswith("0.5") else 2.0)
    if condition == "anisotropic_train":
        return np.diag([1.2, 1.0, 0.85])
    if condition == "anisotropic_xz":
        return np.diag([1.5, 1.0, 0.75])
    if condition == "rotate_z90_anisotropic_xz":
        return _rotation("z", 90) @ np.diag([1.5, 1.0, 0.75])
    raise ValueError(f"지원하지 않는 전역 변환: {condition}. 가능 조건: {POINT_CONDITIONS}")


def apply_transform(xyz, matrix):
    """열벡터 homogeneous 4×4 convention을 (N,3) 점 배열에 적용한다."""
    xyz = _points(xyz)
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("변환은 유한한 4×4 행렬이어야 합니다.")
    dtype = xyz.dtype if np.issubdtype(xyz.dtype, np.floating) else np.float32
    return (xyz.astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]).astype(dtype)


def _pca_frame(xyz, *, variance_floor=1e-12, gap_tolerance=1e-5):
    """전체 xyz만으로 PCA 좌표계를 만든다. Instance/GT를 사용하지 않는다.

    고유축 부호는 투영의 3차 moment, 동률이면 절대 투영이 최대인 점으로 정한다.
    마지막 축을 필요시 뒤집어 det=+1을 강제한다. 반복 고유값·대칭·평면/선 퇴화에서는
    축과 부호가 불안정할 수 있으므로 정확한 회전 등가성을 보장하지 않는다.
    """
    points = _points(xyz).astype(np.float64)
    center = points.mean(axis=0)
    centered = points-center
    covariance = centered.T @ centered / len(points)
    eigenvalues, vectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    vectors = vectors[:, order]
    relative_gaps = np.diff(-eigenvalues) / max(float(eigenvalues[0]), variance_floor)
    sign_methods = []
    for axis in range(3):
        projection = centered @ vectors[:, axis]
        denominator = max(float(np.mean(projection**2)), variance_floor)**1.5
        third_moment = float(np.mean(projection**3)) / denominator
        if abs(third_moment) > 1e-7:
            sign = np.sign(third_moment)
            sign_methods.append("third_moment")
        else:
            sign = np.sign(projection[int(np.argmax(np.abs(projection)))]) or 1.0
            sign_methods.append("farthest_projection_point")
        vectors[:, axis] *= sign
    if np.linalg.det(vectors) < 0:
        vectors[:, -1] *= -1
    matrix = np.eye(4)
    matrix[:3, :3] = vectors.T
    matrix[:3, 3] = -vectors.T @ center
    degenerate = bool((relative_gaps < gap_tolerance).any() or eigenvalues[0] < variance_floor)
    diagnostics = {"eigenvalues": eigenvalues.tolist(), "relative_eigenvalue_gaps": relative_gaps.tolist(),
                   "degenerate_axes": degenerate, "rank_deficient": bool(eigenvalues[-1] < variance_floor),
                   "determinant": float(np.linalg.det(matrix[:3, :3])), "sign_methods": sign_methods,
                   "variance_floor": variance_floor, "gap_tolerance": gap_tolerance,
                   "caveat": "반복 고유값·대칭·퇴화에서 축/부호가 불안정할 수 있어 정확한 회전 등가성을 주장하지 않음"}
    return matrix, diagnostics


def pca_diagnostics(xyz):
    """PCA 퇴화·부호 선택 정보를 반환한다. 입력을 변경하지 않는다."""
    return _pca_frame(xyz)[1]


def transform_points(xyz, condition="identity", *, return_transform=False):
    """LASO 단일 입력 또는 전체 장면에 평균 중심 기준 전역 변환을 적용한다.

    반환은 원래 점 순서의 (N,3) 배열이다. return_transform=True이면 (배열, 4×4)를 반환한다.
    uniform_scale은 bbox floor가 활성화되지 않는 범위에서 정규화 뒤 상쇄되는 통제조건이다.
    pca_*는 이름의 변환을 먼저 적용한 뒤 PCA로 중심과 축을 정규화한다.
    """
    xyz = _points(xyz)
    if condition.startswith("pca_"):
        before = {"pca_canonical": "identity", "pca_rotate_z90": "rotate_z90",
                  "pca_rotate_x90": "rotate_x90", "pca_anisotropic_xz": "anisotropic_xz"}
        if condition not in before:
            raise ValueError(f"지원하지 않는 PCA 조건: {condition}")
        moved, first = transform_points(xyz, before[condition], return_transform=True)
        canonical, diagnostics = _pca_frame(moved)
        if diagnostics["degenerate_axes"]:
            warnings.warn("PCA 고유축 퇴화: 정확한 회전 등가성을 보장하지 않습니다.", RuntimeWarning, stacklevel=2)
        matrix = canonical @ first
        transformed = apply_transform(xyz, matrix)
        return (transformed, matrix) if return_transform else transformed
    linear = _linear(condition)
    center = xyz.astype(np.float64).mean(axis=0)
    matrix = np.eye(4)
    matrix[:3, :3] = linear
    matrix[:3, 3] = center - linear @ center
    transformed = apply_transform(xyz, matrix)
    return (transformed, matrix) if return_transform else transformed


def bbox_normalize(xyz):
    """기존 PartField의 bbox 중심·최장변 1.8 정규화를 CPU에서 계산한다."""
    xyz = _points(xyz).astype(np.float64)
    low, high = xyz.min(axis=0), xyz.max(axis=0)
    return (xyz - (low + high) / 2) * (1.8 / max(float((high-low).max()), 1e-6))


def _bounds(xyz):
    xyz = np.asarray(xyz)
    return {"minimum": xyz.min(axis=0).tolist(), "maximum": xyz.max(axis=0).tolist(),
            "extent": np.ptp(xyz, axis=0).tolist()}


def _object_rng(item, object_id, seed, stream=""):
    # Scene 개수·배치·배열 순서에 무관하게 같은 family/object의 변환을 유지한다.
    key = json.dumps([int(seed), item.get("family_id", item.get("scene_id", "")), str(object_id), stream])
    number = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    return np.random.default_rng(number)


def transform_scene(item, condition="identity", *, seed=20261202, apart_gap=None,
                    object_scale_range=(0.75, 1.25), object_angles=(-90.0, -45.0, 45.0, 90.0)):
    """점 순서·GT·target mask를 보존한 새 item을 반환한다. 입력은 변경하지 않는다.

    전역 변환은 xyz와 isolated_xyz에 같은 선형 성분을 반영하고 좌표 대응 행렬을 갱신한다.
    object_scale/object_rotate_z/combined는 isolated 물체를 각각 변환한 후 원래와 같은
    x 극점 접촉 또는 apart 간격으로 다시 놓는다. Instance 정보는 이 생성 단계에만 쓴다.

    isolated_xyz는 변환된 단독 입력이다. source_centers/scales는 원래 정규화 기록으로
    보존하며, 변환 뒤 원본 좌표 복원에는 source_to_isolated의 역행렬을 사용한다.
    scene_id/family_id는 paired 평가를 위해 유지하고 geometry_id를 별도로 만든다.
    """
    if condition not in SCENE_CONDITIONS:
        raise ValueError(f"지원하지 않는 장면 변환: {condition}")
    xyz = _points(item["xyz"])
    isolated = np.asarray(item["isolated_xyz"])
    objects = np.asarray(item["object_index"])
    old_matrices = np.asarray(item["isolated_to_scene"], dtype=np.float64)
    k = int(item["n_objects"])
    if isolated.ndim != 3 or isolated.shape[0] != k or isolated.shape[2] != 3:
        raise ValueError("isolated_xyz는 (K,M,3) 배열이어야 합니다.")
    if objects.shape != (len(xyz),) or old_matrices.shape != (k, 4, 4) or set(np.unique(objects)) != set(range(k)):
        raise ValueError("object_index/isolated_to_scene와 물체 수가 맞지 않습니다.")
    if len(item["object_ids"]) != k:
        raise ValueError("object_ids 길이가 물체 수와 다릅니다.")
    for index in range(k):
        mapped = apply_transform(isolated[index], old_matrices[index])
        if mapped.shape != xyz[objects == index].shape or not np.allclose(mapped, xyz[objects == index], atol=2e-5, rtol=2e-5):
            raise ValueError("isolated_to_scene와 원래 점 순서의 대응이 맞지 않습니다.")

    output = copy.deepcopy(item)
    output.setdefault("canonical_isolated_xyz", isolated.copy())
    local_matrices = np.tile(np.eye(4), (k, 1, 1))
    parameters = []
    reassemble = condition in ("object_scale", "object_rotate_z", "combined")
    if reassemble:
        lower, upper = map(float, object_scale_range)
        if not (0 < lower <= upper and np.isfinite([lower, upper]).all()):
            raise ValueError("object_scale_range는 유한한 양의 배율 범위여야 합니다.")
        if not object_angles or not np.isfinite(object_angles).all():
            raise ValueError("object_angles는 유한한 회전각을 포함해야 합니다.")
        for index, object_id in enumerate(item["object_ids"]):
            scale_rng = _object_rng(item, object_id, seed, "scale")
            angle_rng = _object_rng(item, object_id, seed, "rotation")
            scale = float(scale_rng.uniform(lower, upper)) if condition in ("object_scale", "combined") else 1.0
            angle = float(angle_rng.choice(object_angles)) if condition in ("object_rotate_z", "combined") else 0.0
            local_matrices[index, :3, :3] = scale * _rotation("z", angle)
            parameters.append({"object_id": str(object_id), "scale": scale, "rotation_z_degrees": angle})
        changed_isolated = np.stack([apply_transform(points, matrix) for points, matrix in zip(isolated, local_matrices)])
        layout = item["layout"]
        if layout not in ("apart", "touching"):
            raise ValueError("상대 물체 변환은 apart/touching 합성 배치를 지원합니다.")
        old_gaps = [float(xyz[objects == index, 0].min() - xyz[objects == index-1, 0].max()) for index in range(1, k)]
        if layout == "touching":
            gap = 0.0
        elif apart_gap is not None:
            gap = float(apart_gap)
        else:
            previous_gap = item.get("geometry_transform", {}).get("assembly_gap")
            gap = float(np.mean(old_gaps) if previous_gap is None else previous_gap)
        if not np.isfinite(gap) or gap < -2e-5:
            raise ValueError("apart 간격을 복원할 수 없습니다. apart_gap을 명시하세요.")
        gap = max(gap, 0.0)
        new_matrices = np.tile(np.eye(4), (k, 1, 1))
        placed = []
        for index, points in enumerate(changed_isolated):
            translation = np.zeros(3)
            if index:
                previous = placed[-1]
                translation = previous[np.argmax(previous[:, 0])] - points[np.argmin(points[:, 0])] + np.array([gap, 0, 0])
            placed.append(points + translation)
            new_matrices[index, :3, 3] = translation
        new_xyz = np.empty_like(xyz)
        for index, points in enumerate(placed):
            new_xyz[objects == index] = points
        center = new_xyz.mean(axis=0)
        new_xyz -= center
        new_matrices[:, :3, 3] -= center
        global_matrix = np.eye(4)
        if condition == "combined":
            new_xyz, global_matrix = transform_points(new_xyz, "rotate_z90_anisotropic_xz", return_transform=True)
            global_local = np.eye(4)
            global_local[:3, :3] = global_matrix[:3, :3]
            changed_isolated = np.stack([apply_transform(points, global_local) for points in changed_isolated])
            for index in range(k):
                new_matrices[index] = global_matrix @ new_matrices[index] @ np.linalg.inv(global_local)
                local_matrices[index] = global_local @ local_matrices[index]
    else:
        new_xyz, global_matrix = transform_points(xyz, condition, return_transform=True)
        local_matrices[:, :3, :3] = global_matrix[:3, :3]
        changed_isolated = np.stack([apply_transform(points, matrix) for points, matrix in zip(isolated, local_matrices)])
        new_matrices = np.stack([global_matrix @ old @ np.linalg.inv(local)
                                 for old, local in zip(old_matrices, local_matrices)])
        gap = None

    source_map = item.get("source_to_isolated")
    if source_map is None and "source_centers" in item and "source_scales" in item:
        source_map = np.tile(np.eye(4), (k, 1, 1))
        for index in range(k):
            scale = float(item["source_scales"][index])
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("source_scales는 양수여야 합니다.")
            source_map[index, :3, :3] /= scale
            source_map[index, :3, 3] = -np.asarray(item["source_centers"][index]) / scale
    if source_map is not None:
        output["source_to_isolated"] = np.stack([local @ old for local, old in zip(local_matrices, source_map)])
    output["xyz"] = new_xyz.astype(xyz.dtype, copy=False)
    output["isolated_xyz"] = changed_isolated.astype(isolated.dtype, copy=False)
    output["isolated_to_scene"] = new_matrices
    output["geometry_condition"] = condition
    metadata = dict(condition=condition, seed=int(seed), parameters=parameters,
                    global_matrix=global_matrix.tolist(), local_matrices=local_matrices.tolist(),
                    bounds_before=_bounds(xyz), bounds_after=_bounds(new_xyz),
                    assembly_gap=gap, uniform_bbox_control=condition.startswith("uniform_scale"),
                    instance_use="합성 변환·재배치 단계만 사용; 모델 입력 정답 instance 제공 없음",
                    annotation_policy="point 순서와 기존 기능 부위 라벨 유지; 물리적 사용 가능성 재평가 아님",
                    source_coordinate_policy="source_centers/scales는 원본 기록; 현재 단독 좌표의 역변환은 source_to_isolated 사용")
    if condition.startswith("pca_"):
        before = {"pca_canonical": "identity", "pca_rotate_z90": "rotate_z90",
                  "pca_rotate_x90": "rotate_x90", "pca_anisotropic_xz": "anisotropic_xz"}
        metadata["pca"] = pca_diagnostics(transform_points(xyz, before[condition]))
    output["geometry_transform"] = metadata
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:12]
    output["geometry_id"] = f"{item.get('scene_id', 'scene')}-geometry-{condition}-{digest}"
    for index in range(k):
        if not np.allclose(apply_transform(output["isolated_xyz"][index], new_matrices[index]),
                           output["xyz"][objects == index], atol=3e-5, rtol=3e-5):
            raise AssertionError("변환 후 단독–장면 point 대응 검증 실패")
    return output
