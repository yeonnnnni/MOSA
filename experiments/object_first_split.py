"""LASO 합성 장면에서 물체별 연결을 학습하고 검증으로 확정한 분할을 저장한다."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import torch


@dataclass(frozen=True)
class Partition:
    join: float
    exclude: float = 0.0
    min_points: int = 16


PARTITIONS = (
    Partition(.45), Partition(.65), Partition(.8), Partition(.9), Partition(.97),
    Partition(.55, .003), Partition(.7, .015), Partition(.82, .035),
)


def read_cache(directory, split):
    return torch.load(directory / f"{split}_clean.pt", map_location="cpu", mmap=True, weights_only=False)


def normalize(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-8)


def averaged_features(features, neighbors):
    average = np.zeros_like(features)
    for indices in neighbors.T:
        average += features[indices]
    average /= neighbors.shape[1]
    concentration = np.linalg.norm(average, axis=1)
    return normalize(average), concentration


def paired_dot(values, left, right):
    out = np.empty(len(left), dtype=np.float32)
    for start in range(0, len(left), 4096):
        part = slice(start, start + 4096)
        out[part] = np.einsum("ij,ij->i", values[left[part]], values[right[part]])
    return out


def edge_data(xyz, features):
    """현재 장면의 좌표와 특징으로 점 이웃과 대칭적인 연결 특징을 계산한다."""
    xyz = np.asarray(xyz, dtype=np.float32)
    features = normalize(np.asarray(features, dtype=np.float32))
    n = len(xyz)
    if n < 3:
        raise ValueError("물체 분할에는 최소 세 개의 점이 필요합니다.")
    distances, candidates = cKDTree(xyz).query(xyz, k=min(25, n))
    # 정확히 같은 좌표를 가진 점이 있어도 자기 자신만 명시적으로 제외한다.
    order = np.argsort(candidates == np.arange(n)[:, None], axis=1, kind="stable")[:, :-1]
    neighbors = np.take_along_axis(candidates, order, axis=1)
    radii = np.take_along_axis(distances, order, axis=1)
    near = min(6, neighbors.shape[1])
    far = min(18, neighbors.shape[1])
    tail = min(24, neighbors.shape[1])
    spacing = max(np.median(radii[:, near - 1]), 1e-8)
    directed_left = np.repeat(np.arange(n), far)
    directed_right = neighbors[:, :far].reshape(-1)
    keys = np.minimum(directed_left, directed_right) * n + np.maximum(directed_left, directed_right)
    keys, degrees = np.unique(keys, return_counts=True)
    left, right = keys // n, keys % n

    delta = xyz[right] - xyz[left]
    length = np.linalg.norm(delta, axis=1)
    short_mean, short_concentration = averaged_features(features, neighbors[:, :near])
    broad_mean, broad_concentration = averaged_features(features, neighbors[:, :tail])
    offsets = xyz[neighbors[:, :far]] - xyz[:, None, :]
    offsets -= offsets.mean(axis=1, keepdims=True)
    values, vectors = np.linalg.eigh(np.einsum("nki,nkj->nij", offsets, offsets))
    normals = vectors[:, :, 0]
    roughness = values[:, 0] / np.maximum(values.sum(axis=1), 1e-10)
    chord = delta / np.maximum(length[:, None], 1e-8)
    left_angle = np.abs(np.einsum("ij,ij->i", chord, normals[left]))
    right_angle = np.abs(np.einsum("ij,ij->i", chord, normals[right]))

    columns = [
        length / spacing,
        length < 1e-5 * spacing,
        degrees,
        paired_dot(features, left, right),
        paired_dot(short_mean, left, right),
        paired_dot(broad_mean, left, right),
        np.abs(np.einsum("ij,ij->i", normals[left], normals[right])),
        np.minimum(left_angle, right_angle),
        np.maximum(left_angle, right_angle),
    ]
    for idx in (near - 1, far - 1):
        a = radii[left, idx]
        b = radii[right, idx]
        columns.extend((
            length / np.maximum(np.minimum(a, b), .005 * spacing),
            length / np.maximum(np.maximum(a, b), .005 * spacing),
        ))
    for points in (short_concentration, broad_concentration, roughness):
        columns.extend((np.minimum(points[left], points[right]), np.maximum(points[left], points[right])))
    return left, right, np.column_stack(columns).astype(np.float32)


def scene_edges(cache, scene):
    return edge_data(cache["xyz"][scene].numpy(), cache["features"][scene].numpy())


def train_edges(cache, scene_count, seed):
    rng = np.random.default_rng(seed)
    by_family = {}
    for index, item in enumerate(cache["items"]):
        by_family.setdefault(item["family_id"], []).append(index)
    # 분리·접촉 및 물체 수 조건이 포함된 같은 장면 계열을 함께 추출한다.
    families = list(by_family.values())
    rng.shuffle(families)
    scenes = [i for family in families for i in family][:scene_count]
    parts, labels = [], []
    for position, index in enumerate(scenes, start=1):
        left, right, features = scene_edges(cache, index)
        objects = cache["items"][index]["object_index"]
        same = objects[left] == objects[right]
        selected = np.concatenate([
            rng.choice(group, min(limit, len(group)), replace=False)
            for group, limit in ((np.flatnonzero(same), 320), (np.flatnonzero(~same), 192))
        ])
        parts.append(features[selected])
        labels.append(same[selected])
        if position % 128 == 0:
            print(f"연결 특징 계산 {position}/{len(scenes)}", flush=True)
    x, y = np.concatenate(parts), np.concatenate(labels)
    model = HistGradientBoostingClassifier(
        max_iter=100, max_leaf_nodes=35, min_samples_leaf=45, l2_regularization=.7,
        class_weight="balanced", random_state=seed, early_stopping=False,
    ).fit(x, y)
    return model, {"scenes": len(scenes), "same_edges": int(y.sum()), "different_edges": int((~y).sum())}


def signed_components(n, left, right, probabilities, partition):
    positive = probabilities >= partition.join
    negative = probabilities <= partition.exclude
    selected = np.flatnonzero(positive | negative)
    strength = np.where(positive, probabilities, 1 - probabilities)
    order = selected[np.argsort(-strength[selected], kind="stable")]
    parents = list(range(n))
    sizes = [1] * n
    blocked = [set() for _ in range(n)]

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for index in order:
        a, b = root(int(left[index])), root(int(right[index]))
        if a == b:
            continue
        if negative[index]:
            blocked[a].add(b)
            blocked[b].add(a)
            continue
        if b in blocked[a]:
            continue
        if sizes[a] < sizes[b]:
            a, b = b, a
        parents[b] = a
        sizes[a] += sizes[b]
        for neighbor in blocked[b]:
            blocked[neighbor].discard(b)
            blocked[neighbor].add(a)
        blocked[a].update(blocked[b])
        blocked[b].clear()
    return np.fromiter((root(i) for i in range(n)), dtype=np.int32, count=n)


def partition_edges(n, left, right, probabilities, partition):
    if partition.exclude:
        labels = signed_components(n, left, right, probabilities, partition)
    else:
        positive = probabilities >= partition.join
        edges = coo_matrix(
            (np.ones(positive.sum(), dtype=bool), (left[positive], right[positive])),
            shape=(n, n),
        ).tocsr()
        _, labels = connected_components(edges, directed=False)
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    mapping = np.full(len(counts), -1, dtype=np.int16)
    keep = counts >= partition.min_points
    mapping[keep] = np.arange(keep.sum())
    return mapping[inverse]


def scene_scores(labels, objects):
    true = np.unique(objects, return_inverse=True)[1]
    n_true = true.max() + 1
    valid = labels >= 0
    n_pred = labels.max() + 1
    matched = 0
    if n_pred:
        intersections = np.bincount(
            n_pred * true[valid] + labels[valid], minlength=n_true * n_pred,
        ).reshape(n_true, n_pred)
        union = np.bincount(true)[:, None] + np.bincount(labels[valid])[None, :] - intersections
        iou = intersections / union
        rows, columns = linear_sum_assignment(iou, maximize=True)
        matched = int((iou[rows, columns] >= .5).sum())
    return {
        "f1": 2 * matched / (n_true + n_pred),
        "recall": matched / n_true,
        "exact_scenes": float(matched == n_true == n_pred),
        "assigned_points": float(valid.mean()),
        "predicted_objects": int(n_pred),
    }


def group_scores(rows):
    out = {}
    for name, keep in (
        ("all", lambda _: True),
        ("apart", lambda item: item["layout"] == "apart"),
        ("touching", lambda item: item["layout"] == "touching"),
        ("2_objects", lambda item: item["n_objects"] == 2),
        ("4_objects", lambda item: item["n_objects"] == 4),
    ):
        selected = [scores for item, scores in rows if keep(item)]
        out[name] = {"scenes": len(selected)}
        if selected:
            out[name].update({k: float(np.mean([s[k] for s in selected])) for k in selected[0]})
    return out


def infer(cache, model, configs, split):
    predictions = [[] for _ in configs]
    scores = [[] for _ in configs]
    for index, item in enumerate(cache["items"]):
        left, right, features = scene_edges(cache, index)
        probabilities = model.predict_proba(features)[:, 1]
        n = cache["xyz"].shape[1]
        for i, config in enumerate(configs):
            labels = partition_edges(n, left, right, probabilities, config)
            predictions[i].append(labels)
            scores[i].append((item, scene_scores(labels, item["object_index"])))
        if (index + 1) % 64 == 0:
            print(f"{split} 분할 {index + 1}/{len(cache['items'])}", flush=True)
    return [np.stack(rows) for rows in predictions], [group_scores(rows) for rows in scores]


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def write_array(path, value):
    temporary = path.with_suffix(".partial.npy")
    np.save(temporary, value)
    temporary.replace(path)


def transfer_split(cache, model_path, output):
    """저장한 모델과 분할 규칙을 그대로 사용해 대상 test 장면을 분할한다."""
    xyz_shape = tuple(cache["xyz"].shape)
    if len(xyz_shape) != 3 or xyz_shape[2] != 3:
        raise ValueError("대상 장면 xyz의 형식은 (장면, 점, 3)이어야 합니다.")
    if tuple(cache["features"].shape) != (*xyz_shape[:2], 448) or len(cache["items"]) != xyz_shape[0]:
        raise ValueError("대상 장면 좌표·PartField 특징·메타데이터의 크기가 일치하지 않습니다.")
    scene_ids = [item["scene_id"] for item in cache["items"]]
    if not scene_ids or len(set(scene_ids)) != len(scene_ids):
        raise ValueError("대상 장면 ID는 비어 있지 않고 고유해야 합니다.")
    artifact = joblib.load(model_path)
    config = Partition(**artifact["partition"])
    (labels,), (metrics,) = infer(cache, artifact["model"], [config], "test")
    rows = [
        {"row": row, "scene_id": item["scene_id"], "layout": item["layout"],
         "n_objects": int(item["n_objects"]), **scene_scores(labels[row], item["object_index"])}
        for row, item in enumerate(cache["items"])
    ]
    data = {
        "mode": "frozen_transfer",
        "source_model": str(model_path.resolve()),
        "source_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "params": asdict(config),
        "target_training": False,
        "match_rule": "정답·예측 객체 간 IoU 합 최대 일대일 대응 후 IoU 0.5 이상을 일치로 계산",
        "test": metrics,
        "test_scene_ids": scene_ids,
        "test_per_scene": rows,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_array(output / "split_test.npy", labels)
    write_json(output / "split_metrics.json", data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/architecture_overnight/cache"))
    parser.add_argument("--out", type=Path, default=Path("runs/object_first_laso"))
    parser.add_argument("--train-scenes", type=int, default=512)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frozen-model", type=Path, help="저장된 분리기를 대상 test 캐시에 그대로 적용")
    args = parser.parse_args()
    if args.train_scenes < 4 or args.train_scenes % 4 or args.threads < 1:
        parser.error("--train-scenes는 4의 배수, --threads는 양수여야 합니다.")
    if args.frozen_model:
        if args.out.resolve() == args.frozen_model.resolve().parent:
            parser.error("고정 분리기 결과는 원본 모델 폴더와 다른 --out에 저장하세요.")
        with threadpool_limits(limits=args.threads):
            data = transfer_split(read_cache(args.cache, "test"), args.frozen_model, args.out)
        print(f"고정 모델 분할 저장 · {data['test']}", flush=True)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with threadpool_limits(limits=args.threads):
        train = read_cache(args.cache, "train")
        model, train_summary = train_edges(train, args.train_scenes, args.seed)
        del train
        print(f"연결 모델 학습 완료 {train_summary} · {time.monotonic() - start:.1f}초", flush=True)
        val = read_cache(args.cache, "val")
        predictions, validation_scores = infer(val, model, PARTITIONS, "validation")
        selected = max(
            range(len(PARTITIONS)),
            key=lambda i: (validation_scores[i]["all"]["f1"], validation_scores[i]["touching"]["f1"]),
        )
        config = PARTITIONS[selected]
        data = {
            "seed": args.seed,
            "train": train_summary,
            "selection": "validation 장면 평균 객체 F1 최대, 동률이면 접촉 장면 F1 최대",
            "match_rule": "정답·예측 객체 간 IoU 합 최대 일대일 대응 후 IoU 0.5 이상을 일치로 계산",
            "params": asdict(config),
            "validation": validation_scores[selected],
            "validation_sweep": [
                {"params": asdict(params), "scores": summary}
                for params, summary in zip(PARTITIONS, validation_scores)
            ],
            "val_scene_ids": [item["scene_id"] for item in val["items"]],
        }
        write_array(args.out / "split_val.npy", predictions[selected])
        model_path = args.out / "split_model.joblib"
        staged_model = model_path.with_suffix(".partial")
        joblib.dump({"model": model, "partition": asdict(config)}, staged_model)
        staged_model.replace(model_path)
        write_json(args.out / "split_metrics.json", data)
        print(f"검증 설정 확정 {asdict(config)} · {data['validation']}", flush=True)

        test = read_cache(args.cache, "test")
        test_predictions, test_scores = infer(test, model, [config], "test")
        write_array(args.out / "split_test.npy", test_predictions[0])
        data.update(test=test_scores[0], test_scene_ids=[item["scene_id"] for item in test["items"]])
        write_json(args.out / "split_metrics.json", data)
        print(f"모든 분할 저장 · {data['test']} · {time.monotonic() - start:.1f}초", flush=True)


if __name__ == "__main__":
    main()

