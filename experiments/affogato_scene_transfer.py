"""공개 Affogato에서 재구현의 사전학습 holdout으로 합성 평가 장면을 구성한다."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
import pickle
import re
import tarfile
import zlib

import numpy as np
import torch

from espresso.data import affogato_split
from .scene_data import DEFAULT_CONDITIONS, _seed


DATASET_REVISION = "5f0a42e"
UPSTREAM_CODE_REVISION = "b33d608d10e1619984cfc90d7b66fb218f9b56bb"
CHECKPOINT_REVISION = "7dcbbb1af72a59f0b939e175627a98f5f5bad148"

# 원문 질문과 해당 물체를 보고 실제 사용 동작과 대응하는 열을 정했다.
# 모델 예측과 가깝거나 먼 사례를 기준으로 선택하지 않았다.
REVIEWED_TARGETS = (
    ("0148e4be70934f47931055925051e0da", "Frozen Yogurt Cup", 2),
    ("37f2819e82cf4cf18421a5021674cb40", "Side Table", 0),
    ("d913e62b9e6f41b6a4743c447f1570b6", "Chair", 0),
    ("3e497c38e19148779ad39deef0e0bc2f", "Microphone Stand", 0),
    ("3eaab710648f46f1ac0c94c2642856e8", "Teapot", 1),
    ("81225ea011b84628a793bee9baf5489d", "Toilet", 1),
    ("f3add20f119b4a8a99d7e685d3a94d5f", "Padlock", 0),
    ("049375601fd741ec9a3394cc7f2e4554", "Gaming Console", 3),
    ("2ed2c5af5c1841a99fa156dafc2632d7", "Flashlight", 1),
    ("d46359fa670b43d98e1d0ecb893736e0", "Lamp", 1),
    ("4d9c5404247f4c16a02807c8ce101fcc", "Bicycle", 1),
    ("a3e556ae5c0841068462edd2ea3bd347", "Basket", 1),
    ("cfb657ea28fa46a5aa629bc1f5d80e6e", "Plate", 1),
    ("e2d9643b005d4aa3944b8d37ba807bd4", "Pot", 2),
    ("4be61c47948e4487a19b4d8b45f66f27", "Bowl", 2),
    ("420fb4341f6847ee9a81de652957ba7a", "Model Train (Diesel Locomotive)", 3),
)

# distractor는 범주명이 명확한 공개 자산만 사용한다.
DISTRACTOR_CLASSES = {
    "airplane", "basket", "bicycle", "birdhouse", "bottle", "bowl", "camera", "car",
    "chair", "clock", "cup", "drawer", "egg", "fan", "flashlight", "flower pot",
    "frozen yogurt cup", "gaming console", "glass", "headphones", "helmet", "lamp",
    "laptop", "microphone stand", "model train (diesel locomotive)", "mug", "padlock",
    "paper airplane", "plate", "pot", "ring", "rock", "side table", "sofa", "table",
    "teapot", "toilet", "walking stick", "watering can", "wheel",
}

# 동의어나 상하위 범주로 원문 질의의 대상이 될 수 있는 쌍을 배제한다.
RELATED_CATEGORIES = (
    {"bottle", "cup", "frozen yogurt cup", "glass", "mug"},
    {"bowl", "plate", "pot", "flower pot", "teapot", "watering can"},
    {"chair", "sofa"},
    {"lamp", "flashlight"},
    {"airplane", "paper airplane"},
)


@dataclass(frozen=True)
class AffogatoObject:
    object_id: str
    asset_file: str
    category: str
    queries: tuple[str, ...]
    points: np.ndarray
    heatmaps: np.ndarray


def read_holdout(archives: list[Path]) -> dict[str, AffogatoObject]:
    """공개 tar에서 필요한 정규 파일만 읽고 전체 자료를 풀어 쓰지 않는다."""
    entries: dict[str, dict] = {}
    for path in archives:
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                match = re.fullmatch(r"([0-9a-f]{32})/(xyzc\.npy|queries\.json)", member.name)
                if not member.isfile() or match is None:
                    continue
                object_id, filename = match.groups()
                if affogato_split(object_id) != "val":
                    continue
                record = entries.setdefault(object_id, {"asset_file": path.name})
                if filename in record or record["asset_file"] != path.name:
                    raise ValueError(f"중복된 Affogato 파일: {object_id}/{filename}")
                with archive.extractfile(member) as source:
                    if filename == "xyzc.npy":
                        record[filename] = np.load(BytesIO(source.read()), allow_pickle=False)
                    else:
                        record[filename] = json.load(source)
    objects = {}
    for object_id, row in sorted(entries.items()):
        raw = row["xyzc.npy"]
        meta = row["queries.json"][0]
        queries = tuple(meta["queries"])
        if raw.ndim != 2 or raw.shape[1] != 8 or raw.shape[0] < 1024 or len(queries) != 5:
            raise ValueError(f"Affogato 좌표·질문 shape 불일치: {object_id}")
        if not np.isfinite(raw).all() or not all(isinstance(query, str) and query.strip() for query in queries):
            raise ValueError(f"유효하지 않은 Affogato asset: {object_id}")
        objects[object_id] = AffogatoObject(
            object_id, row["asset_file"], meta["class_name"], queries,
            raw[:, :3].astype(np.float32), np.clip(raw[:, 3:], 0, 1).astype(np.float32),
        )
    return objects


def compatible_categories(first: str, second: str) -> bool:
    left, right = first.casefold(), second.casefold()
    if set(left.split()) & set(right.split()):
        return False
    return not any({left, right} <= related for related in RELATED_CATEGORIES)


def sampled_indices(obj: AffogatoObject, seed: int, family: int, query_index: int | None) -> np.ndarray:
    rng = np.random.default_rng(_seed(seed, family, obj.object_id, "sampling"))
    for _ in range(16):
        indices = rng.choice(len(obj.points), 1024, replace=False)
        if query_index is None or (obj.heatmaps[indices[:512], query_index] >= 0.5).sum() >= 3:
            return indices
    raise ValueError(f"512점 표본에 정답점 3개를 확보할 수 없습니다: {obj.object_id}")


def make_scene(family: int, objects: list[AffogatoObject], indices: list[np.ndarray],
               query_index: int, count: int, layout: str, seed: int) -> dict:
    order = np.random.default_rng(_seed(seed, family, count, "layout-order")).permutation(count)
    points_per_object = 2048 // count
    isolated, masks, sampled, centers, scales = [], [], [], [], []
    for position in order:
        obj = objects[position]
        point_idx = indices[position][:points_per_object]
        center = obj.points.mean(axis=0)
        scale = np.linalg.norm(obj.points - center, axis=1).max()
        isolated.append((obj.points[point_idx] - center) / scale)
        mask = obj.heatmaps[point_idx, query_index] if position == 0 else np.zeros(points_per_object, np.float32)
        masks.append(mask)
        sampled.append(point_idx)
        centers.append(center)
        scales.append(scale)
    parts, translations = [], []
    gap = np.array([0.75 if layout == "apart" else 0, 0, 0], dtype=np.float32)
    for cloud in isolated:
        translation = np.zeros(3, dtype=np.float32)
        if parts:
            previous = parts[-1]
            translation = previous[np.argmax(previous[:, 0])] - cloud[np.argmin(cloud[:, 0])] + gap
        parts.append(cloud + translation)
        translations.append(translation)
    xyz = np.concatenate(parts)
    center = xyz.mean(axis=0)
    xyz -= center
    transforms = np.tile(np.eye(4, dtype=np.float32), (count, 1, 1))
    transforms[:, :3, 3] = np.asarray(translations) - center
    target_objects = order == 0
    object_index = np.repeat(np.arange(count, dtype=np.int64), points_per_object)
    heatmap = np.concatenate(masks)
    target = objects[0]
    original_query = target.queries[query_index]
    category = target.category
    return dict(
        scene_id=f"affogato-transfer-{family:03d}-k{count}-{layout}",
        family_id=f"affogato-transfer-{family:03d}", n_objects=count, layout=layout,
        target_mode="single", xyz=xyz, heatmap=heatmap, object_index=object_index,
        target_objects=target_objects, target_mask=target_objects[object_index],
        original_point_index=np.concatenate(sampled), isolated_xyz=np.stack(isolated),
        isolated_heatmap=np.stack(masks), isolated_to_scene=transforms,
        source_centers=np.stack(centers), source_scales=np.asarray(scales),
        object_ids=[objects[pos].object_id for pos in order],
        object_classes=[objects[pos].category for pos in order],
        object_asset_files=[objects[pos].asset_file for pos in order],
        target_class=category, target_id=target.object_id, original_query=original_query,
        original_query_index=query_index, text=f"For the {category.lower()}: {original_query}",
        query_source="affogato_original_with_class_prefix",
        negative_policy="class_constraint", sampled_positive_points=int((heatmap >= 0.5).sum()),
    )


def build_scenes(objects: dict[str, AffogatoObject], seed: int) -> list[dict]:
    pool = [obj for obj in objects.values() if obj.category.casefold() in DISTRACTOR_CLASSES]
    uses: Counter[str] = Counter()
    scenes = []
    for family, (target_id, category, query_index) in enumerate(REVIEWED_TARGETS):
        target = objects[target_id]
        if target.category != category:
            raise ValueError(f"확인한 Affogato 범주와 다릅니다: {target_id}")
        rng = np.random.default_rng(_seed(seed, family, "objects"))
        ordered = sorted(rng.permutation(pool), key=lambda obj: uses[obj.object_id])
        selected = [target]
        for candidate in ordered:
            if all(compatible_categories(candidate.category, obj.category) for obj in selected):
                selected.append(candidate)
                uses[candidate.object_id] += 1
                if len(selected) == 4:
                    break
        if len(selected) != 4:
            raise ValueError(f"서로 다른 범주의 물체 네 개를 확보할 수 없습니다: {target_id}")
        indices = [sampled_indices(obj, seed, family, query_index if j == 0 else None)
                   for j, obj in enumerate(selected)]
        scenes.extend(make_scene(family, selected, indices, query_index, count, layout, seed)
                      for count, layout in DEFAULT_CONDITIONS)
    return scenes


def verify(items: list[dict], objects: dict[str, AffogatoObject]) -> None:
    for item in items:
        assert 3 <= item["sampled_positive_points"] < 2048
        assert np.all(item["heatmap"][~item["target_mask"]] == 0)
        for i, object_id in enumerate(item["object_ids"]):
            mask = item["object_index"] == i
            source = objects[object_id]
            idx = item["original_point_index"][mask]
            assert len(idx) == len(np.unique(idx))
            normalized = (source.points[idx] - item["source_centers"][i]) / item["source_scales"][i]
            assert np.allclose(normalized + item["isolated_to_scene"][i, :3, 3], item["xyz"][mask], atol=1e-6)
            if item["target_objects"][i]:
                expected = source.heatmaps[idx, item["original_query_index"]]
                assert np.array_equal(item["heatmap"][mask], expected)
        assert all(affogato_split(sid) == "val" for sid in item["object_ids"])
    for first, second in zip(items[::2], items[1::2], strict=True):
        assert (first["layout"], second["layout"]) == ("apart", "touching")
        for field in ("family_id", "n_objects", "object_ids", "text"):
            assert first[field] == second[field]
        for field in ("original_point_index", "heatmap", "target_mask"):
            assert np.array_equal(first[field], second[field])


def write_results(items: list[dict], objects: dict[str, AffogatoObject], archives: list[Path],
                  laso_root: Path, output: Path, seed: int) -> None:
    selected_ids = sorted({sid for item in items for sid in item["object_ids"]})
    overlap = {}
    for split in ("train", "val", "test"):
        # 프로젝트에서 사용하는 공식 LASO annotation만 읽는다.
        with (laso_root / f"anno_{split}.pkl").open("rb") as source:
            laso_ids = {str(row["shape_id"]) for row in pickle.load(source)}
        overlap[split] = sorted(set(selected_ids) & laso_ids)
    assert not any(overlap.values()), "Affogato/LASO 간 동일 원본 ID가 있습니다."
    source_archives = []
    for archive in archives:
        with archive.open("rb") as file:
            sha = file_digest(file, "sha256").hexdigest()
        source_archives.append({
            "name": archive.name, "sha256": sha,
            "url": f"https://huggingface.co/datasets/project-affogato/affogato/resolve/{DATASET_REVISION}/{archive.name}",
        })
    metadata = dict(
        name="Affogato 사전학습 holdout 합성 장면 pilot", seed=seed, n_scenes=len(items),
        n_families=len({item["family_id"] for item in items}), n_points_per_scene=2048,
        sources=source_archives, source_holdout_candidate_objects=len(objects),
        n_unique_source_objects=len(selected_ids), n_unique_targets=len({i["target_id"] for i in items}),
        laso_id_overlap=overlap, upstream_code_revision=UPSTREAM_CODE_REVISION,
        baseline_checkpoint_revision=CHECKPOINT_REVISION,
        baseline_checkpoint="espresso3d_laso_seen_best.safetensors",
        pretrain_holdout_rule="공개 재구현의 affogato_split과 동일한 CRC32(object_id) % 1000 < 7",
        exposure_scope="공개 재구현의 Affogato 라벨 사전학습 ID holdout. PartField 등 기반 모델 사전학습과 기하 중복은 확인하지 않음",
        benchmark_scope="공개 shard 일부를 재구현의 holdout 규칙으로 골라 합성한 진단. 논문 human-verified test 목록과 연결되지 않음",
        query_scope="Affogato 원본 질문 원문에 대상 범주 한정 앞부분만 추가. 질문에 명시된 범주와 다른 물체만 distractor",
        gt_scope="대상 GT는 공개 Affogato 자동 생성 soft heatmap. 다른 범주 점의 0은 이 장면 질문의 지정 대상 기준",
        pose_scope="물체별 중심·반경 정규화 후 접촉/분리 평행 이동. 각 쌍에 동일 샘플과 질문",
        objects=[
            dict(id=sid, category=objects[sid].category, source=objects[sid].asset_file,
                 crc32_mod1000=zlib.crc32(sid.encode()) % 1000,
                 role="target" if any(sid == i["target_id"] for i in items) else "distractor")
            for sid in selected_ids
        ],
        scenes=[
            {key: item[key] for key in (
                "scene_id", "family_id", "n_objects", "layout", "object_ids", "object_classes",
                "target_id", "target_class", "original_query_index", "original_query",
                "text", "sampled_positive_points",
            )}
            for item in items
        ],
    )
    cache = dict(xyz=torch.from_numpy(np.stack([item["xyz"] for item in items])),
                 gt=torch.from_numpy(np.stack([item["heatmap"] for item in items])),
                 target_mask=torch.from_numpy(np.stack([item["target_mask"] for item in items])),
                 texts=[item["text"] for item in items], items=items)
    output.mkdir(parents=True, exist_ok=True)
    manifest_temp = output / ".scene_manifest.json.partial"
    cache_temp = output / ".scene_input.pt.partial"
    manifest_temp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    torch.save(cache, cache_temp)
    manifest_temp.replace(output / "scene_manifest.json")
    cache_temp.replace(output / "scene_input.pt")
    print(f"{len(items)}개 장면, 대상 {metadata['n_unique_targets']}개, 원본 {len(selected_ids)}개")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, action="append", type=Path)
    parser.add_argument("--laso-root", default=Path("data/LASO_dataset"), type=Path)
    parser.add_argument("--output", default=Path("runs/object_first_affogato"), type=Path)
    parser.add_argument("--seed", default=20261206, type=int)
    args = parser.parse_args()
    objects = read_holdout(args.archive)
    items = build_scenes(objects, args.seed)
    verify(items, objects)
    write_results(items, objects, args.archive, args.laso_root, args.output, args.seed)


if __name__ == "__main__":
    main()
