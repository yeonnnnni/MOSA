"""공식 LASO train 전체를 원래 순서대로 사용하는 결정적 데이터 loader.

평가용 Question0과 정규화 후 같은 문구는 학습 후보에서 제외한다.
annotation을 줄이거나 재정렬하지 않으며, Question1~14의 허용 문구를
class-affordance별 순환으로 배정한다. GPU를 사용하지 않는다.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import pickle
import unicodedata

import numpy as np
import torch

from espresso.data import LASO, laso_is_heldout, pc_normalize


def normalize_question(value):
    """평가 문구 재사용 검사용: Unicode NFKC, casefold, 공백 정규화."""
    if not isinstance(value, str):
        return ""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _read_pickle(path):
    # 이 작업에서 이미 검증한 공식 LASO 배포본만 입력한다.
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha256(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


class FullLASOTrain(LASO):
    """전체 train annotation 및 기존 LASO cache API를 유지한다.

    ``texts[i]``는 ``self[i]['text']``와 같다. 데이터 seed가 같으면 표본의
    순서와 문구가 항상 같다. epoch마다 loader가 모든 index를 순회할지는
    학습 loop가 결정해야 하며, 이 클래스는 subset을 만들지 않는다.

    ``query_variants[(class, affordance)]``와 동일한 순서의
    ``query_variant_fields``가 각 문구의 Question1~14 출처를 제공한다.
    현재 고정 배정만 캐시할 때는 ``texts``, 허용 후보 전체를 캐시할 때는
    ``cache_texts``를 사용한다. ``question(cls, aff)``는 첫 번째 허용 문구를
    반환하는 호환용 함수이며 표본별 배정 문구를 대표하지 않는다.
    """

    def __init__(self, data_root, seed=20261202):
        self.data_root = Path(data_root).resolve()
        if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
            raise ValueError("seed는 정수여야 합니다.")
        self.seed = int(seed)
        self._annotation_locked = False
        super().__init__(str(self.data_root), split="train", setting="seen")
        # 이후 set_anno로 subset을 만드는 실수를 명시적으로 차단한다.
        self._annotation_locked = True
        self.source_annotation_count = len(self.anno)
        if not self.source_annotation_count:
            raise ValueError("공식 train annotation이 비어 있습니다.")
        object_items = [(str(key), np.asarray(value, dtype=np.float32)) for key, value in self.objects.items()]
        if len({key for key, _ in object_items}) != len(object_items):
            raise ValueError("문자열로 변환한 shape ID에 충돌이 있습니다.")
        self.objects = dict(object_items)
        self._validate_source()
        self._prepare_queries()
        self._assign_texts()
        self.audit = self._build_audit()
        self.full_laso_audit = self.audit

    def set_anno(self, anno):
        if getattr(self, "_annotation_locked", False):
            raise RuntimeError("FullLASOTrain은 전체 annotation을 고정합니다. subset/set_anno는 허용하지 않습니다.")
        return super().set_anno(anno)

    def _validate_source(self):
        object_classes = {}
        self._duplicate_rows = []
        seen_pairs = {}
        self._mask_summary = Counter()
        for sid in self.shape_ids:
            if sid not in self.objects:
                raise ValueError(f"shape 좌표 누락: {sid}")
            xyz = self.objects[sid]
            if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0 or not np.isfinite(xyz).all():
                raise ValueError(f"유효하지 않은 point cloud: {sid}, {xyz.shape}")
            centered = xyz - xyz.mean(axis=0)
            radius = np.sqrt((centered ** 2).sum(axis=1)).max()
            if not np.isfinite(radius) or radius <= 0:
                raise ValueError(f"정규화할 수 없는 point cloud: {sid}")
        for index, row in enumerate(self.anno):
            sid, cls, aff = str(row["shape_id"]), str(row["class"]), str(row["affordance"])
            if cls not in self.cls2idx or aff not in self.aff2idx:
                raise ValueError(f"원본 class/affordance를 임의 변경할 수 없습니다: {cls}/{aff}")
            if sid in object_classes and object_classes[sid] != cls:
                raise ValueError(f"한 shape ID에 다른 class가 주석되어 있습니다: {sid}")
            object_classes[sid] = cls
            mask = np.asarray(row["mask"], dtype=np.float32)
            if mask.shape != (len(self.objects[sid]),):
                raise ValueError(f"mask와 point cloud 크기가 다릅니다: index={index}")
            if not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
                raise ValueError(f"유효하지 않은 GT mask: index={index}")
            pair = (sid, cls, aff)
            if pair in seen_pairs:
                self._duplicate_rows.append({"first_index": seen_pairs[pair], "duplicate_index": index,
                                             "shape_id": sid, "class": cls, "affordance": aff})
            else:
                seen_pairs[pair] = index
            self._mask_summary["binary_empty_at_0_5"] += int(not (mask >= .5).any())
            self._mask_summary["all_positive_at_0_5"] += int((mask >= .5).all())
            self._mask_summary["exact_zero"] += int((mask == 0).all())
            self._mask_summary["soft_masks"] += int(((mask > 0) & (mask < 1)).any())
        # 중복 annotation도 원본 record이므로 삭제하지 않고 audit에 남긴다.

    def _prepare_queries(self):
        path = self.data_root / "Affordance-Question.csv"
        with path.open(newline="", encoding="utf-8-sig") as stream:
            question_rows = list(csv.DictReader(stream))
        keys = [(row["Object"], row["Affordance"]) for row in question_rows]
        duplicates = [key for key, count in Counter(keys).items() if count > 1]
        if duplicates:
            raise ValueError(f"질문 CSV의 중복 class-affordance key를 덮어쓸 수 없습니다: {duplicates}")
        required = {(str(row["class"]), str(row["affordance"])) for row in self.anno}
        table = dict(zip(keys, question_rows))
        if required - table.keys():
            raise ValueError(f"질문 CSV에 train 조합이 없습니다: {sorted(required - table.keys())}")
        self.eval_question_strings = set()
        for key, row in table.items():
            normalized = normalize_question(row.get("Question0"))
            if not normalized:
                raise ValueError(f"유효한 평가용 Question0이 없습니다: {key}")
            self.eval_question_strings.add(normalized)
        self.query_variants = {}
        self.query_variant_fields = {}
        self._rejected_query_fields = []
        self._duplicate_training_variants = []
        for key in sorted(required):
            texts, fields, normalized_first = [], [], {}
            for number in range(1, 15):
                field = f"Question{number}"
                text = table[key].get(field)
                normalized = normalize_question(text)
                reason = "blank_or_nonstring" if not normalized else (
                    "normalized_Question0_overlap" if normalized in self.eval_question_strings else None)
                if reason:
                    self._rejected_query_fields.append({"class": key[0], "affordance": key[1],
                                                        "field": field, "reason": reason})
                    continue
                if normalized in normalized_first:
                    self._duplicate_training_variants.append({"class": key[0], "affordance": key[1],
                        "first_field": normalized_first[normalized], "duplicate_field": field})
                else:
                    normalized_first[normalized] = field
                # CSV의 원문을 입력으로 유지한다. 공백 정규화는 leakage 검사에만 쓴다.
                texts.append(str(text))
                fields.append(field)
            if not texts:
                raise ValueError(f"평가 문구와 겹치지 않는 학습 질문이 없습니다: {key}")
            self.query_variants[key] = tuple(texts)
            self.query_variant_fields[key] = tuple(fields)
        # 이 중복 제거는 text cache의 key 공유일 뿐 annotation/후보를 삭제하지 않는다.
        self.cache_texts = sorted({text for texts in self.query_variants.values() for text in texts})

    def _assign_texts(self):
        permutations = {}
        for key, variants in self.query_variants.items():
            digest = hashlib.sha256(json.dumps([self.seed, *key], ensure_ascii=False).encode()).digest()
            local_seed = int.from_bytes(digest[:8], "little")
            permutations[key] = np.random.default_rng(local_seed).permutation(len(variants))
        occurrence = Counter()
        self.texts, self.question_fields, self.variant_indices = [], [], []
        self.sample_manifest = []
        for index, row in enumerate(self.anno):
            key = (str(row["class"]), str(row["affordance"]))
            permutation = permutations[key]
            variant_index = int(permutation[occurrence[key] % len(permutation)])
            occurrence[key] += 1
            text = self.query_variants[key][variant_index]
            field = self.query_variant_fields[key][variant_index]
            if field == "Question0" or normalize_question(text) in self.eval_question_strings:
                raise AssertionError("평가용 질문이 train 배정에 들어왔습니다.")
            self.texts.append(text)
            self.question_fields.append(field)
            self.variant_indices.append(variant_index)
            self.sample_manifest.append({"source_index": index, "shape_id": str(row["shape_id"]),
                                         "class": key[0], "affordance": key[1],
                                         "question_field": field, "text": text})

    def _build_audit(self):
        train_ids = set(self.shape_ids)
        split_overlap = {}
        split_counts = {"train": {"annotations": len(self.anno), "objects": len(train_ids)}}
        for split in ("val", "test"):
            rows = _read_pickle(self.data_root / f"anno_{split}.pkl")
            ids = {str(row["shape_id"]) for row in rows}
            split_counts[split] = {"annotations": len(rows), "objects": len(ids)}
            split_overlap[f"train_{split}"] = sorted(train_ids & ids)
        if any(split_overlap.values()):
            raise ValueError(f"공식 train과 평가 split의 shape ID가 겹칩니다: {split_overlap}")
        source_order = [(str(row["shape_id"]), str(row["class"]), str(row["affordance"])) for row in self.anno]
        assigned_norm = {normalize_question(text) for text in self.texts}
        allowed_norm = {normalize_question(text) for text in self.cache_texts}
        return {
            "source": "official LASO full train / seen setting", "data_root": str(self.data_root),
            "seed": self.seed, "annotations": len(self.anno), "source_annotations": self.source_annotation_count,
            "unique_objects": len(self.shape_ids), "subset": False, "annotation_order": "original pickle order",
            "duplicate_annotation_rows_preserved": len(self._duplicate_rows),
            "duplicate_annotation_rows": self._duplicate_rows,
            "split_counts": split_counts, "split_overlap": split_overlap,
            "question_assignment": "class-affordance별 seed 고정 permutation을 원본 record 순서로 순환; epoch마다 고정",
            "question_normalization": "Unicode NFKC + casefold + whitespace collapse; 원문 입력은 유지",
            "allowed_question_fields": [f"Question{i}" for i in range(1, 15)],
            "question_field_counts": dict(sorted(Counter(self.question_fields).items())),
            "class_affordance_counts": dict(sorted(Counter(f"{row['class']}/{row['affordance']}" for row in self.anno).items())),
            "query_variants_per_class_affordance": {f"{key[0]}/{key[1]}": len(value) for key, value in self.query_variants.items()},
            "n_unique_assigned_texts": len(set(self.texts)), "n_cache_texts": len(self.cache_texts),
            "assigned_normalized_Question0_overlap": sorted(assigned_norm & self.eval_question_strings),
            "allowed_normalized_Question0_overlap": sorted(allowed_norm & self.eval_question_strings),
            "rejected_query_fields": self._rejected_query_fields,
            "duplicate_training_variants_preserved": self._duplicate_training_variants,
            "mask_summary": dict(self._mask_summary), "mask_policy": "전체 annotation 유지; 이진 empty도 삭제하지 않음",
            "coordinate_normalization": "기존 LASO pc_normalize: point mean 중심, 최대 반경 1; float32",
            "source_order_sha256": _json_sha256(source_order),
            "sample_manifest_sha256": _json_sha256(self.sample_manifest),
            "source_files_sha256": {name: _file_sha256(self.data_root / name) for name in (
                "anno_train.pkl", "objects_train.pkl", "Affordance-Question.csv")},
            "cache_note": "shape_ids 순서로 feature cache 생성 후 shape_index로 접근; texts[i]와 sample text 동일",
            "epoch_note": "학습 loop에서 모든 index를 매 epoch 순회해야 전체 데이터 학습이 성립",
        }

    def shape_points(self, sid):
        points = pc_normalize(np.asarray(self.objects[str(sid)], dtype=np.float32))
        return torch.from_numpy(np.ascontiguousarray(points, dtype=np.float32))

    def question(self, cls, aff):
        """호환용 첫 학습 문구. 표본별 실제 문구는 texts[i] 또는 self[i] 사용."""
        return self.query_variants[(str(cls), str(aff))][0]

    def __getitem__(self, index):
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
            raise TypeError("표본 index는 정수여야 합니다.")
        index = int(index)
        if not 0 <= index < len(self.anno):
            raise IndexError(index)
        row = self.anno[index]
        sid, cls, aff = str(row["shape_id"]), str(row["class"]), str(row["affordance"])
        return {"xyz": self.shape_points(sid),
                "heatmap": torch.from_numpy(np.asarray(row["mask"], dtype=np.float32).copy()),
                "text": self.texts[index], "cls": self.cls2idx[cls], "aff": self.aff2idx[aff],
                "heldout": laso_is_heldout(cls, aff), "shape_id": row["shape_id"],
                "shape_idx": self.shape_index[sid], "source_index": index,
                "class_name": row["class"], "affordance_name": row["affordance"],
                "question_field": self.question_fields[index], "query_variant_index": self.variant_indices[index]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1] / "data/LASO_dataset")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--audit-out", type=Path)
    parser.add_argument("--manifest-out", type=Path)
    args = parser.parse_args()
    dataset = FullLASOTrain(args.data_root, args.seed)
    for path, value in ((args.audit_out, dataset.audit), (args.manifest_out, dataset.sample_manifest)):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: dataset.audit[key] for key in (
        "annotations", "unique_objects", "subset", "question_field_counts", "n_unique_assigned_texts",
        "n_cache_texts", "assigned_normalized_Question0_overlap", "split_overlap")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
