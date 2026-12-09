"""공식 LASO train에서 성능 보존용 replay subset을 결정적으로 선택한다.

공식 train용 Question1~14에서 문구를 고정해 text cache와 대응시킨다. 평가용
Question0과 겹치는 문구를 제외하며, 물체별 선택 상한과 class-affordance 층화를 적용한다.
GPU 실행과 추가 다운로드는 하지 않는다.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from espresso.data import LASO


def _normalize_question(text):
    return " ".join(text.casefold().split()) if isinstance(text, str) else ""


class LASOReplay(LASO):
    """LASO의 학습 문구 중 평가 문구와 중복되지 않는 첫 후보를 사용한다."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        eval_questions = {_normalize_question(row["Question0"]) for row in self.questions.values()}
        self.replay_questions = {}
        self.replay_question_fields = {}
        for key, row in self.questions.items():
            for index in range(1, 15):
                field = f"Question{index}"
                text = row[field]
                normalized = _normalize_question(text)
                if normalized and normalized not in eval_questions:
                    self.replay_questions[key] = text
                    self.replay_question_fields[key] = field
                    break

    def question(self, cls, aff):
        try:
            return self.replay_questions[(cls, aff)]
        except KeyError as exc:
            raise ValueError(f"평가 문구와 겹치지 않는 학습용 질문이 없습니다: {cls}/{aff}") from exc


def _split_shape_ids(data_root, split):
    with (Path(data_root) / f"anno_{split}.pkl").open("rb") as stream:
        annotations = pickle.load(stream)
    return {str(row["shape_id"]) for row in annotations}


def select_replay_data(data_root, limit=768, seed=20261202, max_per_object=1):
    """공식 train subset과 audit를 담은 LASOReplay 객체를 반환한다.

    dataset.replay_audit는 JSON으로 바로 저장할 수 있는 재현 메타데이터다.
    class-affordance별 순환 선택으로 작은 strata도 포함하며, 원본 train 빈도에
    비례하는 표본은 아니다. 기본 max_per_object=1은 물체 ID 중복을 금지한다.
    가능한 샘플이 limit보다 적으면 있는 만큼 반환하고 audit에 제한을 기록한다.
    """
    if not isinstance(limit, (int, np.integer)) or limit < 1:
        raise ValueError("limit은 양의 정수여야 합니다.")
    if not isinstance(max_per_object, (int, np.integer)) or max_per_object < 1:
        raise ValueError("max_per_object는 양의 정수여야 합니다.")
    data_root = Path(data_root).resolve()
    dataset = LASOReplay(str(data_root), split="train", setting="seen")
    original = dataset.anno
    train_ids = {str(row["shape_id"]) for row in original}
    val_ids = _split_shape_ids(data_root, "val")
    test_ids = _split_shape_ids(data_root, "test")
    overlap = {"train_val": sorted(train_ids & val_ids), "train_test": sorted(train_ids & test_ids)}
    if any(overlap.values()):
        raise ValueError("공식 train과 validation/test의 object ID가 겹칩니다. Replay 선택을 중단합니다.")

    unique_pairs = set()
    strata = defaultdict(list)
    duplicate_pairs = 0
    for source_index, row in enumerate(original):
        pair = (str(row["shape_id"]), row["class"], row["affordance"])
        if pair in unique_pairs:
            duplicate_pairs += 1
            continue
        unique_pairs.add(pair)
        strata[(row["class"], row["affordance"])].append(source_index)
    if not strata:
        raise ValueError("LASO train annotation이 비어 있습니다.")
    source_counts = {key: len(indices) for key, indices in strata.items()}
    generator = np.random.default_rng(seed)
    keys = sorted(strata)
    keys = [keys[int(index)] for index in generator.permutation(len(keys))]
    pools = {key: list(generator.permutation(strata[key]).astype(int)) for key in keys}
    selected = []
    object_uses = Counter()
    while len(selected) < limit:
        progress = False
        for key in keys:
            # 같은 stratum 안에서는 아직 선택하지 않은 물체를 우선한다.
            eligible = [index for index in pools[key]
                        if object_uses[str(original[index]["shape_id"])] < max_per_object]
            if not eligible:
                pools[key] = []
                continue
            minimum_use = min(object_uses[str(original[index]["shape_id"])] for index in eligible)
            chosen = next(index for index in eligible
                          if object_uses[str(original[index]["shape_id"])] == minimum_use)
            pools[key] = [index for index in eligible if index != chosen]
            selected.append(int(chosen))
            object_uses[str(original[chosen]["shape_id"])] += 1
            progress = True
            if len(selected) == limit:
                break
        if not progress:
            break

    dataset.set_anno([original[index] for index in selected])
    selected_counts = Counter((row["class"], row["affordance"]) for row in dataset.anno)
    selected_pairs = []
    for index in selected:
        row = original[index]
        key = (row["class"], row["affordance"])
        selected_pairs.append({"source_index": index, "shape_id": str(row["shape_id"]),
                               "class": key[0], "affordance": key[1], "text": dataset.question(*key),
                               "question_field": dataset.replay_question_fields[key]})
    selected_id_set = set(dataset.shape_ids)
    if not selected_id_set <= train_ids or any(object_uses[sid] > max_per_object for sid in selected_id_set):
        raise AssertionError("Replay 선택 불변조건이 깨졌습니다.")
    manifest = json.dumps(selected_pairs, sort_keys=True, separators=(",", ":"))
    dataset.replay_audit = {
        "source": "official LASO train / seen setting",
        "data_root": str(data_root), "source_annotations": len(original),
        "source_unique_objects": len(train_ids), "source_duplicate_pairs_removed": duplicate_pairs,
        "requested_limit": int(limit), "selected_pairs": len(dataset),
        "selected_unique_objects": len(dataset.shape_ids), "seed": int(seed),
        "max_per_object": int(max_per_object), "actual_max_per_object": max(object_uses.values()),
        "question": "Question1~14 중 Question0 평가 문구와 겹치지 않는 첫 번째 문구",
        "question_variation": False,
        "question_field_counts": dict(Counter(row["question_field"] for row in selected_pairs)),
        "sampling": "class-affordance round-robin; prefer unused objects; fixed local NumPy Generator",
        "distribution_note": "class-affordance 균형 subset이며 원본 annotation 빈도 비례 표본이 아님",
        "limit_reached": len(dataset) == limit,
        "selected_manifest_sha256": hashlib.sha256(manifest.encode()).hexdigest(),
        "split_overlap": {"selected_val": sorted(selected_id_set & val_ids),
                          "selected_test": sorted(selected_id_set & test_ids)},
        "strata": [{"class": cls, "affordance": aff, "source_count": source_counts[(cls, aff)],
                    "selected_count": selected_counts[(cls, aff)]} for cls, aff in sorted(strata)],
        "selection": selected_pairs,
    }
    return dataset
