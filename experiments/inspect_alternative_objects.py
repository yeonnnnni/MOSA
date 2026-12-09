"""완료된 후속 실험의 물체별 평가와 고정 예시 그림을 CPU로 생성한다.

방법과 그림용 seed는 잠긴 validation 선택으로만 고른다. 새 test 점수는
선택에 사용하지 않는다. 추가 지표는 탐색적 분석이며 주 평가 지표와 구분한다.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from .plot_scene_results import save_qualitative
from .scene_metrics import json_safe

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("object_auc", "object_positive_recall", "multi_target_all_have_gt_hit")


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def seed_path(run, method, seed):
    return run / (method if seed is None else f"{method}_seed{seed}") / "test_predictions.npy"


def choose_plot_candidates(locked):
    """Test 배열을 읽기 전에 validation으로 방법과 seed를 확정한다."""
    priority = locked.get("validation_priority", [])
    unified = next((entry[0] for entry in priority if entry[0] != "scene_residual"), None)

    def pick_seed(method):
        candidates = [r for r in locked["rows"] if r["method"] == method and r.get("validation_eligible", False)]
        if not candidates:
            return None
        chosen = max(candidates, key=lambda r: (r["scene"]["scene_aiou"], -int(r["seed"])))
        return dict(method=method, seed=int(chosen["seed"]),
                    validation_scene_aiou=chosen["scene"]["scene_aiou"], validation_eligible=True)

    return {
        "unified": pick_seed(unified) if unified is not None else None,
        "scene_residual": pick_seed("scene_residual"),
        "rule": "잠긴 validation_priority의 첫 통합 방법; 해당 방법 내 validation scene aIoU가 가장 큰 seed",
        "no_candidate_policy": "validation 보존 기준을 만족한 후보가 없으면 해당 그림 패널을 생략",
        "tie_break": "동점이면 작은 seed 번호",
    }


def inspect_prediction(items, predictions, method, seed, threshold=0.5):
    """각 target의 AUC/양성점 recall과 multi-target 장면의 약한 hit 사건."""
    if len(items) != len(predictions):
        raise ValueError("예측과 장면 수가 다릅니다.")
    object_rows, multi_rows = [], []
    for scene_index, item in enumerate(items):
        pred = np.asarray(predictions[scene_index], dtype=np.float64)
        gt = numpy(item["heatmap"])
        membership = numpy(item["object_index"])
        targets = numpy(item["target_objects"]).astype(bool)
        if pred.shape != gt.shape or not np.isfinite(pred).all() or ((pred < 0) | (pred > 1)).any():
            raise ValueError("예측은 GT와 같은 shape의 유한한 [0,1] 점수여야 합니다.")
        hits = []
        scene_valid = True
        for object_index in np.flatnonzero(targets):
            mask = membership == int(object_index)
            positive = gt[mask] >= 0.5
            scores = pred[mask]
            n_positive = int(positive.sum())
            if not len(scores):
                raise ValueError("target 물체의 점이 없습니다.")
            auc = float(roc_auc_score(positive, scores)) if positive.any() and not positive.all() else None
            n_hits = int(((scores > threshold) & positive).sum())
            recall = n_hits / n_positive if n_positive else None
            hits.append(bool(n_hits))
            scene_valid = scene_valid and bool(n_positive)
            object_rows.append(dict(
                method=method, seed=seed, scene_id=item["scene_id"], family_id=item["family_id"],
                object_id=str(item["object_ids"][int(object_index)]), object_index=int(object_index),
                n_objects=int(item["n_objects"]), layout=item["layout"], target_mode=item["target_mode"],
                target_class=item.get("target_class"), affordance=item["affordance"],
                n_points=len(scores), n_positive=n_positive, n_positive_hits=n_hits,
                object_auc=auc, object_positive_recall=recall, threshold=threshold,
            ))
        if int(targets.sum()) > 1:
            multi_rows.append(dict(
                method=method, seed=seed, scene_id=item["scene_id"], family_id=item["family_id"],
                n_objects=int(item["n_objects"]), layout=item["layout"], n_targets=int(targets.sum()),
                n_targets_with_gt_hit=int(sum(hits)), all_targets_have_positive_gt=scene_valid,
                multi_target_all_have_gt_hit=float(all(hits)) if scene_valid else None,
                threshold=threshold,
            ))
    return object_rows, multi_rows


def summarize_run(object_rows, multi_rows, method, seed):
    """같은 seed 내부의 물체 평균과 장면 평균을 분리한다."""
    conditions = [(None, None)] + sorted({(r["n_objects"], r["layout"]) for r in object_rows})
    summaries = []
    for count, layout in conditions:
        objects = [r for r in object_rows if count is None or (r["n_objects"], r["layout"]) == (count, layout)]
        scenes = [r for r in multi_rows if count is None or (r["n_objects"], r["layout"]) == (count, layout)]
        row = dict(method=method, seed=seed, n_objects=count, layout=layout,
                   n_target_object_instances=len(objects),
                   n_scene_instances=len({r["scene_id"] for r in objects}),
                   n_families=len({r["family_id"] for r in objects}), n_multi_target_scenes=len(scenes))
        for metric in METRICS:
            source = scenes if metric == "multi_target_all_have_gt_hit" else objects
            valid = [r[metric] for r in source if r[metric] is not None]
            row[metric] = float(np.mean(valid)) if valid else None
            row[f"{metric}_n_valid"] = len(valid)
            row[f"{metric}_n_invalid"] = len(source) - len(valid)
        summaries.append(row)
    return summaries


def across_seed_summary(per_seed):
    groups = defaultdict(list)
    for row in per_seed:
        groups[(row["method"], row["n_objects"], row["layout"])].append(row)
    result = []
    count_fields = ("n_target_object_instances", "n_scene_instances", "n_families", "n_multi_target_scenes")
    for (method, count, layout), rows in sorted(groups.items(), key=lambda item: str(item[0])):
        output = dict(method=method, n_objects=count, layout=layout,
                      n_seeds=len(rows), seeds=[r["seed"] for r in rows])
        for field in count_fields:
            counts = {r[field] for r in rows}
            if len(counts) != 1:
                raise ValueError(f"seed 사이 표본 수가 다릅니다: {method}/{field}")
            output[field] = next(iter(counts))
        for metric in METRICS:
            values = [r[metric] for r in rows if r[metric] is not None]
            output[f"{metric}_mean"] = float(np.mean(values)) if values else None
            output[f"{metric}_seed_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            output[f"{metric}_n_seeds_valid"] = len(values)
            output[f"{metric}_n_valid_per_seed"] = [r[f"{metric}_n_valid"] for r in rows]
            output[f"{metric}_n_invalid_per_seed"] = [r[f"{metric}_n_invalid"] for r in rows]
        result.append(output)
    return result


def self_test():
    item = dict(scene_id="s0", family_id="f0", object_ids=["a", "b"],
                object_index=np.array([0, 0, 1, 1]), target_objects=np.array([True, True]),
                heatmap=np.array([0., 1., 0., 1.]), n_objects=2, layout="touching", target_mode="multi",
                target_class="knife", affordance="cut")
    obj, multi = inspect_prediction([item], np.array([[0.1, 0.9, 0.1, 0.5]]), "mock", 0)
    assert [row["object_auc"] for row in obj] == [1., 1.]
    assert [row["object_positive_recall"] for row in obj] == [1., 0.]
    assert multi[0]["multi_target_all_have_gt_hit"] == 0.
    item["heatmap"] = np.array([0., 1., 0., 0.])
    obj, multi = inspect_prediction([item], np.array([[0.1, 0.9, 0.1, 0.9]]), "mock", 0)
    assert obj[1]["object_auc"] is None and obj[1]["object_positive_recall"] is None
    assert multi[0]["multi_target_all_have_gt_hit"] is None
    summary = across_seed_summary(summarize_run(obj, multi, "mock", 0))
    assert summary[0]["object_auc_mean"] == 1.
    locked = dict(validation_priority=[["scene_residual", 0.4], ["replay_gt", 0.3]], rows=[
        dict(method="replay_gt", seed=0, validation_eligible=True, scene=dict(scene_aiou=0.2)),
        dict(method="replay_gt", seed=1, validation_eligible=True, scene=dict(scene_aiou=0.3)),
        dict(method="scene_residual", seed=2, validation_eligible=True, scene=dict(scene_aiou=0.4)),
    ])
    chosen = choose_plot_candidates(locked)
    assert chosen["unified"]["seed"] == 1 and chosen["scene_residual"]["seed"] == 2
    print("CPU 자체검사 통과: 물체별 AUC/recall, 엄격한 score>0.5, multi-target 유효성, validation 선택")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/alternatives_20261202_clean")
    parser.add_argument("--out", help="생략하면 run/object_inspection")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    run = Path(args.run) if Path(args.run).is_absolute() else ROOT / args.run
    if not (run / "completed.json").is_file():
        raise RuntimeError("GPU 실험이 아직 완료되지 않았습니다. completed.json 생성 후 실행하세요.")
    out = Path(args.out) if args.out else run / "object_inspection"
    if (out / "completed.json").exists():
        raise RuntimeError("완료된 분석을 덮어쓰지 않습니다. 다른 --out을 사용하세요.")
    locked = json.loads((run / "locked_selection.json").read_text())
    chosen = choose_plot_candidates(locked)
    # 방법/seed 선택은 test 예측을 읽기 전에 저장한다.
    dump(out / "plot_selection.json", chosen)
    cache = torch.load(run / "cache/new_test.pt", map_location="cpu", weights_only=False)
    cache.pop("features", None)
    cache.pop("teacher", None)
    items = cache["items"]
    if not items:
        raise ValueError("평가 장면이 없습니다.")
    all_objects, all_multi, per_seed = [], [], []
    seen = set()
    plot_predictions = {}
    wanted = {("B0", None)}
    wanted.update((row["method"], row["seed"]) for key in ("unified", "scene_residual")
                  if (row := chosen[key]) is not None)
    for selection in locked["rows"]:
        method, seed = selection["method"], selection["seed"]
        if (method, seed) in seen:
            raise ValueError(f"중복 방법/seed: {method}/{seed}")
        seen.add((method, seed))
        path = seed_path(run, method, seed)
        predictions = np.load(path, mmap_mode="r")
        objects, multi = inspect_prediction(items, predictions, method, seed)
        all_objects.extend(objects)
        all_multi.extend(multi)
        per_seed.extend(summarize_run(objects, multi, method, seed))
        if (method, seed) in wanted:
            plot_predictions[(method, seed)] = predictions
        print(f"물체별 평가 완료: {method}, seed={seed}", flush=True)
    if not wanted <= set(plot_predictions):
        raise ValueError("선택한 그림용 방법의 test 예측이 없습니다.")
    plot_manifest = []
    first_family = items[0]["family_id"]
    plot_indices = [i for i, item in enumerate(items)
                    if item["family_id"] == first_family and item["layout"] == "touching"
                    and item["n_objects"] in {2, 4}]
    if {items[i]["n_objects"] for i in plot_indices} != {2, 4} or len(plot_indices) != 2:
        raise ValueError("첫 family에 2/4-object touching 장면이 각각 하나씩 있어야 합니다.")
    for index in plot_indices:
        item = items[index]
        predictions = {"B0": plot_predictions[("B0", None)][index]}
        for label, key in (("통합 후보", "unified"), ("장면 전용 residual", "scene_residual")):
            row = chosen[key]
            if row is not None:
                predictions[f"{label}: {row['method']} / seed {row['seed']}"] = plot_predictions[(row["method"], row["seed"])][index]
        safe_family = re.sub(r"[^A-Za-z0-9_.-]", "_", first_family)
        filename = f"{safe_family}_k{item['n_objects']}_touching.png"
        path = out / filename
        save_qualitative(numpy(item["xyz"]), numpy(item["heatmap"]), predictions, path,
                         title=f"고정 첫 family · {item['n_objects']}개 물체 접촉\n{item['text']}")
        plot_manifest.append(dict(scene_index=index, scene_id=item["scene_id"], family_id=first_family,
                                  n_objects=item["n_objects"], target_mode=item["target_mode"],
                                  filename=filename, color_range=[0, 1], query=item["text"],
                                  rule="첫 family의 2/4-object touching, test 결과와 무관하게 고정"))
    payload = {
        "analysis_type": "탐색적 보조 분석: 새 test로 방법·seed를 선택하지 않음",
        "units": "모든 비율과 AUC는 0~1",
        "definitions": {
            "object_auc": "각 target 물체 내부에서 GT>=0.5에 대한 ROC-AUC; 양성/음성이 모두 있어야 유효",
            "object_positive_recall": "각 target의 GT 양성점 중 예측 score>0.5인 점 비율; GT 양성점 없으면 제외",
            "multi_target_all_have_gt_hit": "target이 여러 개인 장면에서 각 target의 GT 양성점 최소 하나씩 score>0.5인지. 모든 target에 GT 양성점이 있는 장면만 유효",
        },
        "aggregation": "seed마다 물체 평균/장면 평균을 계산한 후 방법별 seed 평균과 seed 간 표준편차",
        "counting": "표본 수는 seed당 원래 물체·장면 수이며 3 seeds를 합쳐 독립 표본 수로 세지 않음",
        "limitations": [
            "Multi-target hit는 각 target에서 최소 한 점만 맞춰도 성공이므로 전체 부위 분할 성공률이 아님",
            "같은 family의 여러 물체 수·배치는 상관된 표본이며 반복 평가를 독립 표본으로 해석하지 않음",
            "추가 지표는 사후 탐색 분석이며 validation 기반 방법 선택이나 주 성능 기준을 바꾸지 않음",
            "Scene residual은 명시적인 장면 경로이고 단일 입력은 기존 baseline 경로를 사용함",
        ],
        "plot_selection": chosen,
        "plots": plot_manifest,
        "summary": across_seed_summary(per_seed),
    }
    dump(out / "object_records.json", all_objects)
    dump(out / "multi_target_records.json", all_multi)
    dump(out / "per_seed_summary.json", per_seed)
    dump(out / "summary.json", payload)
    dump(out / "completed.json", dict(n_methods=len({m for m, _ in seen}), n_method_seed_pairs=len(seen),
                                      n_scenes=len(items), n_object_records=len(all_objects), n_plots=len(plot_manifest)))
    print(f"CPU 물체별 분석 저장 완료: {out}", flush=True)


if __name__ == "__main__":
    main()
