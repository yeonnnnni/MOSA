"""완료된 Val 대조 평가에서 크기·주변 물체·공간 순서 비교 그림을 만든다.

평가 코드나 manifest를 변경하지 않는다. 모든 그림의 시점과 축 범위를 고정하여
단독 물체가 축소된 실제 크기를 유지한다. 대표 사례 선정은 Val에만 기반한다.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import textwrap

os.environ.setdefault("MPLCONFIGDIR", "/tmp/scene_v3_controls_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.scene_dataset_v3 import SceneDatasetV3, digest
from render_scene_v3_failure_panels import (
    AFF_KO, CLASS_KO, GAP_KO, INK, SUB, QUERY_KO, QUESTION_NOTES,
    clean_json, colorbar, draw, font, metric, prepare_geometry, source_order,
)

DATA = Path("/4T/data/affordance/datasets/laso_scene_v3_20261208")
RUNS = Path("/4T/data/affordance/runs/scene_v3_baseline_20261208")
OUT = Path("/4T/data/affordance/reports/scene_v3_baseline_20261208")
STAGES = ("isolated", "centered", "matched", "target")
STAGE_LABELS = ("A · 원본 단독", "B · 장면 크기 단독", "C · 장면 크기·위치 단독", "D · 다중 물체 전체")


def load_rows(run):
    result = json.loads((run / "results.json").read_text())
    assert result["finished"] and not result["training_run"]
    assert result["manifest"].endswith(("diagnostic_controls.json", "diagnostic_orders.json"))
    rows = [json.loads(line) for line in (run / "cases.jsonl").read_text().splitlines() if line]
    assert len(rows) == result["n_selected_samples"]
    return rows, result


@lru_cache(maxsize=32)
def load_prediction(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


def predicted_arrays(row, controls):
    data = load_prediction(row["prediction_file"])
    idx = int(row["prediction_row"])
    assert str(data["sample_ids"][idx]) == row["sample_id"]
    if not controls:
        return data["predictions"][idx]
    original = load_prediction(row["isolated_prediction_file"])
    indices = original["source_annotation_indices"].tolist()
    original_idx = indices.index(int(row["source_annotation_index"]))
    return [original["predictions"][original_idx], data["centered_predictions"][idx],
            data["matched_predictions"][idx], data["predictions"][idx]]


def target_frames(item):
    original = item["target_xyz"].copy()
    bbmin, bbmax = original.min(0), original.max(0)
    original = (original - (bbmin + bbmax) * .5) * (np.float32(1.8) / (bbmax - bbmin).max())
    matched = item["normalized_xyz"][item["target_mask"]].copy()
    centered = matched - (matched.min(0) + matched.max(0)) * .5
    frames = [original, centered, matched, item["normalized_xyz"]]
    labels = [np.zeros(2048, dtype=np.int64)] * 3 + [item["object_index"]]
    prepared = [prepare_geometry(dict(normalized_xyz=points, object_index=group))
                for points, group in zip(frames, labels)]
    assert all(p["limits"] == prepared[0]["limits"] for p in prepared)
    np.testing.assert_array_equal(frames[2], frames[3][item["target_mask"]])
    return prepared


def eligible_controls(rows):
    return [r for r in rows if all(r.get(k + "_aIoU") is not None for k in STAGES)
            and (r["target_class"], r["affordance"]) != ("mug", "wrap_grasp")]


def select_controls(rows):
    valid = eligible_controls(rows)
    candidates = [
        ("축소 시 큰 하락", "Seen 원본 단독 aIoU 30 이상 중 A→B 하락 최대",
         sorted([r for r in valid if r["isolated_aIoU"] >= 30],
                key=lambda r: (r["centered_aIoU"] - r["isolated_aIoU"], r["sample_id"]))),
        ("주변 물체 추가 시 큰 하락", "Seen 크기·위치 일치 단독 aIoU 30 이상 중 C→D 대상 하락 최대",
         sorted([r for r in valid if r["matched_aIoU"] >= 30],
                key=lambda r: (r["target_aIoU"] - r["matched_aIoU"], r["sample_id"]))),
        ("축소에도 비교적 안정", "Seen 원본 단독 aIoU 30 이상 중 A→B 차이 절댓값 최소",
         sorted([r for r in valid if r["isolated_aIoU"] >= 30],
                key=lambda r: (abs(r["centered_aIoU"] - r["isolated_aIoU"]), r["sample_id"]))),
    ]
    selected, used_shapes, used_classes = [], set(), set()
    for title, rule, ranked in candidates:
        if not ranked:
            ranked = sorted(valid, key=lambda r: r["sample_id"])
            rule += "; 기준 충족 표본이 없어 전체 유효 표본으로 대체"
        choice = next((r for r in ranked if r["target_shape_id"] not in used_shapes
                       and r["target_class"] not in used_classes), None)
        if choice is None:
            choice = next(r for r in ranked if r["target_shape_id"] not in used_shapes)
        used_shapes.add(choice["target_shape_id"])
        used_classes.add(choice["target_class"])
        selected.append(dict(title=title, selection_rule=rule + "; 앞서 고른 형상 중복을 제외하고 가능한 종류 중복도 피함", seen=choice))
    return selected


def header(fig, title, item, subtitle, columns):
    fig.text(.045, .97, title, fontsize=23, weight="bold", color=INK, va="top")
    fig.text(.045, .931, subtitle, fontsize=11.8, color=SUB, va="top")
    width = 180 if columns >= 4 else 145
    fig.text(.045, .888, textwrap.fill(item["query_en"], width=width), fontsize=11.8,
             color=SUB, va="top", linespacing=1.35)
    key = (item["target_class"], item["affordance"])
    fig.text(.045, .829, textwrap.fill(QUERY_KO[key], width=120 if columns >= 4 else 92),
             fontsize=13.3, color=INK, weight="bold", va="top", linespacing=1.35)


def footer(fig, note):
    fig.text(.045, .039, note, fontsize=10.3, color=SUB, va="top")
    colorbar(fig, [.76, .027, .19, .009])
    fig.text(.76, .010, "회색 0 → 빨강 1 · GT/예측 공통", fontsize=9.3, color=SUB)


def render_control(selected, dataset, lookup, output, ordinal):
    seen = selected["seen"]
    unseen = lookup[seen["sample_id"]]
    sample_lookup = {s["sample_id"]: s for s in dataset.samples}
    item = dataset.sample(sample_lookup[seen["sample_id"]])
    for key in ("geometry_id", "query_en", "source_annotation_index", "target_shape_id"):
        assert seen[key] == unseen[key] == item[key]
    prep = target_frames(item)
    predictions = {"seen": predicted_arrays(seen, True), "unseen": predicted_arrays(unseen, True)}
    gt = [item["target_gt"]] * 3 + [item["gt"]]
    fig = plt.figure(figsize=(20.5, 14.0), facecolor="white")
    title = f"대조 사례 {ordinal:02d} · {selected['title']}"
    subtitle = (f"Val · {CLASS_KO[item['target_class']]} / {AFF_KO[item['affordance']]} · "
                f"{item['n_objects']}물체 · {GAP_KO[item['gap_key']]} · "
                f"B/C/D 대상 길이 = A의 {100*seen['target_scale_ratio']:.1f}% · {source_order(item)}")
    header(fig, title, item, subtitle, 4)
    positions = [.55, .33, .11]
    for col, name in enumerate(STAGE_LABELS):
        left = .075 + col * .228
        fig.text(left + .107, .773, name, fontsize=14, ha="center", weight="bold", color=INK)
        for row in range(3):
            ax = fig.add_axes([left, positions[row], .214, .20])
            values = gt[col] if row == 0 else predictions["seen" if row == 1 else "unseen"][col]
            assert len(values) == len(prep[col]["xy"])
            draw(ax, prep[col], values, marker_size=5.0)
            if row:
                record = seen if row == 1 else unseen
                label = f"대상 aIoU {metric(record[STAGES[col] + '_aIoU'])}%"
                if col == 3:
                    label += f"  |  장면 {metric(record['scene_aIoU'])}%"
                fig.text(left + .107, positions[row] - .004, label, fontsize=10.8,
                         ha="center", color=INK, weight="bold")
    for name, y in zip(("정답 GT", "Seen", "Unseen"), positions):
        fig.text(.018, y + .11, name, fontsize=14, color=INK, weight="bold", va="center")
    fig.text(.045, .077, "A→B: 크기 변화  |  C→D: 대상 좌표가 같을 때 주변 물체 추가  |  모든 대상 지표는 같은 원본 2,048점에서 계산", fontsize=11, color=INK)
    footer(fig, "같은 시점·단위 축·색 범위. B/C는 단독 재정규화 없이 실제 입력 크기와 위치를 보존함.")
    path = output / f"controls_case_{ordinal:02d}.png"
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return dict(image=str(path), selection_rule=selected["selection_rule"], sample_id=item["sample_id"],
                query_en=item["query_en"], query_ko=QUERY_KO[(item["target_class"], item["affordance"])],
                source_question_note=QUESTION_NOTES.get((item["target_class"], item["affordance"])),
                seen=seen, unseen=unseen)


def select_orders(rows):
    grouped = {}
    for row in rows:
        key = (int(row["source_annotation_index"]), int(row["n_objects"]), row["gap_key"])
        grouped.setdefault(key, []).append(row)
    selected = []
    for count in (2, 3):
        candidates = []
        for key, group in grouped.items():
            if key[1] != count or len(group) != (2 if count == 2 else 6):
                continue
            values = [r["scene_aIoU"] for r in group]
            if any(v is None for v in values):
                continue
            if (group[0]["target_class"], group[0]["affordance"]) == ("mug", "wrap_grasp"):
                continue
            candidates.append((max(values) - min(values), key, group))
        spread, key, group = sorted(candidates, key=lambda x: (-x[0], str(x[1])))[0]
        group.sort(key=lambda r: r["geometry_id"])
        selected.append(dict(n_objects=count, scene_aiou_range_pp=spread, rows=group,
                             selection_rule=f"Val {count}물체에서 동일 annotation·간격의 전체 순서 중 Seen 장면 aIoU 범위 최대"))
    return selected


def render_order(selected, dataset, lookup, output):
    rows = selected["rows"]
    sample_lookup = {s["sample_id"]: s for s in dataset.samples}
    items = [dataset.sample(sample_lookup[r["sample_id"]]) for r in rows]
    others = [lookup[r["sample_id"]] for r in rows]
    count, ncols = selected["n_objects"], len(rows)
    source_set = {o["source_id"] for o in items[0]["objects"]}
    assert all({o["source_id"] for o in item["objects"]} == source_set for item in items)
    assert len({item["query_en"] for item in items}) == 1
    prepared = [prepare_geometry(item) for item in items]
    fig = plt.figure(figsize=(17 if count == 2 else 28, 13.6), facecolor="white")
    title = f"공간 순서 비교 · {count}물체 · 같은 물체와 질문"
    subtitle = (f"Val · {CLASS_KO[items[0]['target_class']]} / {AFF_KO[items[0]['affordance']]} · "
                f"{GAP_KO[items[0]['gap_key']]} · 전체 {ncols}순서 · "
                f"Seen 장면 aIoU 범위 {selected['scene_aiou_range_pp']:.2f}%p")
    header(fig, title, items[0], subtitle, ncols)
    positions = [.54, .32, .10]
    step = .90 / ncols
    for col, (row, other, item, prep) in enumerate(zip(rows, others, items, prepared)):
        left = .075 + col * step
        label = source_order(item)
        label = label.replace(" / ", "\n→ ") if count == 3 else label
        fig.text(left + step * .47, .777, label, fontsize=11 if count == 3 else 13,
                 ha="center", va="top", color=INK, weight="bold", linespacing=1.2)
        for ri in range(3):
            ax = fig.add_axes([left, positions[ri], step * .94, .18])
            values = item["gt"] if ri == 0 else predicted_arrays(row if ri == 1 else other, False)
            draw(ax, prep, values, marker_size=4.2 if count == 3 else 5.2)
            if ri:
                r = row if ri == 1 else other
                fig.text(left + step * .47, positions[ri] - .004,
                         f"장면 {metric(r['scene_aIoU'])}% · 대상 {metric(r['target_aIoU'])}%",
                         fontsize=10.8, ha="center", color=INK, weight="bold")
    for name, y in zip(("정답 GT", "Seen", "Unseen"), positions):
        fig.text(.018, y + .09, name, fontsize=14, color=INK, weight="bold", va="center")
    note = "공간 순서가 바뀌면 대상 위치·이웃·접촉 부위도 함께 바뀜. 원본 형상·질문·물체별 점·정규화 후 간격 비율은 유지함."
    footer(fig, note)
    path = output / f"orders_n{count}.png"
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return dict(image=str(path), selection_rule=selected["selection_rule"],
                n_objects=count, seen_scene_aiou_range_pp=selected["scene_aiou_range_pp"],
                unseen_scene_aiou_range_pp=max(r["scene_aIoU"] for r in others) - min(r["scene_aIoU"] for r in others),
                query_en=items[0]["query_en"], query_ko=QUERY_KO[(items[0]["target_class"], items[0]["affordance"])],
                seen=rows, unseen=others)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--mode", choices=["all", "controls", "orders"], default="all")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    font()
    for kind in ("controls", "orders"):
        if args.mode not in ("all", kind):
            continue
        manifest = args.dataset / f"diagnostic_{kind}.json"
        ds = SceneDatasetV3(manifest)
        seen, seen_result = load_rows(args.runs / f"seen_diagnostic_{kind}")
        unseen, unseen_result = load_rows(args.runs / f"unseen_diagnostic_{kind}")
        assert seen_result["fingerprint"]["manifest_sha256"] == digest(manifest)
        assert unseen_result["fingerprint"]["manifest_sha256"] == digest(manifest)
        lookup = {r["sample_id"]: r for r in unseen}
        assert {r["sample_id"] for r in seen} == set(lookup)
        if kind == "controls":
            selected = select_controls(seen)
            panels = [render_control(case, ds, lookup, args.out, i + 1) for i, case in enumerate(selected)]
        else:
            selected = select_orders(seen)
            panels = [render_order(case, ds, lookup, args.out) for case in selected]
        record = dict(kind=kind, source_manifest=str(manifest), manifest_sha256=digest(manifest),
                      selection_split="val", selection_model="seen", panels=panels,
                      renderer_sha256=digest(Path(__file__)),
                      view="failure 패널과 동일한 고정 시점; 모든 칸 동일 축 범위",
                      units="aIoU는 %, 차이는 %p", not_random_representative=True)
        path = args.out / f"{kind}_qualitative_selection.json"
        path.write_text(json.dumps(clean_json(record), ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"kind": kind, "panels": [p["image"] for p in panels], "selection": str(path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
