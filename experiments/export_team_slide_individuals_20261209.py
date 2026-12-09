"""저장된 Test 예측을 개별 발표 이미지로 렌더링한다. 모델 추론이나 panel crop은 없다."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/affordance_handoff_individual_mpl")
import numpy as np

RECOMMENDED = {
    3609: ("improvement_scene", "다중 학습 개선", "B", "C", "모자에 반응하던 예측이 질문 대상 의자 좌판으로 이동함."),
    5641: ("improvement_local", "local 개선", "C", "E", "침대에 반응하던 예측이 질문 대상 의자 좌판으로 이동함. 정답 전체를 덮지는 못함."),
    8724: ("failure_scene_bottle", "다중 학습 악화 1", "B", "C", "병을 잡으라는 질문에서 병의 정답 반응을 잃고 칼날에 반응함."),
    13836: ("failure_scene_hat", "다중 학습 악화 2", "B", "C", "모자 테두리 대신 쓰레기통 테두리에 반응함."),
    5044: ("failure_local_chair", "local 악화 1", "C", "E", "의자 좌판 반응이 줄고 노트북 키보드에 반응함."),
    1346: ("failure_local_vase", "local 악화 2", "C", "E", "꽃병 입구의 정답 반응이 줄고 옆 그릇 테두리에 반응함."),
}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def render_case(task):
    from matplotlib.colors import to_rgb
    from experiments.render_scene_rule_preview import CMAP, PALETTE
    from experiments.render_point_spheres_20261209 import prepare, render
    index, xyz, labels, gt, predictions, destination, vector = task
    destination = Path(destination)
    files = []
    variants = {"shape": np.asarray([to_rgb(PALETTE[int(j)]) for j in labels]),
                "shape_gray": np.tile(to_rgb("#bfc4ca"), (len(xyz), 1)),
                "GT": CMAP(np.clip(gt, 0, 1))[:, :3],
                "GT_binary": CMAP((gt >= .5).astype(float))[:, :3]}
    variants.update({m: CMAP(np.clip(p, 0, 1))[:, :3] for m, p in predictions.items()})
    for view_name, direction in [("front", (.28, .35, .89)), ("back", (-.28, .35, -.89))]:
        prepared = prepare(xyz, direction=direction, labels=labels)
        folder = destination / view_name
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.svg"):
            old.unlink()
        for name, colors in variants.items():
            file = folder / f"{name}.png"
            render(prepared, colors, file)
            files.append(str(file))
    return {"index": index, "n_images": len(files), "files": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    project = args.project.resolve()
    sys.path[:0] = [str(project), str(project / "espresso")]
    out = args.out or project / "doc/team_slide_handoff_20261209"
    individual = out / "qualitative/individual"
    individual.mkdir(parents=True, exist_ok=True)
    from experiments.scene_dataset_v3 import SceneDatasetV3
    from experiments.render_scene_v3_failure_panels import CLASS_KO, AFF_KO, QUERY_KO, QUESTION_NOTES

    sources = [
        ("scene_v3_A_E_test_panels_20261208", "A_cases.json", "A_baseline", "A"),
        ("scene_v3_A_E_test_panels_20261208", "AE_cases.json", "AE_selected", "AE"),
        ("scene_v3_ABCDE_test_panels_20261208", "cases.json", "ABCDE_AE_selected", "ABCDE"),
        ("scene_v3_C_E_ABCDE_test_panels_20261208", "cases.json", "ABCDE_CE_selected", "ABCDE"),
    ]
    all_pred, members, provenance = {}, {}, []
    for folder_name, cases_name, collection, prefix in sources:
        folder = project / "doc" / folder_name
        cases = json.loads((folder / cases_name).read_text())
        with np.load(folder / "selected_predictions.npz", allow_pickle=False) as saved:
            for row in cases:
                i = int(row["index"])
                members.setdefault(i, []).append({"collection": collection, "group": row["group"],
                    "ordinal": row["ordinal"], "panel": f"../panels/{folder_name}/{Path(row['image']).name}"})
                for model in "ABCDE":
                    key = f"{model}_{i}"
                    if key not in saved:
                        continue
                    value = saved[key]
                    if key in all_pred:
                        np.testing.assert_array_equal(value, all_pred[key], err_msg=f"중복 예측 불일치: {key}")
                    else:
                        all_pred[key] = value.copy()
        provenance.append({"folder": str(folder), "collection": collection,
            "cases_sha256": sha(folder / cases_name),
            "predictions_sha256": sha(folder / "selected_predictions.npz"), "n_panels": len(cases)})

    manifest = Path("/4T/data/affordance/datasets/laso_scene_v3_20261208/test.json")
    dataset = SceneDatasetV3(manifest)
    metrics = {}
    run = Path("/4T/data/affordance/runs/scene_v3_test_20261208_1350")
    for model, name in [("A", "A_seen"), ("B", "B_single_none_seen_s42"), ("C", "C_scene_none_seen"),
                        ("D", "D_single_full_seen_s42"), ("E", "E_scene_full_seen_s42")]:
        with np.load(run / name / "sample_metrics.npz", allow_pickle=False) as saved:
            metrics[model] = saved["metrics"].copy()

    tasks, catalog, max_error = [], [], 0.
    for i in sorted(members):
        item = dataset.sample(i)
        assert item["query_en"] == dataset.questions[(item["target_class"], item["affordance"])]["Question0"]
        pred = {m: all_pred[f"{m}_{i}"] for m in "ABCDE" if f"{m}_{i}" in all_pred}
        case_metrics = {}
        for model, value in pred.items():
            assert value.shape == item["gt"].shape and np.isfinite(value).all()
            truth = item["gt"] >= .5
            scores = []
            for threshold in np.linspace(0, 1, 20):
                binary = value >= threshold
                scores.append(np.logical_and(binary, truth).sum() / np.logical_or(binary, truth).sum())
            error = abs(float(np.mean(scores)) - metrics[model][i, 0])
            max_error = max(max_error, error)
            assert error < 1e-8, (model, i, error)
            a, u, s, e = metrics[model][i].tolist()
            case_metrics[model] = {"aIoU_percent": 100 * a, "AUC_percent": 100 * u,
                                   "SIM_percent": 100 * s, "MAE": e}
        folder_name = f"seen_test_{i:06d}"
        folder = individual / folder_name
        folder.mkdir(parents=True, exist_ok=True)
        record = {"index": i, "sample_id": item["sample_id"], "setting": "seen", "split": "test",
            "n_objects": item["n_objects"], "n_points": len(item["gt"]),
            "target_class": item["target_class"], "target_class_ko": CLASS_KO[item["target_class"]],
            "affordance": item["affordance"], "affordance_ko": AFF_KO[item["affordance"]],
            "query_en": item["query_en"], "query_ko": QUERY_KO[(item["target_class"], item["affordance"])],
            "gap_key": item["gap_key"], "gap_ratio": item["gap_ratio"], "target_slot": item["target_slot"],
            "objects": [{"class": o["cls"], "class_ko": CLASS_KO[o["cls"]], "target": j == item["target_slot"]}
                        for j, o in enumerate(item["objects"])],
            "available_models": list(pred), "metrics": case_metrics, "memberships": members[i],
            "folder": f"individual/{folder_name}", "recommended": RECOMMENDED.get(i),
            "render_source": "원본 normalized_xyz/GT와 저장된 point별 확률로 직접 렌더링; panel crop 없음",
            "xyz_sha256": hashlib.sha256(item["normalized_xyz"].tobytes()).hexdigest(),
            "gt_sha256": hashlib.sha256(item["gt"].tobytes()).hexdigest(),
            "original_question_note": QUESTION_NOTES.get((item["target_class"], item["affordance"])),
            "image_size": [1800, 1080], "transparent_background": True,
            "render_style": "원본 점 하나당 구 하나, z-buffer, 고정 diffuse/specular 조명과 설명용 바닥 그림자",
            "cmap_stops": ["#bfc4ca", "#d18f91", "#d8393d", "#b20e26"],
            "score_range": [0, 1], "views": {"front": [.28, .35, .89], "back": [-.28, .35, -.89]}}
        write_json(folder / "metadata.json", record)
        (folder / "query_en.txt").write_text(record["query_en"] + "\n")
        (folder / "query_ko.txt").write_text(record["query_ko"] + "\n")
        catalog.append(record)
        tasks.append((i, item["normalized_xyz"], item["object_index"], item["gt"], pred, str(folder), i in RECOMMENDED))
    write_json(out / "qualitative/case_catalog.json", catalog)
    rows = []
    for c in catalog:
        for model, values in c["metrics"].items():
            rows.append({"index": c["index"], "sample_id": c["sample_id"], "model": model,
                "target": c["target_class"], "affordance": c["affordance"], "n_objects": c["n_objects"],
                "gap": c["gap_key"], **values, "image_folder": c["folder"]})
    with (out / "qualitative/case_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(f"검증 완료: unique {len(catalog)}개, 저장 예측 {len(rows)}개, 최대 aIoU 차이 {max_error}", flush=True)
    counts = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for j, result in enumerate(pool.imap_unordered(render_case, tasks), 1):
            counts.append({"index": result["index"], "n_images": result["n_images"]})
            print(f"렌더 {j}/{len(tasks)}: index {result['index']} ({result['n_images']}개)", flush=True)

    write_json(out / "qualitative/export_audit.json", {"finished": True, "panel_crop": False,
        "new_model_inference": False, "manifest": str(manifest), "manifest_sha256": sha(manifest),
        "sources": provenance, "n_unique_cases": len(catalog), "n_saved_predictions": len(rows),
        "n_exported_images": sum(r["n_images"] for r in counts), "render_style": "3D sphere + fixed lighting + z-buffer + shadow", "cases": sorted(counts, key=lambda r: r["index"]),
        "max_aiou_abs_difference_raw": max_error,
        "excluded_from_zip": "원본 데이터셋, feature cache, 학습 checkpoint, 가상환경"})
    write_json(out / "qualitative/3D_done.json", {"finished": True, "cases": len(catalog), "panel_crop": False})
    lines = ["# 개별 정성 이미지", "", "모든 PNG는 원본 point cloud·GT·저장 확률에서 직접 생성한 1800×1080 투명 배경 이미지다. Panel을 잘라내지 않았다.",
        "", "- `front` / `back`: 원본 panel과 동일한 두 시점.",
        "- `shape`: 원본 첫 열의 물체별 색상. `shape_gray`: 회색 형태 표시.",
        "- `GT`: 0~1 연속 GT. `GT_binary`: 설명용 0.5 임계값 표시.",
        "- `A`~`E`: 저장된 각 모델의 원본 확률. 사용 가능한 모델만 포함한다.",
        "- 0~1 공통 색 범위이며 사례별 min-max 또는 점수 재조정은 없다.",
        "- 작은 구의 조명·z-buffer·부드러운 바닥 그림자를 적용했다. 점 좌표와 점별 확률은 그대로다.",
        "- 전체 Test 평균은 `../quantitative/`를 사용한다. 아래는 선택된 개별 사례다.", "",
        "| index | 대상 / 기능 | 원본 panel 소속 | 개별 이미지 |", "|---:|---|---|---|"]
    for c in catalog:
        memberships = ", ".join(f"{r['collection']} {r['group']}_{r['ordinal']:02d}" for r in c["memberships"])
        lines.append(f"| {c['index']} | {c['target_class_ko']} / {c['affordance_ko']} | {memberships} | [폴더]({c['folder']}/) |")
    (out / "qualitative/README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
