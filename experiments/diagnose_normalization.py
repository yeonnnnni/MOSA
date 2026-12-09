"""장면 정규화의 scale/position 효과를 분리하는 baseline 원인 진단.

새 학습 방법이나 표준 추론 성능이 아니다. 이미 생성된 test cache의 첫 32
family에서 같은 target 물체·같은 점·같은 query로 네 조건을 비교한다.
GPU 실행은 main에서 물리 GPU 2 UUID를 확인한 뒤에만 시작한다.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
GPU_UUID = "GPU-e0f47558-81e5-d77d-188f-409cab68db12"
CONTROLS = ("isolated_standard", "isolated_scene_scale_centered", "isolated_scene_frame", "full_scene")
LABELS = {
    "isolated_standard": "① 기존 단독",
    "isolated_scene_scale_centered": "② 장면 scale·중심 0",
    "isolated_scene_frame": "③ 장면 scale·위치 유지",
    "full_scene": "④ 전체 장면",
}


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def as_numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def object_metrics(prediction, heatmap):
    """물체별 같은 점들에서 계산한다. 빈/전체 양성의 AUC는 제외한다."""
    prediction = np.asarray(prediction, dtype=np.float64)
    heatmap = np.asarray(heatmap, dtype=np.float64)
    if prediction.shape != heatmap.shape or prediction.ndim != 1:
        raise ValueError("예측과 GT는 같은 길이의 1차원 배열이어야 합니다.")
    if not np.isfinite(prediction).all() or ((prediction < 0) | (prediction > 1)).any():
        raise ValueError("유한한 [0,1] 예측 점수가 필요합니다.")
    positive = heatmap >= 0.5
    auc = float(roc_auc_score(positive, prediction)) if positive.any() and not positive.all() else None
    aiou = None
    if positive.any():
        masks = prediction[None] >= np.linspace(0, 1, 20)[:, None]
        aiou = float(((masks & positive).sum(1) / (masks | positive).sum(1)).mean())
    return {"auc": auc, "aiou": aiou, "n_points": len(heatmap),
            "n_positive": int(positive.sum()), "auc_valid": int(auc is not None)}


def select_scenes(items, n_families=32):
    """결과 수치가 아닌 cache 순서로 family를 선택한다."""
    if n_families <= 0:
        raise ValueError("family 수는 양수여야 합니다.")
    families = list(dict.fromkeys(item["family_id"] for item in items))[:n_families]
    selected = set(families)
    return [i for i, item in enumerate(items) if item["family_id"] in selected], families


def make_subjects(cache, indices, normalize):
    """normalize는 원래 전체 장면 정규화 함수이며 patch 밖에서 호출한다."""
    raw = cache["xyz"][indices].float()
    normalized = normalize(raw).cpu()
    subjects = []
    for selected_index, source_index in enumerate(indices):
        item = cache["items"][source_index]
        memberships = as_numpy(item["object_index"])
        target_objects = as_numpy(item["target_objects"]).astype(bool)
        for object_index in np.flatnonzero(target_objects):
            mask = memberships == int(object_index)
            if not mask.any():
                raise ValueError("target 물체에 대응하는 점이 없습니다.")
            frame = normalized[selected_index, torch.from_numpy(mask)].clone()
            own_center = (frame.min(0).values + frame.max(0).values) * 0.5
            centered = frame - own_center
            subjects.append({
                "scene_index": source_index,
                "scene_id": item["scene_id"],
                "family_id": item["family_id"],
                "object_id": str(item["object_ids"][int(object_index)]),
                "object_index": int(object_index),
                "n_objects": int(item["n_objects"]),
                "layout": item["layout"],
                "target_mode": item["target_mode"],
                "target_class": item["target_class"],
                "affordance": item["affordance"],
                "text": cache["texts"][source_index],
                "point_mask": mask,
                "original_point_index": as_numpy(item["original_point_index"])[mask].astype(int),
                "gt": as_numpy(cache["gt"][source_index])[mask],
                "isolated_scene_frame": frame,
                "isolated_scene_scale_centered": centered,
            })
    return subjects, normalized


def metric_row(subject, control, prediction):
    keys = ("scene_id", "family_id", "object_id", "object_index", "n_objects", "layout",
            "target_mode", "target_class", "affordance")
    row = {key: subject[key] for key in keys}
    row["control"] = control
    row.update(object_metrics(prediction, subject["gt"]))
    return row


def aggregate(rows):
    """객체 평균과 family 단위 paired 차이를 함께 보고한다."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["n_objects"], row["layout"], row["control"])].append(row)
    summaries = []
    for (k, layout, control), group in sorted(groups.items()):
        summary = dict(n_objects=k, layout=layout, control=control, n_object_rows=len(group),
                       n_scenes=len({r["scene_id"] for r in group}),
                       n_families=len({r["family_id"] for r in group}))
        for metric in ("auc", "aiou"):
            valid = [r[metric] for r in group if r[metric] is not None]
            summary[metric] = float(np.mean(valid)) if valid else None
            summary[f"{metric}_n_valid"] = len(valid)
        summaries.append(summary)
    table = {(r["scene_id"], r["object_id"], r["control"]): r for r in rows}
    if len(table) != len(rows):
        raise ValueError("장면·물체·조건의 중복 record가 있습니다.")
    comparisons = []
    for reference, method in ((CONTROLS[0], CONTROLS[1]), (CONTROLS[1], CONTROLS[2]),
                              (CONTROLS[2], CONTROLS[3]), (CONTROLS[0], CONTROLS[3])):
        for k, layout in sorted({(r["n_objects"], r["layout"]) for r in rows}):
            relevant = [r for r in rows if r["control"] == reference and r["n_objects"] == k and r["layout"] == layout]
            result = dict(n_objects=k, layout=layout, reference=reference, method=method,
                          delta_definition="뒤 조건 − 이전 조건")
            for metric in ("auc", "aiou"):
                family_deltas = defaultdict(list)
                all_deltas = []
                for earlier in relevant:
                    later = table[(earlier["scene_id"], earlier["object_id"], method)]
                    if earlier[metric] is not None and later[metric] is not None:
                        delta = later[metric] - earlier[metric]
                        all_deltas.append(delta)
                        family_deltas[earlier["family_id"]].append(delta)
                family_means = [float(np.mean(values)) for values in family_deltas.values()]
                result[f"{metric}_object_pair_delta"] = float(np.mean(all_deltas)) if all_deltas else None
                result[f"{metric}_n_object_pairs"] = len(all_deltas)
                result[f"{metric}_family_pair_delta"] = float(np.mean(family_means)) if family_means else None
                result[f"{metric}_n_families"] = len(family_means)
                result[f"{metric}_family_deltas"] = {family: float(np.mean(values)) for family, values in family_deltas.items()}
            comparisons.append(result)
    return summaries, comparisons


def plot_summaries(summaries, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Noto Sans CJK KR", "Noto Sans KR", "NanumGothic", "Malgun Gothic", "Noto Sans CJK JP"):
        if name in available:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    conditions = sorted({(row["n_objects"], row["layout"]) for row in summaries})
    lookup = {(r["n_objects"], r["layout"], r["control"]): r for r in summaries}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    positions = np.arange(len(conditions))
    width = 0.2
    for ax, metric, title in zip(axes, ("auc", "aiou"), ("물체별 AUC", "물체별 aIoU")):
        for c, control in enumerate(CONTROLS):
            values = [lookup[(*condition, control)][metric] for condition in conditions]
            values = [np.nan if value is None else value for value in values]
            bars = ax.bar(positions + (c - 1.5) * width, values, width, label=LABELS[control])
            for bar, value, condition in zip(bars, values, conditions):
                if np.isfinite(value):
                    count = lookup[(*condition, control)][f"{metric}_n_valid"]
                    ax.annotate(f"{value:.3f}\nn={count}", (bar.get_x() + width / 2, value),
                                ha="center", va="bottom", fontsize=7)
        ax.set_xticks(positions, [f"{k}개 / {'분리' if layout == 'apart' else '접촉'}" for k, layout in conditions])
        ax.set_ylim(0, 1.12)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=8)
    fig.suptitle("같은 target 물체·같은 점의 정규화 원인 진단")
    fig.savefig(out / "normalization_diagnostic.png", dpi=180)
    plt.close(fig)


def self_test():
    """CUDA와 실제 모델 없이 좌표 변환·whole-forward patch·집계를 검사한다."""
    class Encoder:
        @staticmethod
        def normalize(xyz):
            low, high = xyz.min(1, keepdim=True).values, xyz.max(1, keepdim=True).values
            return (xyz - (low + high) / 2) * 1.8 / (high - low).max(-1, keepdim=True).values.clamp(min=1e-6)

        def forward(self, xyz):
            return self.normalize(xyz.float())

    class Model:
        def __init__(self):
            self.vision = Encoder()

        def __call__(self, xyz):
            return self.vision.forward(xyz) + Encoder.normalize(xyz)

    xyz = torch.tensor([[[-3., 0., 0.], [-2., 1., 0.], [2., 0., 0.], [3., 1., 0.]]])
    model = Model()
    reference = model(xyz)
    normalized = Encoder.normalize(xyz)
    with patch.object(Encoder, "normalize", staticmethod(lambda x: x.float())):
        torch.testing.assert_close(model(normalized), reference)
    assert torch.allclose(Encoder.normalize(xyz), normalized)
    assert object_metrics([0.1, 0.9], [0, 1])["auc"] == 1
    assert object_metrics([0.1, 0.2], [0, 0])["auc"] is None
    item = dict(scene_id="s0", family_id="f0", object_ids=["a", "b"], object_index=np.array([0, 0, 1, 1]),
                target_objects=np.array([True, False]), n_objects=2, layout="apart", target_mode="single",
                target_class="knife", affordance="cut", original_point_index=np.arange(4))
    cache = dict(xyz=xyz, items=[item], texts=["query"], gt=torch.tensor([[0., 1., 0., 0.]]))
    subjects, _ = make_subjects(cache, [0], Encoder.normalize)
    centered = subjects[0]["isolated_scene_scale_centered"]
    torch.testing.assert_close((centered.min(0).values + centered.max(0).values) / 2, torch.zeros(3))
    assert select_scenes([item], 32) == ([0], ["f0"])
    rows = [metric_row(subjects[0], control, np.array([0.1, 0.9])) for control in CONTROLS]
    summaries, pairs = aggregate(rows)
    assert len(summaries) == 4 and all(r["auc_family_pair_delta"] == 0 for r in pairs)
    print("CPU 자체검사 통과: 좌표·정규화 우회·물체별 지표·paired 집계")


def main():
    parser = argparse.ArgumentParser(description="정규화 scale/position에 대한 baseline 원인 진단")
    parser.add_argument("--run", default="runs/pilot_20261202")
    parser.add_argument("--out", default="runs/normalization_diagnostic")
    parser.add_argument("--families", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch size는 양수여야 합니다.")
    if args.self_test:
        self_test()
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_UUID:
        raise RuntimeError("물리 GPU 2의 UUID를 CUDA_VISIBLE_DEVICES에 지정해야 합니다.")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("지정한 GPU 하나만 보여야 합니다.")
    sys.path.insert(0, str(ROOT / "espresso"))
    sys.path.insert(0, str(ROOT))
    from espresso.model import PartFieldEncoder, load_espresso
    from experiments.run_pilot import install_text_cache

    torch.set_num_threads(8)
    torch.manual_seed(20261202)
    np.random.seed(20261202)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run = Path(args.run) if Path(args.run).is_absolute() else ROOT / args.run
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    if (out / "completed.json").exists():
        raise RuntimeError("완료된 진단을 덮어쓰지 않습니다. 다른 --out을 사용하세요.")
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    config = json.loads((run / "config.json").read_text())
    cache = torch.load(run / "cache/test.pt", map_location="cpu", weights_only=False)
    indices, families = select_scenes(cache["items"], args.families)
    selection = dict(n_requested_families=args.families, n_families=len(families), n_scenes=len(indices),
                     scene_indices=indices, family_ids=families,
                     rule="cache 순서상 첫 family를 결과값 확인과 무관하게 고정",
                     source_run=str(run), gpu_uuid=GPU_UUID, controls=LABELS,
                     source_config_sha256=hashlib.sha256((run / "config.json").read_bytes()).hexdigest())
    dump(out / "selection.json", selection)
    if not indices:
        raise ValueError("선택한 장면이 없습니다.")
    baseline = np.load(run / "B0_test_predictions.npy")
    if baseline.shape != tuple(cache["gt"].shape) or cache["teacher"].shape != cache["gt"].shape:
        raise ValueError("cache GT/teacher/B0의 shape이 일치하지 않습니다.")
    assets = config["assets"]
    weights = assets["espresso"]["files"]["espresso3d_laso_seen_best.safetensors"]
    partfield = assets["partfield"]["files"]["model_objaverse.ckpt"]
    print("기존 baseline을 새로 불러옵니다.", flush=True)
    model = load_espresso(weights, partfield).cuda().eval()
    model.requires_grad_(False)
    initial = torch.load(run / "initial_decoder.pt", map_location="cpu", weights_only=False)["model"]
    initial_diff = max(float((model.state_dict()[key].cpu() - value).abs().max()) for key, value in initial.items())
    if initial_diff > 1e-6:
        raise RuntimeError(f"불러온 baseline과 초기 decoder가 다릅니다: {initial_diff}")
    with torch.no_grad():
        install_text_cache(model, [cache["texts"][i] for i in indices])
    original_normalize = PartFieldEncoder.normalize
    subjects, normalized = make_subjects(cache, indices, original_normalize)
    dump(out / "subjects.json", [{key: value for key, value in subject.items()
                                   if key not in {"point_mask", "gt", *CONTROLS}}
                                  for subject in subjects])

    @torch.no_grad()
    def predict(xyz, texts):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(xyz.cuda(), texts).sigmoid().float().cpu().numpy()

    # 2/4 및 apart/touching을 포함하는 첫 네 장면에서 whole-model 우회를 검사한다.
    equivalence_rows = []
    for local_index, source_index in enumerate(indices[:4]):
        raw = cache["xyz"][source_index:source_index + 1].float()
        texts = [cache["texts"][source_index]]
        standard = predict(raw, texts)
        with patch.object(PartFieldEncoder, "normalize", staticmethod(lambda xyz: xyz.float())):
            bypass = predict(normalized[local_index:local_index + 1], texts)
        difference = np.abs(standard - bypass)
        saved_difference = np.abs(standard[0] - baseline[source_index])
        equivalence_rows.append(dict(scene_id=cache["items"][source_index]["scene_id"],
                                     mean_abs_diff=float(difference.mean()), max_abs_diff=float(difference.max()),
                                     fresh_vs_cached_b0_mean=float(saved_difference.mean()),
                                     fresh_vs_cached_b0_max=float(saved_difference.max())))
    passed = all(row["mean_abs_diff"] <= 0.01 and row["max_abs_diff"] <= 0.1 for row in equivalence_rows)
    equivalence = dict(passed=passed, gate_mean=0.01, gate_max=0.1, initial_decoder_max_diff=initial_diff,
                       rows=equivalence_rows,
                       caveat="기존 B0는 half feature cache를 사용하므로 fresh vs cached 차이는 별도 기록")
    dump(out / "normalization_equivalence.json", equivalence)
    if not passed:
        raise RuntimeError("전체 장면 정규화 우회 동등성검증 실패. 진단 결과를 해석하면 안 됩니다.")
    rows = []
    for subject in subjects:
        i, mask = subject["scene_index"], subject["point_mask"]
        rows.append(metric_row(subject, "isolated_standard", as_numpy(cache["teacher"][i])[mask]))
        rows.append(metric_row(subject, "full_scene", baseline[i][mask]))
    groups = defaultdict(list)
    for subject in subjects:
        groups[len(subject["gt"])].append(subject)
    for control in CONTROLS[1:3]:
        done = 0
        with patch.object(PartFieldEncoder, "normalize", staticmethod(lambda xyz: xyz.float())):
            for npoints, group in sorted(groups.items()):
                for start in range(0, len(group), args.batch_size):
                    batch = group[start:start + args.batch_size]
                    coordinates = torch.stack([subject[control] for subject in batch])
                    prediction = predict(coordinates, [subject["text"] for subject in batch])
                    rows.extend(metric_row(subject, control, pred) for subject, pred in zip(batch, prediction))
                    done += len(batch)
                    if done % 32 == 0 or done == len(subjects):
                        print(f"{LABELS[control]}: {done}/{len(subjects)} 물체", flush=True)
    summaries, paired = aggregate(rows)
    dump(out / "object_records.json", rows)
    dump(out / "paired_comparisons.json", paired)
    summary = dict(selection=selection, n_target_object_rows=len(subjects), n_raw_metric_rows=len(rows),
                   units="0~1", aggregation="동일 target-object 점 범위의 AUC/aIoU; 객체평균과 family paired 차이",
                   controls=LABELS, summary=summaries, normalization_equivalence=equivalence,
                   limitations=[
                       "표준 추론의 자동 정규화를 의도적으로 우회한 원인 진단이며 새로운 방법의 성능이 아님",
                       "원래 Affogato benchmark가 아닌 category 제약 LASO 합성 pilot",
                       "②는 장면에서의 크기만 유지하고 target bbox 중심을 0으로 이동",
                       "③은 원래 장면 정규화 좌표를 그대로 유지한 단독 target 입력",
                       "③→④는 다른 물체 점과 point 수·attention 문맥이 함께 추가되는 변화",
                       "target마다 계산하므로 pooled target AUC와 직접 수치 비교하지 않음",
                       "부분표본에서 양성이 사라진 물체의 AUC/aIoU는 null 및 유효 수 제외",
                       "접촉 배치는 극점이 일치하는 합성 경계로 실제 물리·가림을 재현하지 않음",
                       "apart/touching 및 2/4 조건은 family를 공유하므로 독립 표본으로 통계적 확신을 과장하지 않음",
                   ])
    dump(out / "summary.json", summary)
    plot_summaries(summaries, out)
    dump(out / "completed.json", dict(elapsed_seconds=time.time() - started,
                                      n_scenes=len(indices), n_target_objects=len(subjects), gpu_uuid=GPU_UUID))
    print(json.dumps(json_safe(summaries), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
