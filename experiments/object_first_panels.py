"""접촉 장면의 객체 선분리 예측과 기존 예측을 같은 시점으로 비교한다."""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from skimage.color import deltaE_ciede2000, rgb2lab
import torch

from .plot_scene_results import _font
from .scene_metrics import sample_metrics


ROOT = Path(__file__).resolve().parents[1]
BASE_RUN = ROOT / "runs/architecture_overnight"
DEFAULT_RESULTS = ROOT / "runs/object_first_laso"
DEFAULT_OUTPUT = ROOT / "doc/object_first_laso_panels"
PREDICTION_KEYS = ("whole", "gt_split", "learned_split")
VIEWS = (("정면", (0, 0, 1)), ("사선", (.32, .46, .83)))
CLASS_KO = {
    "bag": "가방", "bed": "침대", "bottle": "병", "bowl": "그릇", "chair": "의자",
    "clock": "시계", "dishwasher": "식기세척기", "display": "모니터", "door": "문",
    "earphone": "이어폰", "faucet": "수도꼭지", "hat": "모자", "keyboard": "키보드",
    "knife": "칼", "laptop": "노트북", "microwave": "전자레인지", "mug": "머그컵",
    "refrigerator": "냉장고", "scissors": "가위", "storagefurniture": "수납 가구",
    "table": "테이블", "trashcan": "쓰레기통", "vase": "꽃병",
}
ACTION_KO = {
    "lay": "누울 때 닿는", "sit": "앉는", "support": "다른 물건을 받치는",
    "grasp": "손으로 잡는", "lift": "들어 올릴 때 잡는", "contain": "다른 물건을 담는",
    "open": "열 때 사용하는", "wrap_grasp": "손으로 감싸 쥐는", "pour": "내용물을 따르는 데 사용하는",
    "move": "옮길 때 잡는", "display": "정보를 표시하는", "push": "밀 때 사용하는",
    "pull": "당길 때 사용하는", "listen": "소리를 듣는 데 사용하는", "wear": "몸에 착용하는",
    "press": "누르는", "cut": "자르는 데 사용하는", "stab": "찌르는 데 사용하는",
}
SCORE_COLORS = LinearSegmentedColormap.from_list(
    "gray_to_red",
    [(0, "#b4b8bd"), (.20, "#b9a4a8"), (.45, "#d4757c"), (.70, "#cc3e4c"), (1, "#981529")],
)
INSTANCE_COLORS = (
    "#0072b2", "#df7618", "#632a9c", "#009772", "#d5468b", "#af2525",
    "#184343", "#c5a526", "#4ea7d6", "#805438", "#a6bd44", "#556294",
)


def korean_query(item):
    target = item.get("target_class")
    action = ACTION_KO.get(item.get("affordance"))
    if target in CLASS_KO and action:
        return f"각 {CLASS_KO[target]}에서 {action} 부위를 가리키세요."
    if action:
        return f"{action} 부위를 가리키세요."
    return ""


def instance_overlap(labels, object_index):
    predicted_ids, predicted = np.unique(labels, return_inverse=True)
    _, existing = np.unique(object_index, return_inverse=True)
    assigned = labels >= 0
    overlap = np.zeros((len(predicted_ids), existing.max() + 1), dtype=int)
    np.add.at(overlap, (predicted[assigned], existing[assigned]), 1)
    overlap = overlap[predicted_ids >= 0]
    gt_counts = np.bincount(existing)
    predicted_counts = overlap.sum(axis=1)
    union = predicted_counts[:, None] + gt_counts[None, :] - overlap
    similarity = overlap / union
    row, col = linear_sum_assignment(similarity, maximize=True)
    mean_iou = similarity[row, col].sum() / max(len(overlap), len(gt_counts))
    merged = np.any(((overlap / gt_counts) >= .5).sum(axis=1) > 1)
    return len(overlap), len(gt_counts), float(mean_iou), bool(merged)


def select_cases(cache, scene_indices, scores, split_labels, limit):
    cases = []
    for position, index in enumerate(scene_indices):
        item = cache["items"][index]
        if item["layout"] != "touching":
            continue
        gt = np.asarray(cache["gt"][index])
        if not np.any(gt >= .5):
            continue
        object_index = np.asarray(item["object_index"])
        targets = np.asarray(cache["target_mask"][index])
        aiou = [sample_metrics(scores[key][position], gt, object_index, targets)["scene_aiou"]
                for key in PREDICTION_KEYS]
        predicted, actual, match_iou, merged = instance_overlap(split_labels[index], object_index)
        cases.append({"position": position, "index": int(index), "scene_id": item["scene_id"],
                      "whole": aiou[0], "gt_split": aiou[1], "learned_split": aiou[2],
                      "delta": aiou[2] - aiou[0], "gt_delta": aiou[1] - aiou[0],
                      "instance_gap": aiou[1] - aiou[2], "n_predicted": predicted, "n_actual": actual,
                      "instance_iou": match_iou, "merged": merged})

    selections = (
        (lambda c: c["delta"] > 0, lambda c: c["delta"], "예측 분리로 가장 개선"),
        (lambda c: c["delta"] < 0, lambda c: -c["delta"], "예측 분리로 가장 하락"),
        (lambda c: c["merged"], lambda c: c["instance_gap"], "한 그룹에 여러 객체가 합쳐진 사례"),
        (lambda c: c["n_predicted"] == c["n_actual"] and c["instance_iou"] >= .95,
         lambda c: (c["instance_iou"], abs(c["delta"])), "예측 경계가 정답과 가까운 사례"),
        (lambda c: c["gt_delta"] > 0, lambda c: c["gt_delta"], "정답 분리로 크게 개선"),
        (lambda c: c["instance_gap"] > 0, lambda c: c["instance_gap"], "정답·예측 경계의 성능차"),
    )
    selected = []
    seen = set()
    for eligible, rank, label in selections:
        candidates = [row for row in cases if row["index"] not in seen and eligible(row)]
        if candidates and len(selected) < limit:
            best = max(candidates, key=rank)
            selected.append(best | {"label": label})
            seen.add(best["index"])
    for case in sorted(cases, key=lambda row: -abs(row["delta"])):
        if len(selected) == limit:
            break
        if case["index"] not in seen:
            selected.append(case | {"label": "추가 접촉 사례"})
    return selected


def reference_shapes(item, xyz, source):
    if source is None:
        objects = np.asarray(item["object_index"])
        return [xyz[objects == instance] for instance in np.unique(objects)]
    clouds = []
    for j, object_id in enumerate(item["object_ids"]):
        points = np.asarray(source[object_id], dtype=np.float32)
        points = (points - item["source_centers"][j]) / item["source_scales"][j]
        transform = item["isolated_to_scene"][j]
        clouds.append(points @ transform[:3, :3].T + transform[:3, 3])
    return clouds


def shape_data(clouds):
    normals = []
    tones = []
    reference_tones = [[.67, .74, .80], [.82, .76, .68], [.68, .77, .73], [.78, .73, .80]]
    for j, points in enumerate(clouds):
        tones.append(np.broadcast_to(reference_tones[j % len(reference_tones)], points.shape))
        if len(points) <= 2:
            normals.append(np.tile([0, 0, 1.], (len(points), 1)))
            continue
        neighbors = points[cKDTree(points).query(points, k=min(18, len(points)))[1]]
        offsets = neighbors - neighbors.mean(axis=1, keepdims=True)
        covariance = np.einsum("pki,pkj->pij", offsets, offsets)
        normals.append(np.linalg.eigh(covariance)[1][:, :, 0])
    return np.concatenate(clouds), np.concatenate(normals), np.concatenate(tones)


def project(xyz, dense, direction):
    view = np.asarray(direction, dtype=float)
    view /= np.linalg.norm(view)
    right = np.cross([0, 1, 0], view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    plane = np.column_stack((right, up))
    dense_xy = dense @ plane
    center = (dense_xy.min(axis=0) + dense_xy.max(axis=0)) / 2
    order = np.argsort(xyz @ view)
    dense_order = np.argsort(dense @ view)
    return xyz[order] @ plane - center, order, dense_xy[dense_order] - center, dense_order, (view, right, up)


def group_colors(xyz, labels):
    _, groups = np.unique(labels, return_inverse=True)
    assigned = labels >= 0
    count = groups.max() + 1
    colors = np.tile([.66, .68, .71], (count, 1))
    if not assigned.any():
        return colors[groups]
    distances, neighbors = cKDTree(xyz).query(xyz, k=9)
    boundary = distances[:, 1:] <= np.quantile(distances[:, -1], .9)
    boundary &= (groups[:, None] != groups[neighbors[:, 1:]])
    boundary &= assigned[:, None] & assigned[neighbors[:, 1:]]
    graph = np.zeros((count, count), dtype=bool)
    origin = np.broadcast_to(groups[:, None], boundary.shape)[boundary]
    destination = groups[neighbors[:, 1:]][boundary]
    graph[origin, destination] = graph[destination, origin] = True

    remaining = set(np.unique(groups[assigned]).tolist())
    if len(remaining) > len(INSTANCE_COLORS):
        palette = plt.get_cmap("hsv")(np.linspace(0, 1, len(remaining), endpoint=False))[:, :3] * .8
    else:
        palette = np.array([to_rgb(color) for color in INSTANCE_COLORS])
    lab = rgb2lab(palette)
    distance = deltaE_ciede2000(lab[:, None], lab[None, :])
    used = {}
    available = set(range(len(palette)))
    size = np.bincount(groups)
    while remaining:
        vertex = max(remaining, key=lambda k: (sum(graph[k, j] for j in used), graph[k].sum(), size[k], -k))
        neighbors = [color for j, color in used.items() if graph[vertex, j]]
        nearby = neighbors or list(used.values())
        color = max(available, key=lambda k: (min(distance[k, j] for j in nearby) if nearby else 0, -k))
        colors[vertex] = palette[color]
        used[vertex] = color
        available.remove(color)
        remaining.remove(vertex)
    return colors[groups]


def render(case, cache, scores, split_labels, source, path):
    index = case["index"]
    position = case["position"]
    item = cache["items"][index]
    xyz = np.asarray(cache["xyz"][index])
    gt = (np.asarray(cache["gt"][index]) >= .5).astype(float)
    dense, normals, tones = shape_data(reference_shapes(item, xyz, source))
    views = [project(xyz, dense, direction) for _, direction in VIEWS]
    spans = np.array([np.ptp(view[2], axis=0) for view in views]).max(axis=0) * .55
    colors = group_colors(xyz, split_labels[index])
    heatmaps = [gt, *(scores[key][position] for key in PREDICTION_KEYS)]
    norm = Normalize(0, 1)

    english = fill(cache["texts"][index], width=125, break_long_words=False, break_on_hyphens=False)
    translation = korean_query(item) if source is not None else ""
    caption_offset = (.045 if not translation else 0) - .043 * english.count("\n")
    fig, axes = plt.subplots(2, 6, figsize=(18.4, 6.7))
    fig.subplots_adjust(left=.06, right=.991, bottom=.146, top=.681 + caption_offset, wspace=.05, hspace=.15)
    objects = " · ".join(CLASS_KO.get(name, name) for name in item.get("object_classes", ()) if name)
    objects = objects or f"객체 {case['n_actual']}개"
    title = f"장면 {index} · {case['label']}"
    fig.text(.061, .944, title, fontsize=24, weight="bold", va="top")
    fig.text(.941, .94, f"접촉 배치  /  {objects}", fontsize=13, ha="right", va="top", color="#405268")
    fig.text(.061, .87, english, fontsize=12, va="top", color="#405268")
    if translation:
        fig.text(.061, .819 - .043 * english.count("\n"), translation, fontsize=12, va="top", color="#405268")

    names = ["원본 형태", "정답 부위 (GT)", "기존 local_aug", "정답 객체로 분리", "예측 객체로 분리", "예측 객체 경계"]
    details = [None, None, *(f"aIoU {100*case[key]:.2f}%" for key in PREDICTION_KEYS),
               f"예측 {case['n_predicted']}개 · 실제 {case['n_actual']}개"]
    for axis, name, detail in zip(axes[0], names, details):
        center = (axis.get_position().x0 + axis.get_position().x1) / 2
        fig.text(center, .737 + caption_offset, name, ha="center", va="center", fontsize=13, weight="bold")
        if detail:
            fig.text(center, .695 + caption_offset, detail, ha="center", va="center", fontsize=10, color="#405268")

    for row, ((view_name, _), (points, order, dense_xy, dense_order, basis)) in enumerate(zip(VIEWS, views)):
        view, right, up = basis
        facing = np.where((normals @ view)[:, None] < 0, -normals, normals)
        brightness = .56 + .44 * np.clip(facing @ (.74 * view + .56 * up - .36 * right), 0, 1)
        row_axes = axes[row]
        row_axes[0].scatter(*dense_xy.T, c=(tones * brightness[:, None])[dense_order], s=4.6, linewidths=0)
        for axis, heatmap in zip(row_axes[1:5], heatmaps):
            axis.scatter(*points.T, c=heatmap[order], cmap=SCORE_COLORS, norm=norm, s=6.5, linewidths=0)
        row_axes[5].scatter(*points.T, c=colors[order], s=6.5, linewidths=0)
        y0, y1 = row_axes[0].get_position().intervaly
        fig.text(.041, (y0 + y1) / 2, view_name, fontsize=11, ha="right", va="center")
        for axis in row_axes:
            axis.set(xlim=(-spans[0], spans[0]), ylim=(-spans[1], spans[1]), aspect="equal")
            axis.set_axis_off()

    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=SCORE_COLORS),
                       cax=fig.add_axes((.34, .071, .35, .015)), orientation="horizontal",
                       ticks=np.linspace(0, 1, 5))
    bar.set_label("부위 점수", fontsize=10, labelpad=1)
    bar.ax.tick_params(labelsize=9, length=3)
    legend = "같은 색은 같은 예측 객체"
    if np.any(split_labels[index] < 0):
        legend += "\n회색은 미할당 점"
    fig.text(.914, .082, legend, ha="center", va="center", fontsize=10, color="#405268")
    temporary = path.with_name(f".{path.name}")
    fig.savefig(temporary, dpi=180, facecolor="white", metadata={"Title": title, "Scene ID": item["scene_id"]})
    temporary.replace(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--scene-cache", type=Path, default=BASE_RUN / "cache/test_clean.pt")
    parser.add_argument("--shape-source", choices=("laso", "sampled"), default="laso",
                        help="기준 열에 LASO 원본 물체 또는 장면 입력 점을 사용합니다")
    parser.add_argument("--limit", type=int, default=6)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit은 1 이상이어야 합니다")

    _font()
    cache = torch.load(args.scene_cache, map_location="cpu", weights_only=False, mmap=True)
    labels = np.load(args.results_dir / "split_test.npy", mmap_mode="r")
    with np.load(args.results_dir / "predictions_test.npz") as archive:
        scene_indices = archive["scene_indices"]
        scores = {key: archive[key] for key in PREDICTION_KEYS}
    gt_shape = tuple(cache["gt"].shape)
    if labels.shape != gt_shape:
        raise ValueError("객체 분할 배열의 크기가 test 장면과 다릅니다")
    if (scene_indices.ndim != 1 or not len(scene_indices) or not np.issubdtype(scene_indices.dtype, np.integer)
            or min(scene_indices) < 0 or max(scene_indices) >= gt_shape[0]
            or len(np.unique(scene_indices)) != len(scene_indices)):
        raise ValueError("예측에 저장된 장면 인덱스를 확인하세요")
    for key, values in scores.items():
        if values.shape != (len(scene_indices), gt_shape[1]) or not np.isfinite(values).all() \
                or (values < 0).any() or (values > 1).any():
            raise ValueError(f"{key} 예측은 같은 점 순서의 유한한 0~1 점수 배열이어야 합니다")
    cases = select_cases(cache, scene_indices, scores, labels, args.limit)
    if not cases:
        raise ValueError("정답 부위가 있는 접촉 장면을 찾지 못했습니다")
    source = None
    if args.shape_source == "laso":
        with (ROOT / "data/LASO_dataset/objects_test.pkl").open("rb") as stream:
            source = {str(key): value for key, value in pickle.load(stream).items()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        filename = f"scene_{case['index']:04d}.png"
        render(case, cache, scores, labels, source, args.out_dir / filename)
        case["file"] = str(args.out_dir / filename)
    summary = json.dumps(cases, ensure_ascii=False, indent=2) + "\n"
    summary_path = args.out_dir / "index.json"
    temporary = summary_path.with_name(f".{summary_path.name}")
    temporary.write_text(summary, encoding="utf-8")
    temporary.replace(summary_path)
    print(summary, end="")


if __name__ == "__main__":
    main()
