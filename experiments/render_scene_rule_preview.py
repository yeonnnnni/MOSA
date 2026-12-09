"""물체당 2,048점 장면 설계를 검토하는 정답·형태 패널. 모델 추론은 하지 않는다."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/affordance_scene_preview_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
PALETTE = ["#167FAD", "#D77B20", "#8755B0", "#209A70"]
KO = {"mug": "머그컵", "bag": "가방", "chair": "의자", "keyboard": "키보드"}
LAYOUTS = [("far", "떨어짐", "간격 0.75"), ("near", "가까움", "간격 0.10"),
           ("touch", "접촉", "간격 0.00")]
CMAP = LinearSegmentedColormap.from_list("preview_gt", ["#bfc4ca", "#d18f91", "#d8393d", "#b20e26"])
INK, SUB = "#20334B", "#5E7085"


def font():
    path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font_manager.fontManager.addfont(path)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=path).get_name(),
                         "axes.unicode_minus": False, "font.size": 11})


def basis(direction=(.28, .35, .89)):
    view = np.asarray(direction, dtype=float)
    view /= np.linalg.norm(view)
    right = np.cross([0., 1., 0.], view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    return view, right, up


def normals(points, labels):
    result = np.zeros_like(points)
    for label in np.unique(labels):
        ix = np.flatnonzero(labels == label)
        x = points[ix]
        nn = cKDTree(x).query(x, k=min(18, len(x)))[1]
        v = x[nn] - x[nn].mean(1, keepdims=True)
        result[ix] = np.linalg.eigh(np.einsum("nki,nkj->nij", v, v))[1][:, :, 0]
    return result


def load(scene, run):
    path = Path(scene["npz_file"])
    if not path.is_absolute():
        path = run / path
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def gt(data):
    return data["gt"] if "gt" in data else data["heatmap"]


def objects_label(scene):
    parts = []
    for i, obj in enumerate(scene["objects"]):
        if isinstance(obj, str):
            cls = obj
        else:
            cls = obj.get("class", obj.get("category", obj.get("class_name", "")))
        label = KO.get(cls.lower(), cls)
        if cls.lower() == "mug":
            label += " A" if i == 0 else " B"
        parts.append(label)
    return parts


def draw(axis, data, limits, colored=False, direction=(.28, .35, .89)):
    xyz, labels = data["xyz"], data["object_index"]
    view, right, up = basis(direction)
    plane = np.stack([right, up], axis=1)
    xy = xyz @ plane
    order = np.argsort(xyz @ view)
    if colored:
        ns = normals(xyz, labels)
        facing = np.where((ns @ view)[:, None] < 0, -ns, ns)
        light = .72 * view + .60 * up - .34 * right
        light /= np.linalg.norm(light)
        shade = .68 + .32 * np.clip(facing @ light, 0, 1)
        colors = np.array([to_rgb(PALETTE[int(i) % 4]) for i in labels]) * shade[:, None]
    else:
        colors = CMAP(Normalize(0, 1)(gt(data)))[:, :3]
    axis.scatter(*xy[order].T, c=colors[order], s=6.0, linewidths=0, rasterized=True)
    axis.set(xlim=limits[0], ylim=limits[1], aspect="equal")
    axis.set_axis_off()


def shared_limits(datasets, direction=(.28, .35, .89)):
    _, right, up = basis(direction)
    xy = np.concatenate([d["xyz"] @ np.stack([right, up], axis=1) for d in datasets])
    lo, hi = xy.min(0), xy.max(0)
    pad = np.maximum((hi - lo) * .045, .10)
    return ((lo[0] - pad[0], hi[0] + pad[0]), (lo[1] - pad[1], hi[1] + pad[1]))


def family_panel(rows, run, out, family):
    selected = [next(s for s in rows if s["family"] == family and s["layout"] == layout
                     and s["target_class"] == "mug" and s["affordance"] == "grasp")
                for layout, _, _ in LAYOUTS]
    datasets = [load(s, run) for s in selected]
    limits = shared_limits(datasets)
    scene = selected[0]
    k = len(scene["objects"])
    n_targets = int(np.unique(datasets[0]["object_index"][datasets[0]["target_mask"].astype(bool)]).size)
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    fig.subplots_adjust(left=.065, right=.985, bottom=.165, top=.72, wspace=.04, hspace=.15)
    fig.text(.065, .963, f"예시 {family}  |  물체 {k}개 · 정답 물체 {n_targets}개", fontsize=23,
             color=INK, weight="bold", va="top")
    fig.text(.985, .957, f"물체마다 2,048점  /  전체 {2048*k:,}점", fontsize=12,
             color=SUB, ha="right", va="top")
    fig.text(.065, .895, scene["query_en"], fontsize=12, color=SUB)
    fig.text(.065, .849, scene["query_ko"], fontsize=16, color=INK, weight="bold")
    for j, ((_, title, detail), data) in enumerate(zip(LAYOUTS, datasets)):
        mid = np.mean(axes[0, j].get_position().intervalx)
        fig.text(mid, .785, title, ha="center", fontsize=17, weight="bold", color=INK)
        fig.text(mid, .748, detail, ha="center", fontsize=11, color=SUB)
        draw(axes[0, j], data, limits, colored=True)
        draw(axes[1, j], data, limits, colored=False)
    for row, label in enumerate(["물체 구분", "정답 GT"]):
        mid = np.mean(axes[row, 0].get_position().intervaly)
        fig.text(.056, mid, label, ha="right", va="center", fontsize=12, color=INK, weight="bold")
    for i, label in enumerate(objects_label(scene)):
        fig.text(.075 + i * .12, .125, f"● {label}", color=PALETTE[i], fontsize=11)
    cax = fig.add_axes([.63, .124, .30, .014])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=CMAP), cax=cax, orientation="horizontal",
                      ticks=[0, .5, 1])
    cb.ax.tick_params(labelsize=9, length=2)
    cb.set_label("LASO 원본 GT 점수 · 회색 0 → 빨강 1", fontsize=10, labelpad=3)
    fig.text(.065, .062, "같은 물체·같은 질문·같은 점·같은 GT를 유지하고, 간격만 변경한 예시임.",
             color=INK, fontsize=12)
    fig.text(.065, .027, "간격은 물체 반경을 1로 맞춘 좌표의 검토용 값임. 접촉은 표면 점 정렬이며 실제 가림·물리는 미구현. 모델 예측이 아님.",
             color=SUB, fontsize=10)
    fig.savefig(out / f"family_{family}_layouts.png", dpi=150, facecolor="white")
    plt.close(fig)


def query_panel(rows, run, out):
    conditions = [("mug", "grasp"), ("mug", "contain"), ("bag", "lift"), ("chair", "sit")]
    selected = [next(s for s in rows if s["family"] == "B" and s["layout"] == "near"
                     and (s["target_class"], s["affordance"]) == condition) for condition in conditions]
    datasets = [load(s, run) for s in selected]
    assert all(np.array_equal(datasets[0]["xyz"], d["xyz"]) for d in datasets)
    limits = shared_limits(datasets)
    fig, axes = plt.subplots(2, 2, figsize=(17, 10))
    fig.subplots_adjust(left=.055, right=.98, bottom=.13, top=.75, hspace=.44, wspace=.10)
    fig.text(.055, .96, "같은 장면에서 질문만 바꾸면?", fontsize=24, color=INK, weight="bold", va="top")
    fig.text(.055, .898, "머그컵 A + 가방 + 의자 + 키보드  |  전체 8,192점 · 배치와 점 순서는 네 칸 모두 동일", fontsize=13, color=SUB)
    for ax, s, d in zip(axes.flat, selected, datasets):
        pos = ax.get_position()
        fig.text(pos.x0, pos.y1 + .055, s["query_en"], fontsize=9.1, color=SUB)
        fig.text(pos.x0, pos.y1 + .025, s["query_ko"], fontsize=13, color=INK, weight="bold")
        draw(ax, d, limits)
    cax = fig.add_axes([.60, .069, .32, .014])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=CMAP), cax=cax, orientation="horizontal", ticks=[0,.5,1])
    cb.ax.tick_params(labelsize=9)
    fig.text(.055, .076, "회색 → 빨강: 원본 정답 점수 0 → 1", fontsize=11, color=INK)
    fig.text(.055, .025, "질문에 따른 정답 변화 예시임. 물체 이름이 다른 대상은 GT 0이며, 모델 예측 결과가 아님.", fontsize=11, color=SUB)
    fig.savefig(out / "same_scene_queries.png", dpi=150, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/scene_rule_preview_20261208")
    parser.add_argument("--out", type=Path, default=ROOT / "doc/scene_rule_preview_20261208")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    font()
    manifest = json.loads((args.run / "manifest.json").read_text())
    scenes = manifest["scenes"]
    for family in ("A", "B", "C"):
        family_panel(scenes, args.run, args.out, family)
    query_panel(scenes, args.run, args.out)
    print(json.dumps({"output": str(args.out), "images": sorted(p.name for p in args.out.glob("*.png"))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
