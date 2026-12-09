"""LASO 원본 크기 장면의 실제 입력·voxel 좌표 및 예측을 비교한다."""
from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
import textwrap

os.environ.setdefault("MPLCONFIGDIR", "/tmp/affordance_raw_scene_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_rgb
import numpy as np

from render_scene_rule_preview import CMAP, INK, PALETTE, SUB, basis, font, normals

ROOT = Path(__file__).resolve().parents[1]
VIEW = (.28, .35, .89)
CLASS_KO = {"mug": "컵", "bag": "가방", "chair": "의자"}


def load_npz(path, run):
    path = Path(path)
    if not path.is_absolute():
        path = run / path
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def projected_limits(arrays, include_cube=False):
    _, right, up = basis(VIEW)
    xyz = list(arrays)
    if include_cube:
        xyz.append(np.array(list(itertools.product((-1, 1), repeat=3))))
    xy = np.concatenate(xyz) @ np.stack([right, up], axis=1)
    lo, hi = xy.min(0), xy.max(0)
    pad = np.maximum((hi - lo) * .065, .12)
    return ((lo[0] - pad[0], hi[0] + pad[0]), (lo[1] - pad[1], hi[1] + pad[1]))


def cube(axis):
    _, right, up = basis(VIEW)
    proj = np.stack([right, up], axis=1)
    vertices = np.array(list(itertools.product((-1., 1.), repeat=3)))
    for a, b in itertools.combinations(vertices, 2):
        if np.count_nonzero(a != b) == 1:
            xy = np.stack([a, b]) @ proj
            axis.plot(xy[:, 0], xy[:, 1], color="#9AABB9", linewidth=.9,
                      linestyle=(0, (3, 3)), alpha=.9, zorder=0)


def draw(axis, xyz, labels, limits, values=None, show_cube=False, shade=True):
    view, right, up = basis(VIEW)
    xy = xyz @ np.stack([right, up], axis=1)
    order = np.argsort(xyz @ view, kind="stable")
    if values is None:
        colors = np.array([to_rgb(PALETTE[int(i) % len(PALETTE)]) for i in labels])
        if shade:
            ns = normals(xyz, labels)
            ns = np.where((ns @ view)[:, None] < 0, -ns, ns)
            light = .72 * view + .6 * up - .34 * right
            light /= np.linalg.norm(light)
            colors *= (.7 + .3 * np.clip(ns @ light, 0, 1))[:, None]
    else:
        colors = CMAP(np.clip(values, 0, 1))[:, :3]
    if show_cube:
        cube(axis)
    axis.scatter(*xy[order].T, c=colors[order], s=8, linewidths=0, rasterized=True)
    axis.set(xlim=limits[0], ylim=limits[1], aspect="equal")
    axis.set_axis_off()


def get_geometry(results, geometry_id):
    geoms = results["geometries"]
    if isinstance(geoms, list):
        return next(g for g in geoms if g["geometry_id"] == geometry_id)
    return geoms[geometry_id]


def voxel_fraction(diag):
    voxels = diag.get("voxel", diag.get("voxels", []))
    if isinstance(voxels, dict):
        voxels = list(voxels.values())
    first = next((x for x in voxels if x.get("r", x.get("resolution")) == 32), voxels[0] if voxels else {})
    return float(first.get("clamped_fraction", float("nan")))


def geometry_panel(results, run, out, layout):
    geoms = [get_geometry(results, f"{family}_{layout}") for family in ("K2", "K3")]
    data = [load_npz(g["npz_file"], run) for g in geoms]
    keys = ["preserved_xyz", "normalized_xyz", "preserved_voxel32_xyz"]
    limits = projected_limits([d[k] for d in data for k in keys], include_cube=True)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.subplots_adjust(left=.055, right=.985, top=.77, bottom=.20, hspace=.4, wspace=.035)
    layout_ko = {"near": "가까운 배치", "touch": "접촉 배치", "far": "떨어진 배치"}[layout]
    fig.text(.055, .958, f"크기를 유지해 합치면 모델 안에서 어떻게 처리될까?  |  {layout_ko}",
             fontsize=22, weight="bold", color=INK, va="top")
    fig.text(.055, .895, "물체마다 원본 LASO 2,048점 유지 · 배치는 이동만 적용 · 모든 칸의 좌표 배율 동일", fontsize=13, color=SUB)
    titles = ["① 원본 크기 유지 입력", "② 장면 전체 축소 입력", "③ ①의 실제 첫 voxel 좌표"]
    desc = ["장면 중심 이동만 적용", "가장 긴 변을 1.8로 정규화", "해상도 32 · clamp와 round 적용"]
    for j in range(3):
        x = np.mean(axes[0, j].get_position().intervalx)
        fig.text(x, .835, titles[j], ha="center", fontsize=16, weight="bold", color=INK)
        fig.text(x, .802, desc[j], ha="center", fontsize=11, color=SUB)
    for i, (g, d) in enumerate(zip(geoms, data)):
        for j, key in enumerate(keys):
            draw(axes[i, j], d[key], d["object_index"], limits, show_cube=True, shade=j != 2)
        pos = axes[i, 0].get_position()
        n = int(g["n_objects"])
        label = "컵 + 가방" if n == 2 else "컵 + 가방 + 의자"
        fig.text(.055, pos.y1 + .018, f"물체 {n}개 / {2048*n:,}점  ·  {label}", fontsize=12, weight="bold", color=INK)
        diag = g["diagnostics"]
        for j, mode in enumerate(("preserved", "normalized", "preserved")):
            axpos = axes[i, j].get_position()
            x = np.mean(axpos.intervalx)
            frac = float(diag[mode]["outside_cube_fraction"]) if j < 2 else voxel_fraction(diag[mode])
            note = f"[-1, 1] 밖의 점: {100*frac:.1f}%" if j < 2 else f"voxel 경계로 제한된 점: {100*frac:.1f}%"
            fig.text(x, axpos.y0 - .02, note, ha="center", fontsize=11,
                     color="#B34532" if frac > 0 else SUB)
    for i, label in enumerate(("컵", "가방", "의자")):
        fig.text(.06 + i*.09, .151, f"● {label}", color=PALETTE[i], fontsize=12)
    fig.text(.40, .151, "점선 상자: 좌표 [-1, 1]³ 범위", color=SUB, fontsize=11)
    fig.text(.055, .094, "점은 삭제되지 않음. 범위를 벗어나면 voxel 경로의 좌표가 경계로 제한되어, 서로 다른 점들이 같은 위치에 몰릴 수 있음.",
             fontsize=12, color=INK)
    fig.text(.055, .049, "③은 실제 첫 voxel 경로의 좌표를 시각화한 것임. 모델 전체가 이 찌그러진 점군으로 바뀌는 것은 아니며 point 경로도 함께 존재함.",
             fontsize=11, color=SUB)
    filename = out / f"coordinate_check_{layout}.png"
    fig.savefig(filename, dpi=150, facecolor="white")
    plt.close(fig)
    return filename


def find_case(results, family, layout, cls, affordance):
    return next(c for c in results["cases"] if c["family"] == family and c["layout"] == layout
                and c["target_class"] == cls and c["affordance"] == affordance)


def prediction_panel(results, run, out, split, layout="near"):
    selected = [find_case(results, "K3", layout, cls, aff)
                for cls, aff in (("mug", "grasp"), ("bag", "lift"), ("chair", "sit"))]
    data = [load_npz(c["prediction_file"], run) for c in selected]
    assert all(np.array_equal(data[0]["preserved_xyz"], d["preserved_xyz"]) for d in data[1:])
    limits = projected_limits([data[0]["preserved_xyz"]])
    fig, axes = plt.subplots(3, 4, figsize=(20, 14))
    fig.subplots_adjust(left=.045, right=.985, top=.80, bottom=.13, hspace=.59, wspace=.025)
    layout_ko = {"near": "가까운 배치", "touch": "접촉 배치", "far": "떨어진 배치"}[layout]
    fig.text(.045, .965, f"원본 크기 장면 baseline 비교  |  {split} · 물체 3개 · {layout_ko}",
             fontsize=23, color=INK, weight="bold", va="top")
    fig.text(.045, .918, "기존 단일 물체 checkpoint 그대로 사용 · 추가 학습 없음 · 동일 LASO Question0 · 전체 6,144점", fontsize=13, color=SUB)
    for j, label in enumerate(("물체 형태", "정답 GT", "장면 전체 축소", "크기 유지 · 축소 안 함")):
        x = np.mean(axes[0, j].get_position().intervalx)
        fig.text(x, .864, label, fontsize=16, color=INK, weight="bold", ha="center")
    for i, (case, d) in enumerate(zip(selected, data)):
        pos = axes[i, 0].get_position()
        en = textwrap.fill(case["query_en"], width=155)
        fig.text(.05, pos.y1 + .032, en, fontsize=10.7, color=SUB, va="bottom")
        fig.text(.05, pos.y1 + .008, case["query_ko"], fontsize=13, weight="bold", color=INK, va="bottom")
        values = [None, d["gt"], d["pred_normalized"], d["pred_preserved"]]
        for j, v in enumerate(values):
            draw(axes[i, j], d["preserved_xyz"], d["object_index"], limits, values=v)
        for j, mode in ((2, "normalized"), (3, "preserved")):
            m = case["metrics"][mode]
            p = axes[i, j].get_position()
            label = f"대상 aIoU {m['target']['aIoU']:.2f}%  /  장면 aIoU {m['scene']['aIoU']:.2f}%"
            fig.text(np.mean(p.intervalx), p.y0 - .017, label, ha="center", fontsize=10.7, color=INK)
    for i, label in enumerate(("컵", "가방", "의자")):
        fig.text(.05 + .08*i, .087, f"● {label}", color=PALETTE[i], fontsize=11)
    cax = fig.add_axes([.69, .086, .23, .012])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0,1), cmap=CMAP), cax=cax,
                      orientation="horizontal", ticks=[0,.5,1])
    cb.ax.tick_params(labelsize=9)
    fig.text(.45, .086, "GT·예측: 회색 0 → 빨강 1", color=SUB, fontsize=10)
    fig.text(.045, .042, "비교하기 쉽도록 네 열 모두 동일한 원본 크기 좌표에 색을 표시함. 실제 모델 입력의 크기는 두 예측 조건에서 다름.",
             color=SUB, fontsize=11)
    fig.text(.045, .017, "대상 aIoU: 장면 전체 입력 후 질문 대상의 2,048점만 채점 / 장면 aIoU: 주변 물체의 오탐까지 포함하여 모든 점 채점",
             color=SUB, fontsize=10.5)
    filename = out / f"predictions_{split}_{layout}.png"
    fig.savefig(filename, dpi=150, facecolor="white")
    plt.close(fig)
    return filename


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT/"runs/raw_scale_scene_20261208")
    parser.add_argument("--out", type=Path, default=ROOT/"doc/raw_scale_scene_20261208")
    parser.add_argument("--splits", nargs="+", default=["seen", "unseen"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    font()
    made = []
    for split in args.splits:
        result = json.loads((args.run / split / "results.json").read_text())
        if not made:
            for layout in ("near", "touch"):
                made.append(geometry_panel(result, args.run / split, args.out, layout))
        for layout in ("near", "touch"):
            made.append(prediction_panel(result, args.run / split, args.out, split, layout))
    print(json.dumps({"images": [str(p) for p in made]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
