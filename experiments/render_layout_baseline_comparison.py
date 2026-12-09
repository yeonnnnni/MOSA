"""동일한 세 물체의 일렬·꺾인 배치 baseline 예측을 비교한다."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import textwrap

os.environ.setdefault("MPLCONFIGDIR", "/tmp/affordance_layout_comparison_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_rgb
import numpy as np

from render_scene_rule_preview import CMAP, INK, PALETTE, SUB, basis, font, normals

ROOT = Path(__file__).resolve().parents[1]
VIEW = (.65, .45, .60)
GAPS = {"touch": "접촉", "near": "가까움", "far": "떨어짐"}
QUERIES = (("mug", "grasp"), ("bag", "lift"), ("chair", "sit"))


def load_data(case, root):
    path = Path(case["prediction_file"])
    if not path.is_absolute():
        path = root / path
    with np.load(path, allow_pickle=False) as stream:
        return {key: stream[key] for key in stream.files}


def prepared(data):
    xyz = data["normalized_xyz"]
    labels = data["object_index"]
    view, right, up = basis(VIEW)
    xy = xyz @ np.stack([right, up], axis=1)
    order = np.argsort(xyz @ view, kind="stable")
    ns = normals(xyz, labels)
    ns = np.where((ns @ view)[:, None] < 0, -ns, ns)
    light = .72 * view + .6 * up - .34 * right
    light /= np.linalg.norm(light)
    colors = np.array([to_rgb(PALETTE[int(i)]) for i in labels])
    colors *= (.7 + .3 * np.clip(ns @ light, 0, 1))[:, None]
    return dict(xy=xy, order=order, colors=colors)


def shared_limits(preps):
    xy = np.concatenate([p["xy"] for p in preps])
    lo, hi = xy.min(0), xy.max(0)
    # 모든 패널에서 같은 좌표 배율을 유지한다.
    center = (lo + hi) / 2
    span = max(hi - lo) * 1.12
    return ((center[0] - span/2, center[0] + span/2),
            (center[1] - span/2, center[1] + span/2))


def draw(ax, prep, limits, values=None):
    colors = prep["colors"] if values is None else CMAP(np.clip(values, 0, 1))[:, :3]
    order = prep["order"]
    ax.scatter(*prep["xy"][order].T, c=colors[order], s=6.8, linewidths=0,
               rasterized=True)
    ax.set(xlim=limits[0], ylim=limits[1], aspect="equal")
    ax.set_axis_off()


def find_case(results, layout, gap, cls, affordance):
    return next(c for c in results["cases"] if c["layout"] == layout
                and c["gap_key"] == gap and c["target_class"] == cls
                and c["affordance"] == affordance)


def prediction_panel(results, root, output, setting, gap):
    cases = [[find_case(results, layout, gap, cls, aff) for layout in ("line3", "bend3")]
             for cls, aff in QUERIES]
    data = [[load_data(c, root) for c in pair] for pair in cases]
    preps = [prepared(d) for d in data[0]]
    for pair in data[1:]:
        for j, d in enumerate(pair):
            np.testing.assert_array_equal(d["normalized_xyz"], data[0][j]["normalized_xyz"])
    limits = shared_limits(preps)
    fig, axes = plt.subplots(3, 6, figsize=(26, 18))
    fig.subplots_adjust(left=.035, right=.985, top=.740, bottom=.160,
                        hspace=.64, wspace=.025)
    ratio = cases[0][0]["gap_ratio"]
    fig.text(.035, .968, f"일렬과 꺾인 배치의 baseline 비교  |  {setting} · {GAPS[gap]}",
             fontsize=26, color=INK, weight="bold", va="top")
    fig.text(.035, .925, f"같은 세 물체 · 같은 checkpoint · LASO Question0 원문 · 물체당 2,048점 / 총 6,144점 · 간격 d = {ratio:g}D",
             fontsize=13.5, color=SUB)
    fig.text(.035, .892, "장면 전체 최장변을 1.8로 정규화 · 모든 칸은 실제 모델 입력 좌표를 같은 시점과 축 배율로 표시",
             fontsize=13, color=SUB)
    for j, title in enumerate(("물체 형태", "정답 GT", "baseline 예측", "물체 형태", "정답 GT", "baseline 예측")):
        pos = axes[0, j].get_position()
        fig.text(np.mean(pos.intervalx), .819, title, ha="center", fontsize=15,
                 weight="bold", color=INK)
    for start, end, title in ((0, 2, "일렬 배치"), (3, 5, "꺾인 배치")):
        left = axes[0, start].get_position().x0
        right = axes[0, end].get_position().x1
        fig.text((left + right)/2, .851, title, ha="center", fontsize=20,
                 color=INK, weight="bold")
    for row, (case_pair, data_pair) in enumerate(zip(cases, data)):
        rowpos = axes[row, 0].get_position()
        query = textwrap.fill(case_pair[0]["query_en"], width=190)
        fig.text(.04, rowpos.y1 + .038, query, fontsize=12, color=SUB, va="bottom")
        fig.text(.04, rowpos.y1 + .010, case_pair[0]["query_ko"], fontsize=14,
                 color=INK, weight="bold", va="bottom")
        for j, (case, d) in enumerate(zip(case_pair, data_pair)):
            for k, values in enumerate((None, d["gt"], d["pred"])):
                draw(axes[row, j*3+k], preps[j], limits, values)
            p = axes[row, j*3+2].get_position()
            fig.text(np.mean(p.intervalx), p.y0-.015,
                     f"장면 aIoU {case['metrics']['aIoU']:.2f}%", ha="center", color=INK,
                     fontsize=12, weight="bold")
            fig.text(np.mean(p.intervalx), p.y0-.035,
                     f"대상 aIoU {case['target_metrics']['aIoU']:.2f}%", ha="center",
                     color=SUB, fontsize=11)
    for i, label in enumerate(("컵", "가방", "의자")):
        fig.text(.04+i*.065, .091, f"● {label}", fontsize=12, color=PALETTE[i])
    fig.text(.30, .091, "GT·예측: 회색 0 → 빨강 1", fontsize=11.5, color=SUB)
    cax = fig.add_axes([.59, .091, .31, .012])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=CMAP), cax=cax,
                      orientation="horizontal", ticks=[0, .5, 1])
    cb.ax.tick_params(labelsize=10)
    fig.text(.035, .050, "배치를 바꾸면 정규화 후 물체의 크기와 위치도 함께 달라짐. 배치 자체만의 효과를 분리한 실험은 아님.",
             fontsize=12, color=SUB)
    fig.text(.035, .025, "그림은 컵 잡기·가방 들기·의자 앉기 3개 질문. 수치 요약에는 컵 담기까지 총 4개 질문을 포함함. 장면 점수는 주변 물체 오탐까지 반영함.",
             fontsize=11.5, color=SUB)
    path = output / f"predictions_{setting}_{gap}.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def summary_panel(results_by_setting, output):
    settings = list(results_by_setting)
    fig, axes = plt.subplots(1, len(settings), figsize=(15, 6), squeeze=False)
    fig.subplots_adjust(left=.07, right=.97, top=.74, bottom=.24, wspace=.20)
    fig.text(.07, .945, "배치·간격에 따른 장면 전체 aIoU", fontsize=22, weight="bold", color=INK)
    fig.text(.07, .876, "각 막대: 같은 세 형상의 4개 LASO 질문 평균 · 기존 baseline 그대로 평가 · 추가 학습 없음", fontsize=12, color=SUB)
    colors = ["#537B95", "#D57743"]
    width = .33
    plot_maxima = []
    for axis, setting in zip(axes[0], settings):
        result = results_by_setting[setting]
        for i, layout in enumerate(("line3", "bend3")):
            means = []
            for gap in GAPS:
                selected = [c for c in result["cases"] if c["layout"] == layout and c["gap_key"] == gap]
                assert len(selected) == 4
                means.append(np.mean([c["metrics"]["aIoU"] for c in selected]))
            bars = axis.bar(np.arange(3)+(i-.5)*width, means, width,
                            color=colors[i], label=("일렬", "꺾인 배치")[i])
            axis.bar_label(bars, labels=[f"{v:.2f}" for v in means], padding=4, fontsize=11)
        axis.set_title(setting, fontsize=16, color=INK, weight="bold")
        axis.set_xticks(np.arange(3), list(GAPS.values()), fontsize=12)
        axis.set_ylabel("장면 aIoU (%)", fontsize=12)
        ymax = max(p.get_height() for p in axis.patches)
        plot_maxima.append(ymax)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#DFE3E7", linewidth=.7)
        axis.set_axisbelow(True)
        axis.legend(frameon=False, fontsize=11)
    for axis in axes[0]:
        axis.set_ylim(0, max(5, max(plot_maxima)*1.3))
    fig.text(.07, .12, "배치 변경은 정규화 후 크기·위치 변화도 포함함. 같은 세 형상의 진단 결과이며 전체 LASO 성능은 아님.", fontsize=12, color=SUB)
    path = output / "scene_aiou_summary.png"
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT/"runs/layout_baseline_comparison_20261208")
    parser.add_argument("--out", type=Path, default=ROOT/"doc/layout_baseline_comparison_20261208")
    parser.add_argument("--settings", nargs="+", default=["seen", "unseen"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    font()
    paths, results = [], {}
    for setting in args.settings:
        results[setting] = json.loads((args.run/setting/"results.json").read_text())
        for gap in GAPS:
            paths.append(prediction_panel(results[setting], args.run/setting, args.out, setting, gap))
    paths.append(summary_panel(results, args.out))
    print(json.dumps({"images": [str(p) for p in paths]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
