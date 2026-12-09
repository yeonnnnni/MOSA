"""장면 실험의 scalar 결과와 점별 예측을 PNG/PDF로 저장한다. GPU는 사용하지 않는다."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np

try:
    from .scene_metrics import summarize_records, paired_comparisons, json_safe
except ImportError:
    from scene_metrics import summarize_records, paired_comparisons, json_safe


def _font():
    available = {font.name for font in font_manager.fontManager.ttflist}
    # 시스템 TTC의 첫 face가 JP로 표시되어도 한글 glyph가 포함되어 있다.
    for family in ("Noto Sans CJK KR", "Noto Sans KR", "NanumGothic", "Malgun Gothic", "Noto Sans CJK JP"):
        if family in available:
            plt.rcParams["font.family"] = family
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


def load_records(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        records = json.loads(path.read_text())
        if isinstance(records, dict):
            records = records["records"]
    if not isinstance(records, list):
        raise ValueError("input must be a record list or a dictionary with a records list")
    return records


def save_summary_plots(records, out_dir):
    """조건별 sample mean plot과 summary/paired JSON을 저장한다."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    korean = _font()
    summary = summarize_records(records)
    paired = paired_comparisons(records)
    payload = {"aggregation": "sample_mean", "units": "fraction_0_to_1", "summary": summary, "paired": paired}
    (out_dir / "scene_metrics_summary.json").write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    if not summary:
        return payload
    methods = sorted({row["method"] for row in summary}, key=lambda name: (("B0", "B1", "M1").index(name) if name in ("B0", "B1", "M1") else 99, name))
    conditions = sorted({(row["n_objects"], row["layout"]) for row in summary})
    lookup = {(row["method"], row["n_objects"], row["layout"]): row for row in summary}
    panels = [
        ("target_auc", "정답 물체 내부 AUC ↑", "Target AUC (higher is better)"),
        ("scene_auc", "전체 장면 AUC ↑", "Scene AUC (higher is better)"),
        ("non_target_point_positive_rate", "비표적 양성 점 비율 ↓", "Non-target positive-point rate (lower is better)"),
        ("target_auc_drop", "단독 대비 AUC 하락 ↓", "AUC drop from isolated target (lower is better)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    width = 0.8 / len(methods)
    x = np.arange(len(conditions))
    for ax, (metric, kr, en) in zip(axes.flat, panels):
        any_valid = False
        for index, method in enumerate(methods):
            values = [lookup.get((method, *condition), {}).get(metric) for condition in conditions]
            values = np.array([float(value) if value is not None else np.nan for value in values])
            counts = [lookup.get((method, *condition), {}).get(f"{metric}_n_valid", 0) for condition in conditions]
            locations = x - 0.4 + width / 2 + index * width
            bars = ax.bar(locations, values, width, label=method)
            for bar, value, count in zip(bars, values, counts):
                if np.isfinite(value):
                    any_valid = True
                    ax.annotate(f"{value:.3f}\nn={count}", (bar.get_x() + bar.get_width() / 2, value),
                                xytext=(0, 4 if value >= 0 else -20), textcoords="offset points",
                                ha="center", fontsize=7)
        ax.set_title(kr if korean else en)
        ax.set_xticks(x, [f"{number} / {layout}" for number, layout in conditions])
        ax.set_xlabel("물체 수 / 배치" if korean else "Objects / layout")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        if metric == "non_target_point_positive_rate":
            finite_rates = [row[metric] for row in summary if row.get(metric) is not None]
            ax.set_ylim(0, max(0.01, max(finite_rates, default=0) * 1.4))
        elif metric != "target_auc_drop":
            ax.set_ylim(0, 1.12)
        else:
            ax.axhline(0, color="black", linewidth=0.7)
            ax.margins(y=0.25)
        if not any_valid:
            ax.text(0.5, 0.5, "유효 샘플 없음" if korean else "No valid samples", transform=ax.transAxes, ha="center")
    axes[0, 0].legend()
    fig.suptitle("장면 실험: 샘플별 지표의 평균" if korean else "Scene experiment: mean of per-sample metrics")
    for suffix in ("png", "pdf"):
        fig.savefig(out_dir / f"scene_metrics.{suffix}", dpi=180)
    plt.close(fig)
    return payload


def save_qualitative(xyz, gt, pred_by_method, out, *, title=None, max_points=8192):
    """GT와 방법별 예측을 같은 0~1 색 범위의 위/옆 시점으로 저장한다.

    pred_by_method는 {방법명: 길이 N 점수} 사전이다. 임의의 min-max 보정은 하지 않는다.
    최대 점 수를 넘으면 모든 패널에서 같은 점 index를 균등 선택한다.
    """
    xyz = np.asarray(xyz, dtype=float)
    gt = np.asarray(gt, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or gt.shape != (len(xyz),) or not len(xyz):
        raise ValueError("xyz must be non-empty (N,3), gt must be (N,)")
    if not np.isfinite(xyz).all():
        raise ValueError("xyz must be finite")
    if max_points < 1:
        raise ValueError("max_points must be positive")
    maps = {"GT": gt, **{name: np.asarray(pred, dtype=float) for name, pred in pred_by_method.items()}}
    for name, scores in maps.items():
        if scores.shape != (len(xyz),) or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError(f"{name}: scores must be finite (N,) values in [0,1]")
    korean = _font()
    selection = np.linspace(0, len(xyz) - 1, min(max_points, len(xyz)), dtype=int)
    points = xyz[selection]
    center = (xyz.min(axis=0) + xyz.max(axis=0)) / 2
    radius = max(float(np.ptp(xyz, axis=0).max()) / 2, 1e-4) * 1.05
    fig = plt.figure(figsize=(9, 3.1 * len(maps)), constrained_layout=True)
    axes = []
    norm = Normalize(vmin=0, vmax=1)
    for row, (name, scores) in enumerate(maps.items()):
        for column, (elev, azim, kr, en) in enumerate(((90, -90, "위", "top"), (15, -70, "옆", "side"))):
            ax = fig.add_subplot(len(maps), 2, 2 * row + column + 1, projection="3d")
            ax.scatter(*points.T, c=scores[selection], cmap="viridis", norm=norm, s=3, depthshade=False)
            for dimension, setter in enumerate((ax.set_xlim, ax.set_ylim, ax.set_zlim)):
                setter(center[dimension] - radius, center[dimension] + radius)
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=elev, azim=azim)
            ax.set_axis_off()
            ax.set_title(f"{name} / {kr if korean else en}")
            axes.append(ax)
    fig.colorbar(ScalarMappable(norm=norm, cmap="viridis"), ax=axes, shrink=0.6,
                 label="부위 점수" if korean else "Affordance score")
    if title:
        fig.suptitle(title)
    out = Path(out)
    if not out.suffix:
        out = out.with_suffix(".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return str(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, help="JSON 또는 JSONL scalar records")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    save_summary_plots(load_records(args.records), args.out_dir)


if __name__ == "__main__":
    main()
