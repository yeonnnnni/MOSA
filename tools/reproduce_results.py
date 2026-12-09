#!/usr/bin/env python3
"""저장된 평가 결과에서 표와 scientific plot을 CPU로 재생성한다."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("aIoU", "AUC", "SIM", "MAE")
MAIN_DIRS = {"A": "A_{setting}", "B": "B_single_none_{setting}_s42",
             "C": "C_scene_none_{setting}", "D": "D_single_full_{setting}_s42",
             "E": "E_scene_full_{setting}_s42"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown(rows):
    keys = list(rows[0])
    def cell(value):
        if isinstance(value, float):
            return f"{value:.6f}"
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "| " + " | ".join(keys) + " |\n| " + " | ".join("---" for _ in keys) + " |\n" + "\n".join(
        "| " + " | ".join(cell(row[k]) for k in keys) + " |" for row in rows) + "\n"


def raw_mean(directory):
    with np.load(directory / "sample_metrics.npz", allow_pickle=False) as values:
        metrics = values["metrics"]
        means = np.nanmean(metrics, axis=0) * np.array([100., 100., 100., 1.])
        count = len(metrics)
    return dict(zip(METRICS, map(float, means))), count


def plot_main(rows, destination, plt):
    fig, ax = plt.subplots(figsize=(7.3, 3.7), layout="constrained")
    x = np.arange(5)
    for offset, setting, color in [(-.18, "seen", "#31688e"), (.18, "unseen", "#35b779")]:
        vals = [float(next(r["aIoU"] for r in rows if r["condition"] == m and r["setting"] == setting))
                for m in "ABCDE"]
        bars = ax.bar(x + offset, vals, .34, label=setting.title(), color=color)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set(xticks=x, xticklabels=list("ABCD") + ["E (Ours)"], ylabel="aIoU (%)", ylim=(0, 19.5))
    ax.legend(frameon=False)
    ax.set_title("Main synthetic-scene Test (14,496 samples)")
    save_figure(fig, destination / "main_A_to_E_test", plt)


def plot_local(rows, destination, plt):
    conditions = ["C", "E_scene_center_only", "E_scene_random", "E"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), sharey=True, layout="constrained")
    for ax, setting in zip(axes, ["seen", "unseen"]):
        vals = [float(next(r["aIoU"] for r in rows if r["condition"] == m and r["setting"] == setting))
                for m in conditions]
        bars = ax.bar(np.arange(4), vals, color=["#87929e", "#829dc0", "#b0bfd0", "#b52c39"])
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        ax.set(xticks=np.arange(4), xticklabels=["No local", "Center only", "Random", "E (k8+k24)"],
               title=setting.title(), ylim=(0, 18.8))
        ax.tick_params(axis="x", labelrotation=15)
    axes[0].set_ylabel("aIoU (%)")
    save_figure(fig, destination / "local_ablation_main", plt)


def plot_controls(rows, destination, plt):
    order = ["isolated", "centered", "matched", "target", "scene"]
    labels = ["Original\nsingle", "Scale-matched\nsingle", "Scale+position\nsingle",
              "Full scene\ntarget scoring", "Full scene\nall-point scoring"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4), sharey=True, layout="constrained")
    for ax, setting in zip(axes, ["seen", "unseen"]):
        for model, color in [("A", "#87929e"), ("C", "#31688e"), ("E", "#b52c39")]:
            vals = [float(next(r["aIoU"] for r in rows if r["condition"] == model
                              and r["setting"] == setting and r["input_scoring_condition"] == v)) for v in order]
            ax.plot(np.arange(5), vals, marker="o", label=model, color=color)
        ax.set(xticks=np.arange(5), xticklabels=labels, title=setting.title(), ylim=(0, 23))
        ax.tick_params(axis="x", labelsize=8)
        ax.legend(frameon=False, ncol=3)
    axes[0].set_ylabel("aIoU (%)")
    save_figure(fig, destination / "scale_position_controls", plt)


def plot_cost(rows, destination, plt, field, name, ylabel):
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6), layout="constrained")
    for i, setting in enumerate(["seen", "unseen"]):
        for j, stage in enumerate(["cached_head", "end_to_end"]):
            ax = axes[i, j]
            for offset, model, color in [(-.18, "C", "#31688e"), (.18, "E", "#b52c39")]:
                vals = [float(next(r[field] for r in rows if r["setting"] == setting
                                  and r["model"] == model and r["stage"] == stage and int(r["n_objects"]) == n))
                        for n in [2, 3]]
                bars = ax.bar(np.arange(2) + offset, vals, .34, label=model, color=color)
                ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
            ax.set(xticks=np.arange(2), xticklabels=["2 objects", "3 objects"], ylabel=ylabel,
                   title=f"{setting.title()} / " + {"cached_head": "cached features + neighbors",
                                                    "end_to_end": "PartField + head (+ online kNN)"}[stage])
            ax.margins(y=.22)
            ax.legend(frameon=False)
    save_figure(fig, destination / name, plt)


def save_figure(fig, stem, plt):
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/reproduced_results")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    source, out = args.results_root.resolve(), args.out.resolve()
    tables, figures = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    errors = []
    main_rows = []
    for setting in ["seen", "unseen"]:
        for condition in "ABCDE":
            directory = source / "main_test" / MAIN_DIRS[condition].format(setting=setting)
            original = json.loads((directory / "results.json").read_text())
            metrics, count = raw_mean(directory)
            errors += [abs(metrics[k] - original["overall"][k]) for k in METRICS]
            main_rows.append(dict(condition=condition, setting=setting,
                                  selected_epoch=original["selected_epoch"], n=count, **metrics))
    # 패키지에 보존한 결과 snapshot만 읽는다.
    for path in sorted((source / "tables").glob("*.csv")):
        rows = read_csv(path)
        write_csv(tables / path.name, rows)
        (tables / (path.stem + ".md")).write_text(markdown(rows), encoding="utf-8")
    write_csv(tables / "main_A_to_E_test.csv", main_rows)
    (tables / "main_A_to_E_test.md").write_text(markdown(main_rows), encoding="utf-8")
    local_rows = read_csv(source / "tables/local_ablation_main.csv")
    for row in local_rows:
        name = MAIN_DIRS[row["condition"]].format(setting=row["setting"]) if row["condition"] in MAIN_DIRS else f"{row['condition']}_{row['setting']}_s42"
        metrics, count = raw_mean(source / "main_test" / name)
        errors += [abs(metrics[k] - float(row[k])) for k in METRICS]
        assert count == int(row["n"])
    if max(errors, default=0) > 1e-9:
        raise RuntimeError(f"저장된 sample metric과 결과표가 일치하지 않음: {max(errors)}")
    costs = read_csv(source / "cost/cost_summary.csv")
    write_csv(tables / "cost_summary.csv", costs)
    (tables / "cost_summary.md").write_text(markdown(costs), encoding="utf-8")
    for name in ["protocol.json", "training_observed.json"]:
        shutil.copy2(source / "cost" / name, tables / ("cost_" + name))
    if not args.no_plots:
        os.environ.setdefault("MPLCONFIGDIR", str(out / ".matplotlib"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                             "axes.spines.top": False, "axes.spines.right": False})
        plot_main(main_rows, figures, plt)
        plot_local(local_rows, figures, plt)
        plot_controls(read_csv(source / "tables/scale_position_controls.csv"), figures, plt)
        plot_cost(costs, figures, plt, "wall_median_ms", "cost_latency", "Median wall time (ms)")
        plot_cost(costs, figures, plt, "peak_allocated_gib", "cost_peak_memory", "Peak allocated GPU memory (GiB)")
    report = {"done": True, "mode": "CPU; stored results only; no new inference or training",
              "main_samples_per_model": 14496, "maximum_reaggregation_absolute_error": max(errors),
              "note": "부록 count Test8490은 메인 Test14496과 다름. cost는 batch1 추론 실측이며 학습 실측시간은 동시 부하가 달랐음.",
              "outputs": {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(out.rglob("*")) if p.is_file() and p.name != "verification.json"}}
    (out / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "outputs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
