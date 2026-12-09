#!/usr/bin/env python3
"""LASO seen/unseen의 PartField 고정/미세조정 진행을 실제 기록만으로 비교한다.

같은 epoch의 validation 네 지표와 경과시간에 따른 aIoU를 PNG/PDF로
저장한다. wall time에는 중단과 재개 사이 시간이 포함된다. 이를 설명하기
위해 train/elapsed_seconds에서 얻은 누적 경과시간 추정도 보조선으로 표시한다.
이 값은 순수 GPU 연산시간이 아니며 validation과 checkpoint 저장을 포함한다.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "runs/baseline_reproduction_20261207/espresso_seen/metrics.jsonl"
VISION = ROOT / "runs/espresso_repro_audit_20261207/vision_finetune_seen/metrics.jsonl"
OUTPUT = ROOT / "runs/espresso_repro_audit_20261207/analysis/vision_progress"
METRICS = (("aIoU", "aIoU (%) ↑"), ("AUC", "AUC (%) ↑"),
           ("SIM", "SIM (%) ↑"), ("MAE", "MAE ↓"))
COLORS = {"baseline": "#2267A6", "vision": "#D65B26"}


def number(value):
    return isinstance(value, (float, int)) and math.isfinite(value)


def timestamp(record):
    value = record.get("at")
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


@dataclass
class Snapshot:
    source: Path
    records: list[dict[str, Any]]
    validation: list[dict[str, Any]]
    started_at: datetime
    last_at: datetime
    gaps: list[dict[str, float]]
    timer_resets: int
    ignored_lines: int
    superseded_training_lines: int = 0

    @property
    def completed_epochs(self):
        return max((row["epoch"] for row in self.validation), default=0)

    @property
    def observed_train_epoch(self):
        values = [row.get("train/epoch", row.get("epoch")) for row in self.records
                  if "train/elapsed_seconds" in row]
        return max(self.completed_epochs, max((float(value) for value in values if number(value)), default=0))


def snapshot(source: Path) -> Snapshot:
    records, ignored = [], 0
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            ignored += 1
            continue
        if not isinstance(row, dict) or timestamp(row) is None:
            ignored += 1
            continue
        records.append(row)
    # epoch checkpoint에서 재개하면 저장 이후의 일부 step을 다시 계산한다.
    # 같은 step의 이전 partial 기록을 남겨 두면 timer rollback을 초기화로 오인한다.
    latest_steps, retained, superseded = set(), [], 0
    for row in reversed(records):
        step = row.get("global_step")
        if number(row.get("train/elapsed_seconds")) and number(step):
            if step in latest_steps:
                superseded += 1
                continue
            latest_steps.add(step)
        retained.append(row)
    records = list(reversed(retained))
    training = [row for row in records if number(row.get("train/elapsed_seconds"))]
    if not training:
        raise ValueError(f"누적 학습 시간 기록이 없습니다: {source}")
    first = training[0]
    started = timestamp(first) - timedelta(seconds=first["train/elapsed_seconds"])
    anchor, offset, previous_raw, previous_logged = None, 0.0, None, 0.0
    gaps, validation, resets = [], {}, 0
    for row in records:
        at = timestamp(row)
        wall = (at - started).total_seconds()
        raw = row.get("train/elapsed_seconds")
        if number(raw):
            if previous_raw is not None and raw < previous_raw - 1e-4:
                offset += previous_raw
                resets += 1
            logged = offset + raw
            if anchor is not None:
                excluded = (at - anchor["at"]).total_seconds() - (logged - previous_logged)
                if excluded > 30:
                    gaps.append(dict(start_seconds=wall - excluded, end_seconds=wall,
                                     omitted_seconds=excluded))
            anchor = dict(at=at, logged_seconds=logged)
            previous_raw, previous_logged = raw, logged
        epoch = row.get("epoch")
        if not number(epoch) or not all(number(row.get(f"val/{key}")) for key, _ in METRICS):
            continue
        if anchor is None:
            raise ValueError(f"validation 이전 학습 시간 기록이 없습니다: {source}")
        # validation 행에는 elapsed가 없어서 직전 학습 행의 timer에 실제 시차를 더한다.
        # 중단 사이를 보간하거나 관측하지 않은 성능을 만들어내지 않는다.
        logged = anchor["logged_seconds"] + (at - anchor["at"]).total_seconds()
        validation[int(epoch)] = dict(epoch=int(epoch), wall_seconds=wall,
                                      logged_seconds=logged, at=at.isoformat(),
                                      **{key: row[f"val/{key}"] for key, _ in METRICS})
    return Snapshot(source, records, sorted(validation.values(), key=lambda row: row["epoch"]),
                    started, timestamp(records[-1]), gaps, resets, ignored, superseded)


def snapshot_summary(data: Snapshot):
    rows = data.validation
    return dict(source=str(data.source), last_record_at=data.last_at.isoformat(),
                first_training_started_at=data.started_at.isoformat(), records=len(data.records),
                validation_epochs=data.completed_epochs, observed_train_epoch=data.observed_train_epoch,
                latest_validation=rows[-1] if rows else None,
                best_validation_aiou=max((row["aIoU"] for row in rows), default=None),
                elapsed_wall_minutes=(data.last_at - data.started_at).total_seconds() / 60,
                last_validation_wall_minutes=rows[-1]["wall_seconds"] / 60 if rows else None,
                last_validation_logged_minutes=rows[-1]["logged_seconds"] / 60 if rows else None,
                timer_gaps=data.gaps, timer_resets=data.timer_resets, ignored_lines=data.ignored_lines,
                superseded_duplicate_training_records=data.superseded_training_lines)


def plot(baseline: Snapshot, vision: Snapshot, output: Path, max_epochs=50, epoch_window=None, dpi=180,
         setting="seen", runtime_context=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    if not baseline.validation:
        raise ValueError("baseline의 완료된 validation epoch가 하나 이상 있어야 합니다.")
    zoom_end = epoch_window or min(max_epochs, max(5, vision.completed_epochs + 1))
    label_base = f"Frozen PartField: {baseline.completed_epochs}/{max_epochs} epochs evaluated"
    label_vision = f"Finetuned PartField: {vision.completed_epochs} epochs evaluated, in progress"
    if vision.completed_epochs >= max_epochs:
        label_vision = f"Finetuned PartField: {vision.completed_epochs}/{max_epochs} epochs evaluated"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(16.4, 8.4), facecolor="white")
    grid = fig.add_gridspec(2, 3, width_ratios=(1, 1, 1.37), left=0.065, right=0.98,
                           top=0.80, bottom=0.22, wspace=0.28, hspace=0.38)
    handles = []
    for index, (metric, title) in enumerate(METRICS):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        for data, color, label in ((baseline, COLORS["baseline"], label_base),
                                   (vision, COLORS["vision"], label_vision)):
            visible_rows = [row for row in data.validation if row["epoch"] <= zoom_end]
            line, = ax.plot([row["epoch"] for row in visible_rows],
                            [row[metric] for row in visible_rows], color=color,
                            linewidth=1.8, marker="o", markersize=4 if data is vision else 2.8,
                            label=label, zorder=3 if data is vision else 2)
            if index == 0:
                handles.append(line)
        visible = [row[metric] for data in (baseline, vision) for row in data.validation
                   if row["epoch"] <= zoom_end]
        if visible:
            span = max(visible) - min(visible)
            padding = max(span * 0.14, 0.001 if metric == "MAE" else 0.25)
            ax.set_ylim(min(visible) - padding, max(visible) + padding)
        ax.set_xlim(0.6, zoom_end + 0.2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Completed epoch")
        ax.grid(alpha=0.22)
    wall = fig.add_subplot(grid[:, 2])
    for data, color in ((baseline, COLORS["baseline"]), (vision, COLORS["vision"])):
        wall.plot([row["wall_seconds"] / 60 for row in data.validation],
                  [row["aIoU"] for row in data.validation], color=color, linewidth=1.9,
                  marker="o", markersize=3.7 if data is vision else 2.3)
        if data.validation:
            final = data.validation[-1]
            wall.annotate(f"epoch {final['epoch']}: {final['aIoU']:.2f}",
                          (final["wall_seconds"] / 60, final["aIoU"]), xytext=(0, 9),
                          textcoords="offset points", color=color, fontsize=9, ha="right")
    wall.plot([row["logged_seconds"] / 60 for row in baseline.validation],
              [row["aIoU"] for row in baseline.validation], color=COLORS["baseline"],
              linewidth=1.2, alpha=0.58, linestyle="--", label="Frozen: logged elapsed estimate")
    for gap in baseline.gaps:
        wall.axvspan(gap["start_seconds"] / 60, gap["end_seconds"] / 60,
                     color=COLORS["baseline"], alpha=0.08)
    if vision.validation:
        wall.plot([row["logged_seconds"] / 60 for row in vision.validation],
                  [row["aIoU"] for row in vision.validation], color=COLORS["vision"],
                  linewidth=1.2, alpha=0.58, linestyle="--", label="Finetuned: logged elapsed estimate")
    for gap in vision.gaps:
        wall.axvspan(gap["start_seconds"] / 60, gap["end_seconds"] / 60,
                     color=COLORS["vision"], alpha=0.08)
    wall.set_title("aIoU vs observed elapsed time", loc="left", fontweight="bold")
    wall.set_ylabel("Validation aIoU (%)")
    wall.set_xlabel("Wall time since training loop start (min)\nIncludes resume gap; cache preparation excluded")
    wall.grid(alpha=0.22)
    wall.legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle(f"LASO {setting} · Espresso-3D · PartField frozen vs finetuned", x=0.065,
                 y=0.96, ha="left", fontsize=18, fontweight="bold")
    local_now = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M KST")
    context = runtime_context or {}
    gpu_label = ",".join(map(str, context.get("physical_gpus", []))) or "recorded in protocol"
    fig.text(0.065, 0.902, f"Observed logs only · snapshot {local_now} · vision train progress {vision.observed_train_epoch:.2f}/{max_epochs} · GPUs {gpu_label}",
             fontsize=10, color="#444444")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.885),
               frameon=False, ncol=2, fontsize=10)
    omitted = sum(gap["omitted_seconds"] for gap in baseline.gaps) / 60
    vision_omitted = sum(gap["omitted_seconds"] for gap in vision.gaps) / 60
    pending_note = " No completed finetuned validation epoch yet." if not vision.validation else ""
    fig.text(0.065, 0.045,
             f"Epoch panels zoom to 1–{zoom_end}; only completed validation points are plotted. The time panel includes all {baseline.completed_epochs} baseline epochs.{pending_note}\n"
             f"Gaps excluded by logged timers: frozen {omitted:.2f} min, finetuned {vision_omitted:.2f} min. Shading marks gaps; dashed lines use logged timers. Replayed duplicate steps use the latest record.\n"
             "Logged elapsed includes validation/checkpoint work and is estimated at validation timestamps; it is not pure GPU compute time. No performance extrapolation.",
             fontsize=9, color="#4B4B4B", linespacing=1.6)
    for suffix in (".png", ".pdf"):
        fig.savefig(output.with_suffix(suffix), dpi=dpi, facecolor="white")
    plt.close(fig)

    by_epoch = {row["epoch"]: row for row in baseline.validation}
    comparison = [dict(epoch=row["epoch"], baseline={key: by_epoch[row["epoch"]][key] for key, _ in METRICS},
                       vision={key: row[key] for key, _ in METRICS},
                       delta_vision_minus_baseline={key: row[key] - by_epoch[row["epoch"]][key]
                                                  for key, _ in METRICS})
                  for row in vision.validation if row["epoch"] in by_epoch]
    metadata = dict(generated_at=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
                    setting=setting, runtime_context=context, epoch_window=zoom_end, max_epochs=max_epochs,
                    baseline=snapshot_summary(baseline), vision=snapshot_summary(vision),
                    same_epoch_comparison=comparison,
                    timing_notes=[
                        "wall time은 첫 train/elapsed_seconds에서 역산한 학습 루프 시작 이후의 실제 timestamp 차이입니다.",
                        "baseline wall time에는 24 epoch 이후 중단과 재개 과정의 시간이 포함됩니다. cache 준비 전 시간은 포함하지 않습니다.",
                        "누적 경과시간 보조선은 직전 train/elapsed_seconds에 validation 기록까지의 실제 시차를 더한 추정값입니다.",
                        "누적 경과시간은 검증과 checkpoint 저장을 포함하는 학습 루프 경과시간이며 순수 GPU 연산시간이 아닙니다.",
                        "timer gap은 인접 train 기록의 실제 시각 차이와 누적 timer 차이가 30초 넘게 어긋난 구간입니다. 휴지기, 재개 준비와 일부 중간평가가 포함될 수 있습니다.",
                        "checkpoint 재개로 같은 train global_step이 반복되면 최신 기록을 사용합니다. 이전 partial step의 timer rollback을 전체 timer 초기화로 합산하지 않습니다.",
                        "두 실험은 관측 시점과 실행 경로가 다르므로 wall time만으로 encoder 계산량을 단정할 수 없습니다.",
                        "부분 진행 실험의 관측하지 않은 epoch 성능은 예측하지 않습니다.",
                    ])
    output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(output_png=str(output.with_suffix(".png")), output_pdf=str(output.with_suffix(".pdf")),
                         metadata=str(output.with_suffix(".json")), baseline_epochs=baseline.completed_epochs,
                         vision_validation_epochs=vision.completed_epochs, baseline_timer_gap_minutes=omitted), ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", choices=["seen", "unseen", "both"], default="both")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--vision", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--epoch-window", type=int)
    parser.add_argument("--dpi", type=int, default=180)
    args = parser.parse_args()
    if args.setting == "both" and any((args.baseline, args.vision, args.output)):
        parser.error("사용자 지정 경로에는 --setting seen 또는 unseen을 함께 지정해야 함")
    manifest_path = ROOT / "runs/espresso_repro_audit_20261207/manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"jobs": {}}
    for setting in ("seen", "unseen") if args.setting == "both" else (args.setting,):
        baseline = args.baseline or ROOT / f"runs/baseline_reproduction_20261207/espresso_{setting}/metrics.jsonl"
        vision = args.vision or ROOT / f"runs/espresso_repro_audit_20261207/vision_finetune_{setting}/metrics.jsonl"
        output = args.output or (OUTPUT if setting == "seen" else OUTPUT.with_name("vision_progress_unseen"))
        if not vision.exists() or not vision.stat().st_size:
            print(json.dumps(dict(setting=setting, state="학습 기록 대기"), ensure_ascii=False))
            continue
        job = next((job for job in manifest["jobs"].values()
                    if Path(job["out"]).resolve() == vision.resolve().parent), {})
        context = dict(physical_gpus=job.get("gpus", [job["gpu"]] if "gpu" in job else []),
                       visible_gpu_uuids=job.get("visible_gpu_uuids", []),
                       vision_parallel_devices=job.get("vision_parallel_devices", 1),
                       validation_vision_devices=job.get("validation_vision_devices", 1))
        plot(snapshot(baseline), snapshot(vision), output, setting=setting, runtime_context=context,
             max_epochs=args.max_epochs, epoch_window=args.epoch_window, dpi=args.dpi)


if __name__ == "__main__":
    main()
