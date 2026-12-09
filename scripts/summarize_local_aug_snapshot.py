"""고정한 Espresso snapshot의 local/증강 비교를 한 번 읽고 한국어로 요약한다.

학습, GPU 접근, 모델 로딩을 하지 않는다. 실행 중인 로그의 마지막 부분 행과
아직 없는 파일을 허용하며, 결과 완료는 status.done과 최종 검증 자료로 확인한다.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import tempfile


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT / "runs/local_aug_finetuned_20261207_2133"
DEFAULT_REPORT = PROJECT / "doc/local_aug_finetuned_comparison_20261207.md"
SETTINGS = ("seen", "unseen")
ARMS = ("control", "local_aug", "aug", "local")
ARM_LABELS = {
    "control": "추가 학습 baseline",
    "aug": "증강만",
    "local": "local feature만",
    "local_aug": "local feature + 증강",
}
CONDITIONS = ("clean", "rotate_z_m45", "rotate_z45", "rotate_x45", "rotate_x_m45", "anisotropic_train")
METRICS = ("aIoU", "AUC", "SIM", "MAE")


def read_json(path, warnings):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        warnings.append(f"{path}: 읽기 실패 ({type(exc).__name__})")
        return None
    if not isinstance(value, dict):
        warnings.append(f"{path}: JSON object 형식이 아님")
        return None
    return value


def read_rows(path, warnings):
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except (OSError, UnicodeError) as exc:
        warnings.append(f"{path}: 읽기 실패 ({type(exc).__name__})")
        return []
    rows = []
    lines = content.splitlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            # append 중인 마지막 부분 행은 다음 갱신에서 다시 읽는다.
            if index != len(lines) - 1 or content.endswith("\n"):
                warnings.append(f"{path}: {index + 1}행 JSON 형식 오류")
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def metrics(record):
    if not isinstance(record, dict):
        return None
    if all(finite(record.get(key)) for key in METRICS):
        return {key: float(record[key]) for key in METRICS} | ({"n": record["n"]} if "n" in record else {})
    for key in ("overall", "validation", "metrics", "val", "best_validation", "best", "selected_validation"):
        found = metrics(record.get(key))
        if found is not None:
            return found
    return None


def epoch(record, default=None):
    if not isinstance(record, dict):
        return default
    for key in ("epoch", "selected_epoch", "best_epoch", "completed_epochs", "training_epoch"):
        if finite(record.get(key)):
            return record[key]
    return default


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    # 호출이 겹쳐도 서로의 임시 파일을 덮어쓰지 않는다.
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def snapshot_setting(selection, setting):
    values = selection.get("settings", selection)
    return values.get(setting, {}) if isinstance(values, dict) else {}


def run_summary(root, setting, arm, snapshot, warnings):
    directory = root / "runs" / f"{setting}_{arm}"
    status = read_json(directory / "status.json", warnings) or {}
    protocol = read_json(directory / "protocol.json", warnings) or {}
    initial = read_json(directory / "initial_val.json", warnings)
    final = read_json(directory / "final_val.json", warnings)
    failure = read_json(directory / "failure.json", warnings)
    rows = read_rows(directory / "val_log.jsonl", warnings)
    initial_metrics, final_metrics = metrics(initial), metrics(final)
    valid_rows = [(row, metrics(row)) for row in rows]
    valid_rows = [(row, value) for row, value in valid_rows if value is not None]
    candidates = [(0, initial_metrics)] if initial_metrics is not None else []
    candidates.extend((epoch(row), value) for row, value in valid_rows if epoch(row) is not None)
    # 동률이면 초기 모델, 다음으로 빠른 epoch를 선택해 학습 효과를 부풀리지 않는다.
    best_epoch, best_metrics = max(candidates, key=lambda pair: (pair[1]["aIoU"], -pair[0])) if candidates else (None, None)
    completed_epochs = max((epoch(row, 0) for row, _ in valid_rows), default=0)
    current_epoch = epoch(status, completed_epochs)
    config = protocol.get("config", protocol)
    target = config.get("epochs", 12) if isinstance(config, dict) else 12
    target = int(target) if finite(target) and target > 0 else 12
    state = str(status.get("state", status.get("status", status.get("phase", status.get("stage", ""))))).lower()
    failed = bool(failure) or state in {"failed", "failure", "error"} or bool(status.get("error"))
    expected_epochs = set(range(1, target + 1))
    recorded_epochs = {int(epoch(row)) for row, _ in valid_rows if epoch(row) is not None}
    final_n_ok = final_metrics is not None and final_metrics.get("n") == 1215
    completed = status.get("done") is True and expected_epochs.issubset(recorded_epochs) and final_n_ok and not failed
    if failed:
        label = "실패"
    elif completed:
        label = "완료"
    elif status.get("done") is True:
        label = "종료 표시 있음 · 최종 자료 확인 필요"
    elif not directory.exists():
        label = "시작 대기 · 출력 디렉터리 없음"
    elif state in {"stopped", "interrupted", "cancelled"}:
        label = "중단"
    elif status or rows:
        label = "진행 중"
    else:
        label = "출력 디렉터리 있음 · 상태 기록 대기"
    if completed and final_metrics is not None:
        # 최종 파일은 실제 선택 checkpoint 재평가 결과이며 미세한 수치 변동을 보존한다.
        selected = final.get("selected_epoch", final.get("best_epoch", epoch(final, best_epoch)))
        if finite(selected):
            best_epoch = selected
        best_metrics = final_metrics
    initial_delta = best_metrics["aIoU"] - initial_metrics["aIoU"] if best_metrics and initial_metrics else None
    initial_effect = "초기 모델이 최고 · clean validation 개선 없음" if best_epoch == 0 else None
    return {
        "setting": setting, "arm": arm, "label": ARM_LABELS[arm], "directory": str(directory),
        "source_epoch": snapshot.get("selected_epoch"), "source_checkpoint_sha256": snapshot.get("checkpoint_sha256"),
        "status": label, "state": state, "done": completed, "reported_done": status.get("done") is True,
        "current_epoch": current_epoch, "completed_epochs": completed_epochs, "target_epochs": target,
        "initial_val": initial_metrics, "initial_cache_parity": initial.get("cache_parity") if initial else None,
        "initial_decoder_sha256": protocol.get("initial_decoder_sha256"),
        "best_val": best_metrics, "best_epoch": best_epoch,
        "delta_initial_aIoU_pp": initial_delta, "delta_control_aIoU_pp": None,
        "effect_note": initial_effect, "final_val": final_metrics,
        "failure": failure or status.get("error"), "status_record": status,
    }


def collect(root):
    warnings = []
    protocol = read_json(root / "protocol.json", warnings) or {}
    selection = read_json(root / "snapshot_selection.json", warnings) or {}
    pipeline = read_json(root / "pipeline_status.json", warnings) or {}
    for setting in SETTINGS:
        setting_status = read_json(root / f"pipeline_status_{setting}.json", warnings)
        if setting_status is not None:
            pipeline[setting] = setting_status
    rows, cache_rows = [], []
    for setting in SETTINGS:
        snapshot = snapshot_setting(selection, setting)
        setting_rows = [run_summary(root, setting, arm, snapshot, warnings) for arm in ARMS]
        control = setting_rows[0]["best_val"]
        for row in setting_rows:
            if control and row["best_val"]:
                row["delta_control_aIoU_pp"] = row["best_val"]["aIoU"] - control["aIoU"]
            row["delta_control_is_final"] = row["done"] and setting_rows[0]["done"]
        rows.extend(setting_rows)
        for split, conditions in (("train", CONDITIONS), ("val", ("clean",))):
            for condition in conditions:
                directory = root / "cache" / setting / f"{split}_{condition}"
                metadata = read_json(directory / "complete.json", warnings)
                ready = metadata is not None and (directory / "features.npy").is_file()
                cache_rows.append({"setting": setting, "split": split, "condition": condition,
                                   "ready": ready, "directory": str(directory),
                                   "state": "완료" if ready else "생성 중·자료 확인 필요" if directory.exists() else "대기"})
    return {"updated_at": datetime.now().astimezone().isoformat(), "root": str(root),
            "all_done": all(row["done"] for row in rows), "test_used": False,
            "protocol": protocol, "snapshot_selection": selection, "pipeline_status": pipeline,
            "runs": rows, "cache": cache_rows, "warnings": warnings}


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def number(value, digits=3, sign=False):
    return f"{value:+.{digits}f}" if finite(value) and sign else f"{value:.{digits}f}" if finite(value) else "—"


def link(path, label, report):
    return f"[{label}]({Path(os.path.relpath(path, report.parent)).as_posix()})"


def render(summary, report):
    root = Path(summary["root"])
    lines = ["# 미세조정 Espresso에 local feature와 증강 적용", "", f"갱신: {summary['updated_at']}", "",
             "현재 고정한 최고 validation checkpoint에서 4개 조건을 같은 예산으로 추가 학습하는 비교임. "
             "기존 50에폭 전체 미세조정 실행과 별개이며, 여기서는 PartField와 text encoder를 고정하고 "
             "decoder 및 해당 조건의 local adapter만 학습함. 이 표의 수치는 모두 validation임.", "",
             "모든 결과 검증 완료." if summary["all_done"] else "진행 중인 비교임. 완료되지 않은 조건의 최고값과 차이는 잠정 수치임.", "",
             "| 설정 | 고정한 원본 epoch | 원본 val aIoU ↑ | AUC ↑ | SIM ↑ | MAE ↓ |",
             "|---|---:|---:|---:|---:|---:|"]
    for setting in SETTINGS:
        snapshot = snapshot_setting(summary["snapshot_selection"], setting)
        value = metrics(snapshot.get("selected_validation")) or {}
        lines.append(f"| {setting} | {cell(snapshot.get('selected_epoch', '—'))} | "
                     f"{number(value.get('aIoU'))} | {number(value.get('AUC'))} | {number(value.get('SIM'))} | {number(value.get('MAE'), 6)} |")
    lines.extend(["", "원본 표는 선정 당시 online 평가임. 아래 비교는 새 캐시로 다시 평가한 초기 모델을 공통 기준으로 삼음. "
                  "같은 checkpoint라도 추출 batch와 수치 정밀도 때문에 아주 작은 차이가 생길 수 있음.", "",
                  "| 설정 | 조건 | 원본 epoch | 추가 학습 epoch | 최고 epoch | 최고 val aIoU ↑ | AUC ↑ | SIM ↑ | MAE ↓ | Δ 추가학습 baseline | Δ 초기 모델 | 상태 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
    for row in summary["runs"]:
        value = row["best_val"] or {}
        lines.append(f"| {row['setting']} | {row['label']} | {cell(row['source_epoch'] if row['source_epoch'] is not None else '—')} | "
                     f"{number(row['current_epoch'], 2)}/{row['target_epochs']} | {cell(row['best_epoch'] if row['best_epoch'] is not None else '—')} | "
                     f"{number(value.get('aIoU'))} | {number(value.get('AUC'))} | {number(value.get('SIM'))} | {number(value.get('MAE'), 6)} | "
                     f"{number(row['delta_control_aIoU_pp'], sign=True)} | {number(row['delta_initial_aIoU_pp'], sign=True)} | {row['status']} |")
    lines.extend(["", "aIoU·AUC·SIM은 %, Δ는 aIoU %p임. MAE는 원래 단위임. "
                  "Δ 추가학습 baseline은 같은 설정의 control 최고값 대비 차이이고, Δ 초기 모델은 같은 실행의 캐시 기반 0에폭 평가 대비 차이임. "
                  "control과 비교 조건이 모두 완료되어야 최종 차이로 해석함.", ""])
    for row in summary["runs"]:
        if row["effect_note"]:
            lines.append(f"- {row['setting']} / {row['label']}: {row['effect_note']}.")
    lines.extend(["", "## 동일하게 유지하는 비교 조건", "",
                  "- 설정별 동일 snapshot에서 12에폭 추가 학습, seed 42, global batch 64, BCE+Dice, AdamW, LR 1e-4, weight decay 1e-3, 1에폭 warmup 후 cosine schedule임.",
                  "- Seen은 LASO train 16,120쌍, unseen은 11,558쌍 전체를 사용함. 학습 질문은 Question1~14에서 epoch별 결정적으로 선택하고, validation 1,215쌍은 Question0을 사용함.",
                  "- control은 기존 decoder 추가 학습, aug는 geometry 증강 추가, local은 8·24개 이웃을 사용하는 zero-init residual adapter 추가, local_aug는 둘을 결합함.",
                  "- 증강 분포는 clean 50%, z축 -45°·+45°, x축 +45°·-45°, 축별 크기 (1.2, 1, 0.85) 변환 각각 10%임. 샘플·epoch별로 결정적으로 선택하고 변환된 xyz에서 현재 PartField feature를 다시 추출함. 이전 batch 단위 선택과는 구분함.",
                  "- 0에폭 초기 모델도 후보에 포함하고 clean validation aIoU로 checkpoint를 선택함. 초기 모델이 최고이면 추가 학습의 clean 성능 개선 증거가 없는 것으로 기록함.",
                  "- 이번 비교에는 합성 장면, scene loss, teacher 보존, anchor가 없음. 이전 local_aug 전체 학습 recipe와 구분하는 단일 물체 ablation임.",
                  "- Test는 읽거나 방법 선택에 사용하지 않음. 50에폭 실행의 최종 checkpoint가 달라지면 최종 확인 실험은 그 가중치를 공통 출발점으로 다시 수행함.", "",
                  "## 캐시와 실행 상태", "", "| 설정 | Train feature 완료 | Val clean feature |", "|---|---:|---|"])
    for setting in SETTINGS:
        rows = [row for row in summary["cache"] if row["setting"] == setting]
        train = [row for row in rows if row["split"] == "train"]
        val = next(row for row in rows if row["split"] == "val")
        lines.append(f"| {setting} | {sum(row['ready'] for row in train)}/{len(train)} | {val['state']} |")
    if summary["pipeline_status"]:
        lines.extend(["", "기존 50에폭 학습과 GPU를 공유하는 실행 관리자의 최신 상태임. 상세 명령과 PID는 JSON에 보존함.", "",
                      "| 설정 | 물리 GPU | 현재 단계 | 작업 완료/등록 | 최근 갱신 |", "|---|---:|---|---:|---|"])
        pipeline = summary["pipeline_status"]
        pipeline_rows = [(setting, pipeline[setting]) for setting in SETTINGS if isinstance(pipeline.get(setting), dict)]
        if not pipeline_rows:
            pipeline_rows = [(str(pipeline.get("setting", "공통")), pipeline)]
        for setting, item in pipeline_rows:
            jobs = item.get("jobs", [])
            jobs = jobs if isinstance(jobs, list) else []
            completed_jobs = sum(isinstance(job, dict) and job.get("state") in {"complete", "completed"} for job in jobs)
            lines.append(f"| {cell(setting)} | {cell(item.get('gpu', '—'))} | "
                         f"{cell(item.get('stage', item.get('state', '기록 참조')))} | {completed_jobs}/{len(jobs)} | "
                         f"{cell(item.get('updated_at', '—'))} |")
    lines.extend(["", "## 실행 자료", "",
                  "- " + link(root / "snapshot_selection.json", "고정한 checkpoint 선정 기록", report),
                  "- " + link(root / "summary.json", "현재 비교 JSON", report)])
    for row in summary["runs"]:
        directory = Path(row["directory"])
        available = [(name, title) for name, title in (("protocol.json", "설정"), ("initial_val.json", "초기 평가"),
                                                     ("val_log.jsonl", "검증 기록"), ("final_val.json", "최종 평가"))
                     if (directory / name).is_file()]
        if available:
            lines.append(f"- {row['setting']} / {row['label']}: " + " · ".join(link(directory / name, title, report) for name, title in available))
    if summary["warnings"]:
        lines.extend(["", "읽기 상태 확인 사항:", ""])
        lines.extend(f"- {cell(warning)}" for warning in summary["warnings"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--report", "--out", dest="report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--once", action="store_true", help="한 번 갱신 후 종료; 기본 동작도 동일함")
    args = parser.parse_args(argv)
    root, report = args.root.resolve(), args.report.resolve()
    if not root.is_dir():
        parser.error(f"실험 root가 없음: {root}")
    summary = collect(root)
    atomic_text(root / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    atomic_text(report, render(summary, report))
    print(json.dumps({"updated_at": summary["updated_at"], "all_done": summary["all_done"],
                      "completed_runs": sum(row["done"] for row in summary["runs"]),
                      "total_runs": len(summary["runs"]), "report": str(report),
                      "warnings": len(summary["warnings"])}, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    main()
