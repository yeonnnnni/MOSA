"""고정 checkpoint의 scene v3 Test 평가를 CPU에서 집계한다.

완료 표본 수와 checkpoint 식별자를 검사한 결과만 성능표에 넣는다.
Test 수치로 checkpoint나 방법을 고르지 않으며, plan 순서를 유지한다.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo


KST = ZoneInfo("Asia/Seoul")
EXPECTED_TEST_SAMPLES = 14496
METRICS = ("aIoU", "AUC", "SIM", "MAE")
STATUS_KO = {
    "complete": "완료", "running": "실행 중", "pending": "예약",
    "queued": "예약", "waiting": "대기", "blocked": "선행 작업 대기",
    "failed": "실패", "cancelled": "취소", "invalid_result": "결과 검사 실패",
    "awaiting_result": "완료 파일 대기", "unknown": "확인 필요",
}


def now():
    return datetime.now(KST)


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def atomic_text(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def resolve(root, path):
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def metric_block(block, expected_n=None):
    if not isinstance(block, dict):
        raise ValueError("지표 객체가 없음")
    n = block.get("n")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError(f"유효 표본 수 n이 잘못됨: {n!r}")
    if expected_n is not None and n != expected_n:
        raise ValueError(f"표본 수 불일치: {n} != {expected_n}")
    answer = {"n": n}
    for metric in METRICS:
        value = block.get(metric)
        maximum = 1 if metric == "MAE" else 100
        if not finite_number(value) or not 0 <= value <= maximum:
            raise ValueError(f"유효하지 않은 {metric}: {value!r}")
        answer[metric] = float(value)
    return answer


def validate_result(result, job, selection=None, selection_sha256=None):
    """불완전하거나 다른 평가를 가리키는 결과를 성능표에 섞지 않는다."""
    if not isinstance(result, dict):
        raise ValueError("결과 JSON이 객체가 아님")
    if result.get("done", result.get("finished")) is not True:
        raise ValueError("결과의 완료 표시가 없음")
    if "finished" in result and result["finished"] is not True:
        raise ValueError("finished 표시가 완료가 아님")
    if result.get("split") != "test":
        raise ValueError("Test 결과가 아님")
    if result.get("n_samples") != EXPECTED_TEST_SAMPLES:
        raise ValueError(f"n_samples가 {EXPECTED_TEST_SAMPLES}가 아님")
    if result.get("setting") != job.get("setting"):
        raise ValueError("Seen/Unseen 설정이 plan과 다름")
    expected_sha = job.get("checkpoint_sha256") or job.get("expected_checkpoint_sha256")
    actual_sha = result.get("checkpoint_sha256")
    if expected_sha and expected_sha != actual_sha:
        raise ValueError("checkpoint SHA256이 plan과 다름")
    if selection is not None:
        if not isinstance(selection, dict) or not selection.get("checkpoint_sha256"):
            raise ValueError("selection.json의 checkpoint SHA256이 없음")
        if selection.get("job_id", job.get("id")) != job.get("id"):
            raise ValueError("selection.json의 작업 id가 plan과 다름")
        for key in ("checkpoint_sha256", "setting", "selected_epoch"):
            if selection.get(key) != result.get(key):
                raise ValueError(f"결과의 {key}가 selection.json과 다름")
        if selection.get("selection_uses_test") is not False:
            raise ValueError("selection.json에서 Test 미사용 선택을 확인할 수 없음")
        if selection.get("checkpoint") and (
                Path(selection["checkpoint"]).resolve() != Path(result.get("checkpoint", "")).resolve()):
            raise ValueError("결과 checkpoint 경로가 selection.json과 다름")
        if selection.get("test_manifest_sha256") and (
                selection["test_manifest_sha256"] != result.get("manifest_sha256")):
            raise ValueError("결과 Test manifest SHA256이 selection.json과 다름")
        if selection.get("source_checkpoint_sha256") and (
                selection["source_checkpoint_sha256"] != result.get("source_checkpoint_sha256")):
            raise ValueError("결과 source checkpoint SHA256이 selection.json과 다름")
        if result.get("selection_sha256") and result["selection_sha256"] != selection_sha256:
            raise ValueError("평가 후 selection.json의 파일 SHA256이 변경됨")
    blocks = {"overall": metric_block(result.get("overall"), EXPECTED_TEST_SAMPLES)}
    group_specs = (
        ("groups", {"n2": 7248, "n3": 7248}),
        ("by_gap", {"touch": 4832, "close": 4832, "moderate": 4832}),
        ("by_n_objects_gap", {f"n{n}_{gap}": 2416 for n in (2, 3)
                               for gap in ("touch", "close", "moderate")}),
    )
    for name, expected_counts in group_specs:
        source = result.get(name)
        if source is not None:
            if not isinstance(source, dict):
                raise ValueError(f"{name}이 지표 객체가 아님")
            blocks[name] = {key: metric_block(value, expected_counts.get(key))
                            for key, value in source.items()}
    for key, count in (("heldout", 4596), ("observed", 9900)):
        if result.get(key) is not None:
            blocks[key] = metric_block(result[key], count)
    return blocks


def state_mapping(value):
    if not isinstance(value, dict):
        return {}
    jobs = value.get("jobs", value)
    if isinstance(jobs, list):
        return {str(row.get("id", row.get("job_id"))): row for row in jobs if isinstance(row, dict)}
    return jobs if isinstance(jobs, dict) else {}


def parse_time(value):
    if finite_number(value):
        return datetime.fromtimestamp(value, KST)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed.replace(tzinfo=KST) if parsed.tzinfo is None else parsed.astimezone(KST)
        except ValueError:
            return None
    return None


def progress_fields(progress, queue, timestamp):
    if not isinstance(progress, dict):
        progress = {}
    started = parse_time(queue.get("started_at", progress.get("started_at")))
    completed = progress.get("completed_samples", progress.get("n_completed_samples"))
    total = progress.get("total_samples", progress.get("n_samples"))
    if not finite_number(completed) or not finite_number(total) or total <= 0 or not 0 <= completed <= total:
        completed, total = None, None
    elapsed = progress.get("elapsed_seconds")
    if not finite_number(elapsed) or elapsed < 0:
        elapsed = max(0, (timestamp - started).total_seconds()) if started else None
    remaining = None
    eta = None
    # 초기화의 영향이 큰 첫 표본만으로 종료 시각을 추정하지 않는다.
    if (completed is not None and total is not None and completed >= min(256, total * .05)
            and completed < total and elapsed is not None and elapsed >= 10):
        remaining = elapsed * (total - completed) / completed
        eta = (timestamp + timedelta(seconds=remaining)).isoformat()
    return dict(started_at=started.isoformat() if started else queue.get("started_at"),
                finished_at=queue.get("finished_at"), completed_samples=completed,
                total_samples=total, elapsed_seconds=elapsed,
                remaining_seconds_estimate=remaining, eta_kst_estimate=eta,
                phase=progress.get("phase"), progress_updated_at=progress.get("updated_at"))


def validation_reference(root, job):
    """별도 참고 표에 넣을 완료 full Val만 읽으며 Test 선택에는 쓰지 않는다."""
    if not job.get("source_run"):
        return None
    path = resolve(root, job["source_run"]) / "results.json"
    source = read_json(path)
    if not isinstance(source, dict):
        return None
    full = source.get("full_validation") or source.get("final_full_validation")
    if not isinstance(full, dict) or not isinstance(full.get("overall"), dict):
        return None
    try:
        values = metric_block(full["overall"], 7290)
    except ValueError:
        return None
    return dict(result_file=str(path), **values)


def collect(root):
    timestamp = now()
    plan = read_json(root / "plan.json")
    if not isinstance(plan, dict) or not isinstance(plan.get("jobs"), list):
        raise ValueError("plan.json에 jobs 목록이 필요함")
    states = state_mapping(read_json(root / "queue_state.json", {}))
    rows, cache_rows, errors = [], [], []
    seen_ids = set()
    for job in plan["jobs"]:
        identifier = str(job["id"])
        if identifier in seen_ids:
            raise ValueError(f"plan에 중복된 id가 있음: {identifier}")
        seen_ids.add(identifier)
        queue = states.get(identifier, {})
        if not isinstance(queue, dict):
            queue = {}
        directory = resolve(root, job.get("result_dir") or job.get("out") or identifier)
        progress = {}
        try:
            progress = read_json(directory / "status.json", {})
            if not progress:
                progress = read_json(directory / "progress.json", {})
        except (OSError, ValueError) as exc:
            errors.append({"id": identifier, "stage": "progress", "error": str(exc)})
        row = dict(id=identifier, kind=job.get("kind", "test"), setting=job.get("setting"),
                   condition=job.get("condition", identifier), result_dir=str(directory),
                   checkpoint=job.get("checkpoint"), source_run=job.get("source_run"),
                   selected_epoch=job.get("selected_epoch"), status=queue.get("status", "pending"),
                   gpu=queue.get("gpu"), error=queue.get("error"), metrics=None,
                   **progress_fields(progress, queue, timestamp))
        if row["kind"] == "feature_cache":
            cache_rows.append(row)
            continue
        if row["kind"] != "test":
            errors.append({"id": identifier, "stage": "plan", "error": f"지원하지 않는 kind: {row['kind']}"})
            continue
        result_path = directory / "results.json"
        if result_path.exists():
            try:
                result = read_json(result_path)
                selection_path = directory / "selection.json"
                selection = None
                selection_sha = None
                if selection_path.exists():
                    selection_bytes = selection_path.read_bytes()
                    selection = json.loads(selection_bytes)
                    selection_sha = hashlib.sha256(selection_bytes).hexdigest()
                row["metrics"] = validate_result(result, job, selection, selection_sha)
                row.update(status="complete", result_file=str(result_path),
                           selection_file=str(selection_path) if selection is not None else None,
                           selection_sha256=selection_sha,
                           selected_epoch=result.get("selected_epoch", row["selected_epoch"]),
                           checkpoint=result.get("checkpoint", row["checkpoint"]),
                           checkpoint_sha256=result.get("checkpoint_sha256"),
                           variant=result.get("variant"), train_domain=result.get("train_domain"),
                           scene_subset=result.get("scene_subset"),
                           elapsed_seconds=result.get("elapsed_seconds", row["elapsed_seconds"]),
                           finished_at=result.get("finished_at", row["finished_at"]),
                           completed_samples=EXPECTED_TEST_SAMPLES, total_samples=EXPECTED_TEST_SAMPLES,
                           eta_kst_estimate=None, remaining_seconds_estimate=None,
                           precision_audit=result.get("precision_audit"), error=None)
            except (OSError, ValueError, TypeError) as exc:
                row.update(status="invalid_result", metrics=None, error=str(exc))
                errors.append({"id": identifier, "stage": "result", "error": str(exc)})
        elif row["status"] == "complete":
            row["status"] = "awaiting_result"
        try:
            row["validation_reference"] = validation_reference(root, job)
        except (OSError, ValueError, TypeError) as exc:
            row["validation_reference"] = None
            errors.append({"id": identifier, "stage": "validation_reference", "error": str(exc)})
        rows.append(row)
    return dict(updated_at=timestamp.isoformat(), root=str(root), expected_test_samples=EXPECTED_TEST_SAMPLES,
                model_jobs=len(rows), model_counts=dict(Counter(r["status"] for r in rows)),
                feature_cache_jobs=cache_rows, feature_cache_counts=dict(Counter(r["status"] for r in cache_rows)),
                all_test_complete=bool(rows) and all(r["status"] == "complete" for r in rows),
                jobs=rows, errors=errors,
                evaluation_policy="사전 고정된 Val 선택 checkpoint를 전체 Test 14,496개에서 평가. Test로 방법·checkpoint를 선택하지 않음.",
                ordering_policy="성능순 정렬하지 않고 plan 순서 유지",
                precision_note="A도 같은 feature cache 평가 경로로 다시 평가. 과거 online A 수치를 이 Test 표에 혼합하지 않음.")


def escaped(value):
    if value is None:
        return "—"
    return str(value).replace("|", "\\|").replace("\n", " ")


def formatted(value, decimals=2):
    return f"{value:.{decimals}f}" if finite_number(value) else "—"


def metrics_for(row, section="overall", subgroup=None):
    value = (row.get("metrics") or {}).get(section, {})
    return value.get(subgroup, {}) if subgroup is not None else value


def report_markdown(summary):
    rows = summary["jobs"]
    counts = summary["model_counts"]
    timestamp = parse_time(summary["updated_at"]).strftime("%Y-%m-%d %H:%M:%S KST")
    lines = ["# 합성 다중 물체 전체 Test 평가 현황", "", f"갱신: {timestamp}", "",
             f"모델 {len(rows)}개 중 완료 {counts.get('complete', 0)}개, 실행 중 {counts.get('running', 0)}개. "
             f"나머지 상태: {', '.join(STATUS_KO.get(k, k) + ' ' + str(v) + '개' for k, v in counts.items() if k not in ('complete', 'running')) or '없음'}.",
             "", summary["evaluation_policy"],
             "모든 결과는 같은 Test 14,496개다. 완료 표시·표본 수·설정과 plan의 checkpoint hash를 검사하고, "
             "selection.json이 있으면 고정된 checkpoint SHA·선택 epoch·Test manifest 및 선택 파일 무결성도 대조한다.",
             "Test 성능의 최고 모델을 자동 선정하거나 성능순으로 정렬하지 않는다. 진행 중 수치는 빈칸으로 둔다.",
             "", "## 전체 Test 결과", "",
             "aIoU/AUC/SIM은 %, MAE는 원래 값이다. Seen/Unseen은 각각의 원본 baseline에서 시작한 별도 설정이다.",
             "", "| 조건 | 구분 | 상태 | 선택 epoch | aIoU | AUC | SIM | MAE | n |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        values = metrics_for(row)
        lines.append("| " + " | ".join([escaped(row["condition"]), escaped(row["setting"]),
                     STATUS_KO.get(row["status"], row["status"]), escaped(row.get("selected_epoch")),
                     *[formatted(values.get(k), 4 if k == "MAE" else 2) for k in METRICS],
                     escaped(values.get("n"))]) + " |")
    lines += ["", "## 물체 수·간격·heldout별 Test aIoU", "",
              "2물체/3물체는 각각 7,248개, 간격별 4,832개, heldout 4,596개, observed 9,900개다.",
              "", "| 조건 | 구분 | 2물체 | 3물체 | 접촉 | 가까움 | 떨어짐 | heldout | observed |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        values = [metrics_for(row, "groups", key).get("aIoU") for key in ("n2", "n3")]
        values += [metrics_for(row, "by_gap", key).get("aIoU") for key in ("touch", "close", "moderate")]
        values += [metrics_for(row, key).get("aIoU") for key in ("heldout", "observed")]
        lines.append("| " + " | ".join([escaped(row["condition"]), escaped(row["setting"]),
                                         *map(formatted, values)]) + " |")
    lines += ["", "## 실행 상태", "",
              "ETA는 충분한 완료 표본이 있을 때만 현재 속도로 추정하며, GPU 공유·I/O·마지막 집계 시간에 따라 달라진다.",
              "전체 큐 종료시각은 이 추정으로 보장하지 않는다.", "",
              "| 작업 | GPU | 상태 | 완료 표본 | 경과 | 예상 종료(KST) |",
              "| --- | --- | --- | --- | --- | --- |"]
    for row in summary["feature_cache_jobs"] + rows:
        completed, total = row.get("completed_samples"), row.get("total_samples")
        progress = f"{int(completed):,}/{int(total):,}" if completed is not None and total is not None else "—"
        elapsed = row.get("elapsed_seconds")
        duration = f"{elapsed / 60:.1f}분" if finite_number(elapsed) else "—"
        eta = parse_time(row.get("eta_kst_estimate"))
        lines.append("| " + " | ".join([escaped(row["id"]), escaped(row.get("gpu")),
                     STATUS_KO.get(row["status"], row["status"]), progress, duration,
                     eta.strftime("%m/%d %H:%M") if eta else "—"]) + " |")
    validation_rows = [row for row in rows if row.get("validation_reference")]
    if validation_rows:
        lines += ["", "## 별도 참고: 기존 full Val", "",
                  "아래는 학습 run에 저장된 full Val 7,290개 수치이며 위 Test 표와 다른 평가셋이다. "
                  "checkpoint는 Quick Val로 선택되었고, 아래 값을 Test로 대체하거나 혼합하지 않는다.", "",
                  "| 조건 | 구분 | full Val aIoU | n |",
                  "| --- | --- | ---: | ---: |"]
        for row in validation_rows:
            val = row["validation_reference"]
            lines.append(f"| {escaped(row['condition'])} | {escaped(row['setting'])} | {val['aIoU']:.2f} | {val['n']} |")
    lines += ["", "## 해석과 기록", "", f"- {summary['precision_note']}",
              "- 이번 Test 평가를 보고 checkpoint를 재선택하지 않는다. 성능이 낮은 조건도 같은 표에 보존한다.",
              "- 완료한 원자료는 각 result_dir의 results.json이며, 표본별 지표는 evaluator가 별도 저장한다.",
              "- 이 집계기는 CPU에서 로그만 읽고 모델·학습·checkpoint·queue를 변경하지 않는다.",
              "- CSV와 summary.json은 같은 시점의 결과를 저장하며, 개별 표본 예측은 이 집계 파일에 포함하지 않는다."]
    if summary["errors"]:
        lines += ["", "## 확인이 필요한 기록", ""]
        for error in summary["errors"]:
            lines.append(f"- `{escaped(error['id'])}` ({escaped(error['stage'])}): {escaped(error['error'])}")
    return "\n".join(lines) + "\n"


def csv_text(summary):
    output = io.StringIO(newline="")
    fields = ["id", "condition", "setting", "status", "selected_epoch", "checkpoint_sha256",
              "n", *METRICS, "n2_aIoU", "n3_aIoU", "touch_aIoU", "close_aIoU", "moderate_aIoU",
              "heldout_aIoU", "observed_aIoU", "elapsed_seconds", "finished_at", "result_file", "error"]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for row in summary["jobs"]:
        record = {key: row.get(key) for key in fields if key in row}
        record.update(metrics_for(row))
        for key in ("n2", "n3"):
            record[key + "_aIoU"] = metrics_for(row, "groups", key).get("aIoU")
        for key in ("touch", "close", "moderate"):
            record[key + "_aIoU"] = metrics_for(row, "by_gap", key).get("aIoU")
        for key in ("heldout", "observed"):
            record[key + "_aIoU"] = metrics_for(row, key).get("aIoU")
        writer.writerow(record)
    return output.getvalue()


def refresh(root):
    summary = collect(root)
    atomic_text(root / "report.md", report_markdown(summary))
    atomic_text(root / "results.csv", csv_text(summary))
    atomic_json(root / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--watch", type=float, metavar="SECONDS", help="지정 초마다 집계. 예: --watch 60")
    mode.add_argument("--once", action="store_true", help="한 번만 집계(기본)")
    args = parser.parse_args()
    if args.watch is not None and args.watch <= 0:
        parser.error("--watch는 0보다 커야 함")
    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = None
    if args.watch is not None:
        lock = (root / "report_monitor.lock").open("a")
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "같은 Test root의 집계기가 이미 실행 중임\n")
    while True:
        try:
            summary = refresh(root)
            status = dict(pid=os.getpid(), updated_at=summary["updated_at"],
                          model_counts=summary["model_counts"], all_test_complete=summary["all_test_complete"],
                          error=None, watch_seconds=args.watch)
            atomic_json(root / "report_monitor_status.json", status)
            print(json.dumps(status, ensure_ascii=False), flush=True)
        except Exception as exc:
            status = dict(pid=os.getpid(), updated_at=now().isoformat(), error=f"{type(exc).__name__}: {exc}",
                          watch_seconds=args.watch)
            atomic_json(root / "report_monitor_status.json", status)
            print(json.dumps(status, ensure_ascii=False), file=sys.stderr, flush=True)
            if args.watch is None:
                raise
        if args.watch is None:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
