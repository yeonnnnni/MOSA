"""완료된 LASO-only Espresso 설정을 validation으로 선택한다. 기본은 읽기 전용 미리보기.

python -B scripts/select_espresso_audit.py
python -B scripts/select_espresso_audit.py --self-test
python -B scripts/select_espresso_audit.py --write 새_선택_파일.json
GPU, torch, test 결과 파일을 사용하지 않는다. 실제 checkpoint hash 검사는 --write에서만 한다.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
TZ = ZoneInfo("Asia/Seoul")
CUTOFF = datetime(2026, 12, 7, 19, 0, tzinfo=TZ)
TIE_TOLERANCE = 1e-6  # aIoU percentage points
CONSISTENCY_TOLERANCE = 1e-6
DEFAULTS = dict(epochs=50, batch_size=64, seed=42, lr=1e-4, text_lr=5e-6,
                weight_decay=1e-3, optimizer="adamw", warmup=300, freeze_text=False,
                query_mode="pooled_tokens", decoder_layers=3, similarity="cosine",
                loss_kind="bce_dice")


class AuditError(RuntimeError):
    pass


def signature(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def read_stable(path, evidence):
    path = Path(path).resolve()
    before = signature(path)
    raw = path.read_bytes()
    if signature(path) != before:
        raise AuditError(f"읽는 동안 파일 변경: {path}")
    evidence[str(path)] = before
    return raw


def read_json(path, evidence):
    try:
        return json.loads(read_stable(path, evidence))
    except (OSError, ValueError) as exc:
        raise AuditError(f"JSON 읽기 실패: {path}: {exc}") from exc


def require(condition, message):
    if not condition:
        raise AuditError(message)


def number(value, name):
    require(isinstance(value, (float, int)) and not isinstance(value, bool)
            and math.isfinite(value), f"유효한 유한 수치가 아님: {name}")
    return float(value)


def close(left, right, name):
    require(abs(number(left, name) - number(right, name)) <= CONSISTENCY_TOLERANCE,
            f"수치 기록 불일치: {name}: {left} != {right}")


def normalized_options(protocol):
    config = protocol["config"]
    options = {key: config.get(key, value) for key, value in DEFAULTS.items()}
    options.update({k: v for k, v in protocol.get("reproduction_options", {}).items() if k in options})
    return options


def read_completed(directory, setting, status, evidence):
    """완료 실행의 누락·불일치는 후보 제외로 숨기지 않고 오류로 반환한다."""
    protocol = read_json(directory / "protocol.json", evidence)
    config = protocol["config"]
    require(config.get("setting") == setting, "protocol setting 불일치")
    require(config.get("epochs") == 50, "protocol 목표 epoch가 50이 아님")
    require(not config.get("online_vision", False), "frozen 후보에 online vision 설정 포함")
    require(status.get("epoch") == 50, "완료 status epoch가 50이 아님")
    require(status.get("stop_reason") == "maximum_epochs", "정상 50 epoch 완료 사유가 아님")
    rows = []
    try:
        for line in read_stable(directory / "val_log.jsonl", evidence).splitlines():
            if line.strip():
                rows.append(json.loads(line))
    except (OSError, ValueError) as exc:
        raise AuditError(f"validation 로그 읽기 실패: {exc}") from exc
    require([row.get("epoch") for row in rows] == list(range(1, 51)),
            "val_log에 epoch 1..50이 순서대로 정확히 한 번씩 있어야 함")
    for row in rows:
        value = number(row["overall"]["aIoU"], "val_log aIoU")
        require(0 <= value <= 100, "val_log aIoU 범위 오류")
        require(row["overall"].get("n") == 1215, "val_log validation 수량 불일치")
    best = max(rows, key=lambda row: row["overall"]["aIoU"])
    summary = read_json(directory / "evaluation_val_best.json", evidence)
    require(summary.get("split") == "val" and summary.get("setting") == setting,
            "val-best split/setting 불일치")
    require(summary.get("selected_by") == "validation aIoU", "val-best 선택 기준 불일치")
    require(summary.get("selected_epoch") == best["epoch"],
            "val-best selected_epoch와 val_log 최초 최고 epoch 불일치")
    require(summary["overall"].get("n") == 1215, "val-best validation 수량 불일치")
    for metric in ("aIoU", "AUC", "SIM", "MAE"):
        close(summary["overall"][metric], best["overall"][metric], f"val-best/{metric}")
    close(status.get("best_val_aIoU"), best["overall"]["aIoU"], "status best_val_aIoU")
    if "last_validation" in status:
        close(status["last_validation"]["overall"]["aIoU"], rows[-1]["overall"]["aIoU"],
              "status last_validation")
    checkpoint = (directory / "ckpt/best.pt").resolve()
    require(Path(summary.get("checkpoint", "")).resolve() == checkpoint, "val-best checkpoint 경로 불일치")
    require(checkpoint.is_file(), "val-best checkpoint 파일 없음")
    digest = summary.get("checkpoint_sha256", "")
    require(bool(re.fullmatch(r"[0-9a-f]{64}", digest)), "val-best checkpoint SHA-256 형식 오류")
    return dict(name=directory.name, path=str(directory), setting=setting,
                best_val_aIoU=number(summary["overall"]["aIoU"], "val-best aIoU"),
                metrics=summary["overall"], selected_epoch=summary["selected_epoch"],
                checkpoint=dict(path=str(checkpoint), sha256=digest, epoch=summary["selected_epoch"]),
                options=normalized_options(protocol))


def choose_pair(rows):
    require(bool(rows), "seen/unseen 모두 정상 완료한 설정이 없음")
    ordered = sorted(rows, key=lambda row: (-row["mean_val_aIoU"], row["variant"] != "baseline", row["variant"]))
    winner = ordered[0]
    baseline = next((row for row in ordered if row["variant"] == "baseline"), None)
    if baseline and winner["mean_val_aIoU"] - baseline["mean_val_aIoU"] <= TIE_TOLERANCE:
        winner = baseline
    for rank, row in enumerate(ordered, 1):
        row["rank_by_raw_mean"] = rank
        row["selected"] = row["variant"] == winner["variant"]
    return winner, ordered


def collect(root, timestamp):
    root = Path(root).resolve()
    baseline_root = root / "runs/baseline_reproduction_20261207"
    audit_root = root / "runs/espresso_repro_audit_20261207"
    evidence = {}
    manifest = read_json(audit_root / "manifest.json", evidence)
    descriptors = [("baseline", setting, baseline_root / f"espresso_{setting}", None)
                   for setting in ("seen", "unseen")]
    errors, pending, excluded, completed, unfinished = [], [], [], {}, []
    for name, job in sorted(manifest["jobs"].items()):
        variant, setting = job.get("variant"), job.get("setting")
        if variant == "vision_finetune":
            excluded.append(dict(name=name, variant=variant, reason="장기 online vision 실행은 공통 순위와 reference에서 항상 제외"))
            continue
        expected = (audit_root / name).resolve()
        if (setting not in {"seen", "unseen"} or not isinstance(variant, str)
                or variant == "baseline" or name != f"{variant}_{setting}"
                or Path(job.get("out", "")).resolve() != expected or job.get("target_epochs") != 50):
            errors.append(dict(name=name, error="manifest variant/setting/경로/목표 epoch 불일치"))
            continue
        descriptors.append((variant, setting, expected, job))
    states = {}
    for variant, setting, directory, job in descriptors:
        descriptor = dict(name=directory.name, variant=variant, setting=setting, path=str(directory))
        states.setdefault(variant, {})[setting] = "unknown"
        try:
            if (directory / "failure.json").exists():
                row = dict(**descriptor, reason="failure.json 존재")
                excluded.append(row)
                unfinished.append(row)
                states[variant][setting] = "failed"
                continue
            status_file = directory / "status.json"
            if not status_file.exists():
                row = dict(**descriptor, reason="status.json 미생성")
                pending.append(row)
                unfinished.append(row)
                states[variant][setting] = "pending"
                continue
            status = read_json(status_file, evidence)
            # status 내부에 과거 test 값이 있어도 선택에 필요한 키 외에는 참조하지 않는다.
            if status.get("done") is not True:
                row = dict(**descriptor, epoch=status.get("epoch"), reason="정상 50 epoch 완료 대기")
                pending.append(row)
                unfinished.append(row)
                states[variant][setting] = "pending"
                continue
            if status.get("epoch", 0) < 50 and status.get("stop_reason") != "maximum_epochs":
                row = dict(**descriptor, epoch=status.get("epoch"), reason="50 epoch 전에 종료됨")
                excluded.append(row)
                unfinished.append(row)
                states[variant][setting] = "stopped_early"
                continue
            record = read_completed(directory, setting, status, evidence)
            completed_at = datetime.fromtimestamp(evidence[str(status_file.resolve())][2] / 1e9, TZ)
            record.update(variant=variant, completion_time_proxy=completed_at.isoformat())
            if completed_at > CUTOFF:
                excluded.append(dict(**descriptor, reason="status 수정 시각 기준 평가 cutoff 이후 완료",
                                     completion_time_proxy=completed_at.isoformat()))
                states[variant][setting] = "after_cutoff"
                continue
            completed.setdefault(variant, {})[setting] = record
            states[variant][setting] = "complete"
        except (AuditError, KeyError, TypeError, ValueError, OSError) as exc:
            errors.append(dict(**descriptor, error=str(exc)))
            states[variant][setting] = "error"
    unpaired, rows = [], []
    for variant, settings in sorted(states.items()):
        pair = completed.get(variant, {})
        if set(pair) != {"seen", "unseen"}:
            unpaired.append(dict(variant=variant, completed_settings=sorted(pair),
                                 missing_settings=[s for s in ("seen", "unseen") if s not in pair],
                                 states={s: settings.get(s, "not_registered") for s in ("seen", "unseen")},
                                 completed_runs={s: pair[s] for s in sorted(pair)}))
            continue
        if pair["seen"]["options"] != pair["unseen"]["options"]:
            errors.append(dict(variant=variant, error="동일 variant의 seen/unseen 학습 옵션이 다름"))
            continue
        rows.append(dict(variant=variant, mean_val_aIoU=(pair["seen"]["best_val_aIoU"] +
                                                       pair["unseen"]["best_val_aIoU"]) / 2,
                         seen_val_aIoU=pair["seen"]["best_val_aIoU"],
                         unseen_val_aIoU=pair["unseen"]["best_val_aIoU"], runs=pair))
    payload = dict(schema_version=1, time=timestamp.isoformat(), mode="preview", errors=errors,
                   pending=pending, unpaired=unpaired, excluded=excluded,
                   unfinished_frozen_runs=unfinished,
                   cutoff=CUTOFF.isoformat(),
                   completion_time_evidence="정상 완료 status.json의 st_mtime을 완료 시각의 근사값으로 사용함",
                   completion_time_limitation="다른 작업이 status.json을 나중에 수정하면 실제 학습 완료 시각과 다를 수 있음",
                   checkpoint_hash_verified=False,
                   test_results_read=False,
                   criterion="seen/unseen 각각의 validation best aIoU(%) 단순 평균 최대",
                   tie_tolerance_percentage_points=TIE_TOLERANCE,
                   tie_policy="최고 평균과 baseline 차이가 1e-6 이내이면 baseline 유지; 그 외 동일 최고값은 variant 이름순",
                   policy_source="doc/espresso_reproduction_decisions_20261207.md 18:02",
                   limitations=["고정 seed 42의 탐색적 설정 비교이며 작은 차이를 확정적 성능 향상으로 해석하지 않음",
                                "vision_finetune과 test 수치는 설정 순위 및 frozen reference 선택에 사용하지 않음"])
    if errors:
        payload.update(status="error", write_allowed=False)
        return payload, evidence
    winner, ranked = choose_pair(rows)
    selected = [winner["runs"][setting] for setting in ("seen", "unseen")]
    references = [pair["seen"] for pair in completed.values() if "seen" in pair]
    reference = min(references, key=lambda run: (-run["best_val_aIoU"], run["variant"] != "baseline", run["name"]))
    blocked = bool(unfinished) and timestamp < CUTOFF
    payload.update(status="preview", write_allowed=not blocked,
                   write_block_reason="평가 cutoff 이전이며 미완료 frozen 실행이 남아 있음" if blocked else None,
                   selected_variant=winner["variant"], selected_mean_val_aIoU=winner["mean_val_aIoU"],
                   selected_runs=[run["name"] for run in selected],
                   selected_run_paths=[run["path"] for run in selected],
                   selected_checkpoints={run["name"]: run["checkpoint"] for run in selected},
                   paired_rank_table=ranked,
                   frozen_reference_seen=dict(run=reference["path"], best_val_aIoU=reference["best_val_aIoU"],
                                              checkpoint_sha256=reference["checkpoint"]["sha256"],
                                              checkpoint=reference["checkpoint"]["path"], epoch=reference["selected_epoch"],
                                              variant=reference["variant"]),
                   baseline_test_policy="baseline 선정 시 이미 완료한 50 epoch test를 재사용; 본 도구는 test를 읽거나 실행하지 않음")
    return payload, evidence


def verify_checkpoints(payload):
    required = {record["path"]: record["sha256"] for record in payload["selected_checkpoints"].values()}
    reference = payload["frozen_reference_seen"]
    path = reference["checkpoint"]
    require(path not in required or required[path] == reference["checkpoint_sha256"], "선택과 reference의 동일 파일 hash 충돌")
    required[path] = reference["checkpoint_sha256"]
    verified = []
    for path, expected in required.items():
        source = Path(path)
        before = signature(source)
        with source.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        require(signature(source) == before, f"hash 계산 중 checkpoint 변경: {path}")
        require(actual == expected, f"checkpoint 실제 SHA-256 불일치: {path}")
        verified.append(dict(path=path, sha256=actual, bytes=before[1]))
    return verified


def write_selection(path, payload, evidence, timestamp):
    require(payload.get("status") != "error", "validation 기록 오류로 선택 파일을 쓸 수 없음")
    require(not payload["unfinished_frozen_runs"] or timestamp >= CUTOFF,
            "평가 cutoff 전에 미완료 frozen 실행이 남아 있어 선택 확정 금지")
    path = Path(path).absolute()
    require(not path.exists() and not path.is_symlink(), f"기존 파일을 덮어쓰지 않음: {path}")
    verified = verify_checkpoints(payload)
    for original, expected in evidence.items():
        require(signature(Path(original)) == expected, f"선택 검토 중 입력 기록 변경; 다시 실행 필요: {original}")
    for directory in payload["selected_run_paths"] + [payload["frozen_reference_seen"]["run"]]:
        require(not (Path(directory) / "failure.json").exists(), f"hash 확인 중 실패 기록 생성: {directory}")
    result = dict(payload, mode="selection", status="selected", time=timestamp.isoformat(),
                  checkpoint_hash_verified=True, verified_checkpoints=verified,
                  write_allowed=True, write_block_reason=None)
    encoded = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    # O_EXCL에 해당하는 x 모드: 이미 존재하면 레이스 상황에서도 덮어쓰지 않는다.
    with path.open("x", encoding="utf-8") as output:
        output.write(encoded)
        output.flush()
        os.fsync(output.fileno())
    return result


def self_test():
    """작은 가짜 checkpoint와 로그로 검증하며 실제 실행 파일은 읽지 않는다."""
    before = CUTOFF.replace(hour=18)
    after = CUTOFF.replace(hour=19, minute=1)
    with tempfile.TemporaryDirectory(prefix="espresso_selection_fixture_") as temporary:
        root = Path(temporary)
        audit = root / "runs/espresso_repro_audit_20261207"
        audit.mkdir(parents=True)
        jobs = {}

        def fixture(variant, setting, score, complete=True):
            name = f"espresso_{setting}" if variant == "baseline" else f"{variant}_{setting}"
            directory = ((root / "runs/baseline_reproduction_20261207") if variant == "baseline" else audit) / name
            directory.mkdir(parents=True)
            if variant != "baseline":
                jobs[name] = dict(name=name, variant=variant, setting=setting, out=str(directory), target_epochs=50)
            status = dict(done=complete, epoch=50 if complete else 10,
                          stop_reason="maximum_epochs" if complete else None, best_val_aIoU=score)
            (directory / "status.json").write_text(json.dumps(status))
            os.utime(directory / "status.json", (before.timestamp(), before.timestamp()))
            if not complete:
                return directory
            metrics = dict(aIoU=score, AUC=84.0, SIM=60.0, MAE=.1, n=1215)
            config = dict(DEFAULTS, setting=setting)
            (directory / "protocol.json").write_text(json.dumps(dict(config=config)))
            rows = [dict(epoch=epoch, overall=dict(metrics, aIoU=score if epoch == 20 else score - 1)) for epoch in range(1, 51)]
            (directory / "val_log.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            checkpoint = directory / "ckpt/best.pt"
            checkpoint.parent.mkdir()
            checkpoint.write_bytes(name.encode())
            summary = dict(overall=metrics, split="val", setting=setting, selected_by="validation aIoU",
                           selected_epoch=20, checkpoint=str(checkpoint),
                           checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            (directory / "evaluation_val_best.json").write_text(json.dumps(summary))
            return directory

        fixture("baseline", "seen", 20)
        fixture("baseline", "unseen", 18)
        better = fixture("candidate", "seen", 21)
        fixture("candidate", "unseen", 17 + 1e-6)
        reference = fixture("seen_only", "seen", 22)
        fixture("pending", "seen", 22, complete=False)
        fixture("vision_finetune", "seen", 99)
        (audit / "manifest.json").write_text(json.dumps(dict(jobs=jobs)))
        result, evidence = collect(root, before)
        assert result["selected_variant"] == "baseline"  # 0.5e-6 차이
        assert result["frozen_reference_seen"]["run"] == str(reference)
        assert any(row["variant"] == "seen_only" for row in result["unpaired"])
        assert not result["write_allowed"] and len(result["pending"]) == 1
        try:
            write_selection(root / "refused.json", result, evidence, before)
        except AuditError:
            pass
        else:
            raise AssertionError("평가 cutoff 이전 확정 거부 실패")
        assert not (root / "refused.json").exists()
        result, evidence = collect(root, after)
        output = root / "selection.json"
        saved = write_selection(output, result, evidence, after)
        assert saved["checkpoint_hash_verified"] and len(saved["verified_checkpoints"]) == 3
        try:
            write_selection(output, result, evidence, after)
        except AuditError:
            pass
        else:
            raise AssertionError("덮어쓰기 거부 실패")
        reference_bytes = (reference / "ckpt/best.pt").read_bytes()
        (reference / "ckpt/best.pt").write_bytes(b"changed")
        try:
            verify_checkpoints(result)
        except AuditError:
            pass
        else:
            raise AssertionError("reference checkpoint hash 불일치 탐지 실패")
        summary_path = better / "evaluation_val_best.json"
        summary_bytes = summary_path.read_bytes()
        summary_path.unlink()
        invalid, _ = collect(root, after)
        assert invalid["status"] == "error" and invalid["errors"]
        assert "selected_runs" not in invalid
        summary_path.write_bytes(summary_bytes)
        bad_summary = json.loads(summary_bytes)
        bad_summary["selected_epoch"] = 19
        summary_path.write_text(json.dumps(bad_summary))
        invalid, _ = collect(root, after)
        assert invalid["status"] == "error" and "selected_epoch" in invalid["errors"][0]["error"]
        summary_path.write_bytes(summary_bytes)
        status_path = better / "status.json"
        status_bytes = status_path.read_bytes()
        bad_status = json.loads(status_bytes)
        bad_status["best_val_aIoU"] += 1
        status_path.write_text(json.dumps(bad_status))
        invalid, _ = collect(root, after)
        assert invalid["status"] == "error" and "status best_val_aIoU" in invalid["errors"][0]["error"]
        status_path.write_bytes(status_bytes)
        os.utime(status_path, (before.timestamp(), before.timestamp()))
        (reference / "ckpt/best.pt").write_bytes(reference_bytes)
        os.utime(reference / "status.json", (after.timestamp(), after.timestamp()))
        cutoff_result, _ = collect(root, after)
        assert cutoff_result["frozen_reference_seen"]["run"] == str(better)
        assert any(row.get("name") == reference.name and "평가 cutoff 이후" in row["reason"] for row in cutoff_result["excluded"])
        winner, _ = choose_pair([dict(variant="baseline", mean_val_aIoU=19),
                                 dict(variant="candidate", mean_val_aIoU=19 + 2e-6)])
        assert winner["variant"] == "candidate"
        # CPU 미리보기는 checkpoint 내용을 열지 않고 존재 여부만 확인한다.
        assert not result["checkpoint_hash_verified"]
    print("자체 검증 통과: 동률 baseline, 독립 seen reference, 미완료 차단, cutoff, 실제 hash, 덮어쓰기·누락 오류")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="검증 후 새 선택 JSON 생성; 기존 경로는 거부")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        require(args.write is None, "--self-test와 --write는 함께 사용할 수 없음")
        self_test()
        return
    try:
        timestamp = datetime.now(TZ)
        result, evidence = collect(ROOT, timestamp)
        if result["status"] == "error":
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
            raise SystemExit(2)
        if args.write:
            result = write_selection(args.write, result, evidence, datetime.now(TZ))
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (AuditError, OSError, KeyError, TypeError, ValueError) as exc:
        print(json.dumps(dict(status="error", error=str(exc), selection_written=False), ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
