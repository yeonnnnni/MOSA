"""학습을 재시작하지 않고 로컬 수치 JSONL을 W&B에 이어 기록한다.

실행 예시:
python -m experiments.baseline_wandb_sync --out RUN_DIR --entity WORKSPACE --trainer-pid PID
원격 namespace는 반드시 명시한다. 설정의 허용 항목과 수치 지표만 전달한다.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import secrets
import time

from .baseline_logging import BaselineLogger, _safe_config


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _running(pid):
    if pid is None:
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def normalized_metrics(record, pointrefer=False, final_test_epoch=None):
    """aIoU/AUC/SIM은 두 모델 모두 백분율, MAE는 원래 범위로 통일한다."""
    if not isinstance(record, dict):
        return {}
    result = {key: value for key, value in record.items() if key != "at"}
    if "epoch" not in result and "train/epoch" in result:
        result["epoch"] = result["train/epoch"]
    if pointrefer:
        for key in list(result):
            prefix, _, suffix = key.rpartition("/")
            if not prefix or not isinstance(result[key], (int, float)):
                continue
            if suffix in {"aiou", "auc", "sim"}:
                standard = {"aiou": "aIoU", "auc": "AUC", "sim": "SIM"}[suffix]
                result[prefix + "/" + standard] = 100 * result.pop(key)
            elif suffix == "mae":
                result[prefix + "/MAE"] = result.pop(key)
    elif final_test_epoch is not None and result.get("epoch", 0) >= final_test_epoch:
        for key, value in list(result.items()):
            if key.startswith("test/"):
                result[f"test_final_{final_test_epoch}/" + key.removeprefix("test/")] = value
    return result


def _config(out):
    config = _read_json(out / "config.json")
    protocol = _read_json(out / "protocol.json")
    config.update(protocol.get("config") or {})
    # 재개 시 학습 조건의 원 기록은 보존하고 실제 실행 자원 수만 추가한다.
    resumed = _read_json(out / "resume_config.json")
    for key in ("vision_parallel_devices", "validation_vision_devices", "workers", "threads", "interop_threads"):
        if key in resumed:
            config[key] = resumed[key]
    is_pointrefer = out.name.startswith("pointrefer_")
    config.setdefault("model", "PointRefer" if is_pointrefer else "Espresso-3D")
    config.setdefault("setting", out.name.rsplit("_", 1)[-1])
    if not is_pointrefer:
        config.setdefault("pretraining", "LASO-only")
    return config


def _trainer_finished(out, trainer_pid, started_at=None):
    status = _read_json(out / "status.json")
    status_path = out / "status.json"
    failure_path = out / "failure.json"
    # 재개 직후에는 이전 status가 남으므로 새 PID가 살아 있으면 오래된 완료 표시를 무시한다.
    fresh_status = started_at is None or (status_path.exists() and status_path.stat().st_mtime >= started_at)
    fresh_failure = failure_path.exists() and (started_at is None or failure_path.stat().st_mtime >= started_at)
    if (fresh_status and (status.get("done") is True or status.get("state") in {
        "complete", "completed", "finished", "failed", "error", "done", "smoke_passed"
    })) or fresh_failure:
        return True
    if trainer_pid is None:
        manifest = _read_json(out.parent / "manifest.json")
        trainer_pid = manifest.get("jobs", {}).get(out.name, {}).get("pid")
    return not _running(trainer_pid)


def sync(out, entity, project="LASO-baseline", trainer_pid=None, poll_seconds=10, once=False,
         interim_test_epoch=None, final_test_epoch=None):
    started_at = time.time()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "wandb_sync.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError("같은 학습을 기록하는 W&B 프로세스가 이미 실행 중입니다.")
    source = out / "metrics.jsonl"
    state_path = out / "wandb_sync_state.json"
    connection_path = out / "wandb_connection.json"
    state = _read_json(state_path)
    if state and (state.get("entity") != entity or state.get("project") != project):
        raise ValueError("기존 W&B 기록과 다른 workspace 또는 project입니다.")
    state.setdefault("run_id", secrets.token_hex(4))
    state.update(entity=entity, project=project)
    state.setdefault("offset", 0)
    _save(state_path, state)

    # 같은 sidecar 재실행은 동일한 run으로 이어진다. 학습 프로세스는 변경하지 않는다.
    os.environ["WANDB_MODE"] = "online"
    os.environ["WANDB_RUN_ID"] = state["run_id"]
    os.environ["WANDB_RESUME"] = "allow"
    logger = BaselineLogger(
        out / "wandb_sync", out.name, _config(out),
        enabled=True, entity=entity, project=project, mode="online",
    )
    if logger.url is None:
        logger.finish()
        state["state"] = "initialization_failed"
        _save(state_path, state)
        _save(connection_path, state)
        lock.close()
        return 1
    state.update(url=logger.url, state="syncing")
    _save(state_path, state)
    _save(connection_path, state)
    print(json.dumps({"state": "syncing", "entity": entity, "url": logger.url}), flush=True)

    try:
        while not source.is_file():
            if once or _trainer_finished(out, trainer_pid, started_at):
                return 0
            time.sleep(poll_seconds)
        if logger._run is not None:
            # cache 준비 중이던 trainer가 뒤늦게 저장한 설정도 허용 항목만 반영한다.
            # 데이터와 모델 파일은 참조하지 않는다.
            logger._run.config.update(_safe_config(_config(out)), allow_val_change=True)
        # 과거 test를 삭제하지 않고 당시 학습 예산을 이름에 명시한 지표를 추가한다.
        marker = str(interim_test_epoch)
        if interim_test_epoch is not None and marker not in state.get("interim_tests_logged", []):
            interim = None
            with source.open(encoding="utf-8") as history:
                for line in history:
                    try:
                        row = json.loads(line)
                    except (ValueError, TypeError):
                        continue
                    if not isinstance(row, dict) or row.get("epoch") != interim_test_epoch:
                        continue
                    values = {f"test_interim_{interim_test_epoch}/" + key.removeprefix("test/"): value
                              for key, value in row.items() if key.startswith("test/")}
                    if values:
                        interim = dict(values, epoch=interim_test_epoch,
                                       global_step=row.get("global_step", 0))
            if interim:
                logger.log(interim, int(interim["global_step"]))
                state.setdefault("interim_tests_logged", []).append(marker)
                _save(state_path, state)
        with source.open("rb") as stream:
            stream.seek(state["offset"])
            while True:
                while True:
                    beginning = stream.tell()
                    line = stream.readline()
                    if not line:
                        break
                    if not line.endswith(b"\n"):
                        stream.seek(beginning)
                        break
                    try:
                        record = json.loads(line)
                        record = normalized_metrics(record, pointrefer=out.name.startswith("pointrefer_"),
                                                    final_test_epoch=final_test_epoch)
                        step = int(record.get("global_step", record.get("train/step", 0)))
                    except (ValueError, TypeError):
                        state["offset"] = stream.tell()
                        continue
                    logger.log(record, step)
                    state["offset"] = stream.tell()
                _save(state_path, state)
                if once or _trainer_finished(out, trainer_pid, started_at):
                    break
                time.sleep(poll_seconds)
    finally:
        logger.finish()
        state["state"] = "finished"
        _save(state_path, state)
        _save(connection_path, state)
        lock.close()
    print(json.dumps({"state": "finished", "url": state["url"]}), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--entity", required=True)
    parser.add_argument("--project", default="LASO-baseline")
    parser.add_argument("--trainer-pid", type=int)
    parser.add_argument("--poll-seconds", type=float, default=10)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interim-test-epoch", type=int)
    parser.add_argument("--final-test-epoch", type=int)
    args = parser.parse_args()
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds는 양수여야 합니다.")
    raise SystemExit(sync(**vars(args)))


if __name__ == "__main__":
    main()
