"""합성 장면을 포함한 최종 snapshot 8조건을 빈 GPU에 한 개씩 배정한다."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAMES = ("experiments/train_final_scene_snapshot.py", "experiments/train_local_aug_snapshot.py",
    "experiments/local_field.py", "experiments/cache_final_scenes.py", "experiments/final_scene_data.py",
    "experiments/scene_data.py", "experiments/scene_metrics.py", "experiments/baseline_logging.py",
    "experiments/train_espresso_baseline.py", "espresso/espresso/model.py", "espresso/espresso/data.py",
    "scripts/queue_final_scene_trials.py")


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def gpu_snapshot():
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"], text=True)
    gpus = {int(line.split(",")[0]): dict(uuid=line.split(",")[1].strip(), processes=[])
            for line in rows.splitlines() if line.strip()}
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True)
    for row in apps.splitlines():
        if not row.strip():
            continue
        uuid, pid = [value.strip() for value in row.split(",")]
        for gpu in gpus.values():
            if gpu["uuid"] == uuid:
                gpu["processes"].append(int(pid))
    return gpus


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--poll-seconds", type=float, default=10)
    a = p.parse_args()
    out, prepared = a.out.resolve(), a.prepared_root.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out / "queue_status.json").exists():
        raise FileExistsError("이미 시작한 대기열은 중복 실행하지 않음; 상태를 확인해야 함")
    preparation = json.loads((prepared / "preparation_status.json").read_text())
    if not preparation.get("done") or preparation.get("errors"):
        raise ValueError("장면 cache와 benchmark 준비가 정상 완료되지 않음")
    if not json.loads((prepared / "checks/checkpoint_restore.json").read_text()).get("passed"):
        raise ValueError("checkpoint 복원 점검이 완료되지 않음")
    commands = json.loads((prepared / "ready_commands.json").read_text())["commands"]
    sources = {name: digest(ROOT / name) for name in SOURCE_NAMES}
    atomic(out / "code_ready.json", dict(source_sha256=sources, created_at=now()))
    (out / "logs").mkdir(exist_ok=True)
    order = ["seen_local_aug", "unseen_local_aug", "seen_control", "unseen_control",
             "seen_local", "unseen_local", "seen_aug", "unseen_aug"]
    jobs = {}
    for name in order:
        command = list(commands[name])
        command[command.index("--out") + 1] = str(out / "runs" / name)
        setting, arm = name.split("_", 1)
        timing_arm = "local_aug" if arm in ("local", "local_aug") else "control"
        benchmark = json.loads((prepared / "benchmarks" / f"{setting}_{timing_arm}" / "benchmark.json").read_text())
        estimate = benchmark["estimated_train_12_epochs_seconds"] + 14 * benchmark["initial_validation_seconds"] + 25
        jobs[name] = dict(state="pending", setting=setting, arm=arm, command=command,
                         out=str(out / "runs" / name), estimated_seconds=estimate)
    state = dict(pid=os.getpid(), started_at=now(), updated_at=now(), done=False, stage="running",
                 prepared_root=str(prepared), jobs=jobs, errors=[], source_sha256=sources,
                 epoch_budget=12, test_used=False, gpu_policy="비어 있는 GPU 0/1/2/3에서 한 실험씩 실행")
    active = {}

    def persist():
        state["updated_at"] = now()
        atomic(out / "queue_status.json", state)
        summary = []
        for name, job in jobs.items():
            result = dict(name=name, state=job["state"], gpu=job.get("gpu"),
                          started_at=job.get("started_at"), finished_at=job.get("finished_at"))
            run = Path(job["out"])
            for filename, key in (("status.json", "training"), ("final_val.json", "result"), ("wandb.json", "wandb")):
                if (run / filename).is_file():
                    result[key] = json.loads((run / filename).read_text())
            summary.append(result)
        atomic(out / "summary.json", dict(updated_at=state["updated_at"], stage=state["stage"],
                                           done=state["done"], jobs=summary))

    def verified_success(job):
        run = Path(job["out"])
        if (run / "failure.json").exists():
            return False
        status = json.loads((run / "status.json").read_text())
        values = [json.loads(line) for line in (run / "val_log.jsonl").read_text().splitlines() if line.strip()]
        final = json.loads((run / "final_val.json").read_text())
        return (status.get("done") and status.get("phase") == "completed" and status.get("epoch") == 12
                and [row["epoch"] for row in values] == list(range(13))
                and 0 <= final["selected_epoch"] <= 12
                and final["single"]["overall"]["n"] == 1215
                and final["scene"]["overall"]["n_samples"] == 1215
                and all((run / name).is_file() for name in ("ckpt/best.pt", "single_val_predictions.npz",
                                                            "scene_val_predictions.npz", "scene_val_predictions.json")))

    persist()
    while any(job["state"] in ("pending", "running") for job in jobs.values()):
        for gpu, (name, process, handle) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            handle.close()
            job = jobs[name]
            try:
                successful = code == 0 and verified_success(job)
            except Exception as error:
                successful = False
                job["verification_error"] = str(error)
            job.update(state="complete" if successful else "failed", returncode=code,
                       finished_at=now(), elapsed_seconds=time.time() - job["started_unix"])
            if not successful:
                state["errors"].append(name)
            del active[gpu]
            print(f"[finish] {name} {job['state']}", flush=True)
        changed = [name for name, sha in sources.items() if not (ROOT / name).is_file() or digest(ROOT / name) != sha]
        if changed:
            state["source_changed"] = changed
            for name, job in jobs.items():
                if job["state"] == "pending":
                    job.update(state="blocked_source_changed", reason="예약 이후 실행 코드가 변경됨")
                    state["errors"].append(name)
        try:
            slots = gpu_snapshot()
            state["gpu_slots"] = slots
            state.pop("gpu_query_error", None)
        except Exception as error:
            slots = {}
            state["gpu_query_error"] = str(error)
        if not changed:
            for gpu in (0, 1, 2, 3):
                if gpu in active or gpu not in slots or slots[gpu]["processes"]:
                    continue
                pending = next((name for name in order if jobs[name]["state"] == "pending"), None)
                if pending is None:
                    break
                job = jobs[pending]
                if Path(job["out"]).exists():
                    job.update(state="failed", reason="기존 실험 출력이 있어 중복 실행하지 않음")
                    state["errors"].append(pending)
                    continue
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=slots[gpu]["uuid"],
                           OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1", WANDB_MODE="online")
                handle = (out / "logs" / f"{pending}.log").open("x")
                process = subprocess.Popen(job["command"], cwd=ROOT, env=env, stdout=handle,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                job.update(state="running", gpu=gpu, gpu_uuid=slots[gpu]["uuid"], pid=process.pid,
                           started_at=now(), started_unix=time.time())
                active[gpu] = pending, process, handle
                print(f"[start] {pending} GPU {gpu} pid={process.pid}", flush=True)
        persist()
        if active or any(job["state"] == "pending" for job in jobs.values()):
            time.sleep(a.poll_seconds)
    state.update(done=not state["errors"], stage="complete" if not state["errors"] else "finished_with_errors",
                 finished_at=now())
    persist()
    return 0 if state["done"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
