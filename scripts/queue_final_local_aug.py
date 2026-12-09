"""50에폭 최종 snapshot의 4조건 비교를 GPU별 독립 작업으로 예약한다.

기존 학습·중간 실험·최종 test가 예약한 GPU는 실제 프로세스 종료까지 사용하지 않는다.
다른 프로세스를 종료하지 않으며, 재시작 시 PID·명령·시작 시각과 완료 산출물을 확인한다.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "runs/local_aug_final50_20261207_2154"
CONDITIONS = ("clean", "rotate_z_m45", "rotate_z45", "rotate_x45", "rotate_x_m45", "anisotropic_train")
ARMS = ("control", "local_aug", "aug", "local")
ACTIVE = {"launching", "running"}
FINALIZER_TERMINAL = {"complete", "complete_wandb_failed", "not_selected", "failed"}


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {} if default is None else default


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_code(root):
    record = read(root / "code_ready.json")
    hashes = record.get("source_sha256", {})
    if not hashes:
        raise RuntimeError("code_ready.json의 검증된 소스 목록이 없음")
    for relative, expected in hashes.items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError(f"검증 후 코드가 변경됨: {relative}")


def process_table():
    result = {}
    for directory in Path("/proc").iterdir():
        if not directory.name.isdigit():
            continue
        try:
            fields = (directory / "stat").read_text().rsplit(")", 1)[1].split()
            command = (directory / "cmdline").read_bytes().decode(errors="replace").strip("\0").split("\0")
            if fields[0] != "Z" and command != [""]:
                result[int(directory.name)] = dict(pid=int(directory.name), parent_pid=int(fields[1]), command=command,
                                                   start_ticks=int(fields[19]))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return result


def command_has(process, token):
    return any(argument == token or argument.endswith("/" + token)
               for argument in process.get("command", []))


def active_source_processes(run, processes):
    return [process for process in processes.values() if str(run) in process["command"] and any(
        ("train_espresso_vision" in argument or "evaluate_espresso_audit" in argument)
        and (argument.startswith("experiments.") or argument.endswith(".py"))
        for argument in process["command"])]


def source_readiness(run, setting, processes):
    run = Path(run)
    if (run / "failure.json").exists():
        return False, "원본 학습 failure.json 존재", True
    status = read(run / "status.json")
    if not status.get("done") or status.get("epoch") != 50 or status.get("stop_reason") != "maximum_epochs":
        return False, "원본 학습의 정상 50에폭 완료 대기", False
    active = active_source_processes(run, processes)
    if active:
        return False, f"원본 trainer/worker PID {active[0]['pid']} 실제 종료 대기", False
    validation = read(run / "evaluation_val_best.json")
    if validation.get("overall", {}).get("n") != 1215 or validation.get("split") != "val":
        return False, "최종 best의 전체 validation 평가 대기", False
    if setting == "unseen":
        test = read(run / "test_metrics.json")
        if not status.get("test_evaluated") or test.get("overall", {}).get("n") != 2416 or test.get("split") != "test":
            return False, "원본 unseen 최종 test 완료 대기", False
    return True, "원본 50에폭 및 후처리 완료", False


def same_job_process(job, process):
    return bool(process and process["command"] == job.get("command") and
                (not job.get("start_ticks") or process["start_ticks"] == job["start_ticks"]))


def reservation_reason(index, plan, processes):
    previous = Path(plan["previous_root"])
    if index in (0, 3):
        setting = "seen" if index == 0 else "unseen"
        state = read(previous / f"pipeline_status_{setting}.json")
        if not state.get("done") and state.get("stage") != "failed":
            return f"중간 {setting} pipeline의 전체 작업 완료 대기 ({state.get('stage', '상태 없음')})"
        parent = processes.get(state.get("pid"))
        if parent and command_has(parent, "run_local_aug_snapshot_pipeline.py"):
            return f"중간 {setting} pipeline 프로세스 종료 대기"
        for job in state.get("jobs", []):
            if same_job_process(job, processes.get(job.get("pid"))):
                return f"중간 {setting} pipeline의 등록 child 종료 대기"
        # 저장 직전 manager가 종료되어 PID가 누락된 child도 보수적으로 보호한다.
        for process in processes.values():
            command = process["command"]
            if any(str(previous) in argument for argument in command) and any(
                    "cache_espresso_snapshot" in argument or "train_local_aug_snapshot" in argument for argument in command):
                if "--setting" in command and command[command.index("--setting") + 1] == setting:
                    return f"중간 {setting} pipeline의 미기록 child 종료 대기"
    elif index == 1:
        state = read(plan["seen_finalizer_status"])
        if state.get("stage") not in FINALIZER_TERMINAL:
            return f"seen 최종 test/finalizer 예약 ({state.get('stage', '상태 없음')})"
        if any(command_has(process, "finalize_espresso_vision.py") for process in processes.values()):
            return "seen finalizer 프로세스 실제 종료 대기"
        for process in processes.values():
            command = process["command"]
            if str(plan["source_runs"]["seen"]) in command and any(
                    "evaluate_espresso_audit" in argument for argument in command):
                return "seen finalizer 평가 child 실제 종료 대기"
    elif index == 2:
        run = plan["source_runs"]["unseen"]
        ready, reason, failed = source_readiness(run, "unseen", processes)
        if failed:
            active = active_source_processes(run, processes)
            return "실패한 unseen 원본 trainer/child 실제 종료 대기" if active else None
        if not ready:
            return reason
    return None


def gpu_snapshot(uuids):
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
                                  text=True, timeout=10)
    memory = {row[0].strip(): float(row[1].strip()) / 1024 for row in csv.reader(raw.splitlines()) if row}
    raw = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
                                  text=True, timeout=10)
    pids = {uuid: [] for uuid in uuids}
    for row in csv.reader(raw.splitlines()):
        if row and row[0].strip() in pids:
            pids[row[0].strip()].append(int(row[1]))
    return {index: dict(uuid=uuid, free_gib=memory.get(uuid, 0), processes=pids[uuid])
            for index, uuid in enumerate(uuids)}


def new_job(setting, name, kind, command, out, **extra):
    return dict(id=f"{setting}.{name}", setting=setting, kind=kind, state="pending",
                command=command, out=str(out), **extra)


def prepare_job(root, plan, setting):
    return new_job(setting, "prepare", "prepare", [sys.executable, "-u", "-m", "experiments.prepare_final_local_aug_snapshot",
        "--source-run", plan["source_runs"][setting], "--previous-root", plan["previous_root"],
        "--out-root", str(root), "--setting", setting], root / "snapshots" / setting / "preparation.json")


def setting_jobs(root, setting, preparation):
    checkpoint = preparation["snapshot"]
    cache = preparation["cache_root"]
    missing = {(row["split"], row["condition"]): row for row in preparation["cache_missing"]}
    jobs = []
    for split, condition in [("val", "clean"), *[("train", condition) for condition in CONDITIONS]]:
        command = [sys.executable, "-u", "-m", "experiments.cache_espresso_snapshot", "--checkpoint", checkpoint,
                   "--setting", setting, "--out", cache, "--split", split, "--conditions", condition,
                   "--batch-size", "16", "--threads", "2", "--memory-cap-gib", "28"]
        job = new_job(setting, f"cache.{split}.{condition}", "cache", command, Path(cache) / f"{split}_{condition}",
                      split=split, condition=condition, checkpoint_sha256=preparation["checkpoint_sha256"],
                      expected_bytes=missing.get((split, condition), {}).get("expected_bytes", 0))
        if (split, condition) not in missing:
            job.update(state="complete", reused_cache=True, finished_at=now())
        jobs.append(job)
    common = [sys.executable, "-u", "-m", "experiments.train_local_aug_snapshot", "--checkpoint", checkpoint,
              "--setting", setting, "--cache-root", cache, "--epochs", "12", "--batch-size", "64", "--microbatch", "32",
              "--seed", "42", "--lr", "0.0001", "--weight-decay", "0.001", "--threads", "2", "--workers", "2",
              "--memory-cap-gib", "28"]
    out = root / "checks" / f"{setting}_local_aug_smoke"
    jobs.append(new_job(setting, "smoke", "smoke", common + ["--out", str(out), "--arm", "local_aug",
                         "--smoke-steps", "2", "--smoke-val-samples", "32", "--wandb-mode", "disabled"], out))
    for arm in ARMS:
        out = root / "runs" / f"{setting}_{arm}"
        jobs.append(new_job(setting, f"train.{arm}", "train", common + ["--out", str(out), "--arm", arm,
                            "--wandb-mode", "online", "--wandb-entity", "ljy5786-", "--wandb-project", "LASO-baseline",
                            "--run-name", f"local-final50-{setting}-{arm}-12ep"], out, arm=arm,
                            checkpoint_sha256=preparation["checkpoint_sha256"]))
    return jobs


def runnable(job, state):
    if job["state"] != "pending" or state["settings"][job["setting"]].get("phase") == "failed":
        return False
    if job["kind"] == "prepare":
        return not any(other["kind"] == "prepare" and other["state"] in ACTIVE for other in state["jobs"].values())
    siblings = [other for other in state["jobs"].values() if other["setting"] == job["setting"]]
    if job["kind"] == "cache":
        return state["jobs"][f"{job['setting']}.prepare"]["state"] == "complete"
    if job["kind"] == "smoke":
        return all(other["state"] == "complete" for other in siblings if other["kind"] == "cache")
    return state["jobs"][f"{job['setting']}.smoke"]["state"] == "complete"


def validate_terminal(job, root):
    out = Path(job["out"])
    if job["kind"] == "prepare":
        result = read(out)
        if result.get("done") is not True or result.get("state") != "prepared" or result.get("setting") != job["setting"]:
            raise RuntimeError("snapshot preparation 완료 산출물이 없음")
        if Path(result["out_root"]).resolve() != root or not Path(result["snapshot"]).is_file():
            raise RuntimeError("snapshot preparation 출력 경로가 다름")
        return
    if (out / "failure.json").exists():
        raise RuntimeError(f"작업 failure.json 존재: {out}")
    if job["kind"] == "cache":
        meta = read(out / "complete.json")
        identity = meta.get("identity", {})
        for key in ("setting", "split", "condition", "checkpoint_sha256"):
            if identity.get(key) != job[key]:
                raise RuntimeError(f"완료 cache identity 불일치: {key}")
        import numpy as np
        array = np.load(out / "features.npy", mmap_mode="r", allow_pickle=False)
        if list(array.shape) != identity.get("array_shape") or array.dtype != np.float16:
            raise RuntimeError("완료 cache 배열 shape/dtype 불일치")
        if (out / "features.npy").stat().st_size != meta.get("array_file_bytes"):
            raise RuntimeError("완료 cache 파일 크기 불일치")
        return
    status = read(out / "status.json")
    if job["kind"] == "smoke":
        if not status.get("done") or status.get("state") != "smoke_passed" or status.get("step") != 2:
            raise RuntimeError("smoke 2 step 정상 완료 산출물이 없음")
        parity = read(out / "initial_adapter_parity.json")
        if parity.get("feature_max_absolute_error") != 0 or parity.get("logits_max_absolute_error") != 0:
            raise RuntimeError("smoke의 초기 adapter parity 확인 실패")
        return
    initial, final = read(out / "initial_val.json"), read(out / "final_val.json")
    if not status.get("done") or status.get("epoch") != 12 or status.get("stop_reason") != "maximum_epochs":
        raise RuntimeError("추가 학습의 정상 12 epoch 완료 산출물이 없음")
    if final.get("overall", {}).get("n") != 1215 or not initial.get("cache_parity", {}).get("passed"):
        raise RuntimeError("전체 validation 또는 초기 baseline parity 확인 실패")
    if final.get("selected_epoch") != status.get("best_epoch") or not 0 <= final["selected_epoch"] <= 12:
        raise RuntimeError("최종 validation checkpoint 선택 기록 불일치")
    if read(out / "protocol.json").get("checkpoint_sha256") != job["checkpoint_sha256"]:
        raise RuntimeError("추가 학습의 원본 snapshot SHA 불일치")
    for relative in ("validation_predictions.npz", "ckpt/best.pt", "ckpt/last.pt"):
        if not (out / relative).is_file():
            raise RuntimeError(f"최종 산출물이 없음: {relative}")
    rows = [json.loads(line) for line in (out / "val_log.jsonl").read_text().splitlines() if line.strip()]
    if [row["epoch"] for row in rows] != list(range(13)):
        raise RuntimeError("epoch0..12 연속 validation 기록이 없음")
    if not math.isclose(max(row["overall"]["aIoU"] for row in rows), status["best_val_aIoU"], abs_tol=1e-7):
        raise RuntimeError("전체 validation 최고 점수와 최종 상태가 다름")


def disk_reservation(root, jobs, minimum_free_gib=30):
    pending = 0
    for job in jobs.values():
        if job["kind"] != "cache" or job["state"] in ("complete", "failed"):
            continue
        allocated = sum(path.stat().st_blocks * 512 for path in Path(job["out"]).glob("*.npy*") if path.is_file())
        pending += max(0, job.get("expected_bytes", 0) - allocated)
    free, margin = shutil.disk_usage(root).free, minimum_free_gib * 2 ** 30
    return dict(free_bytes=free, reserved_remaining_bytes=pending, margin_bytes=margin,
                sufficient=free >= pending + margin)


class Manager:
    def __init__(self, root, plan):
        self.root, self.plan, self.children = root, plan, {}
        self.state = read(root / "queue_status.json") or dict(started_at=now(), jobs={}, errors=[],
            settings={setting: dict(phase="waiting_source", prepared=False) for setting in ("seen", "unseen")})
        self.state.update(pid=os.getpid(), mode="execute", done=False, stage="running")
        (root / "logs").mkdir(exist_ok=True)
        self.last_report = 0
        for job in self.state["jobs"].values():
            if job["state"] == "complete":
                try:
                    validate_terminal(job, root)
                except Exception as error:
                    self.fail(job, f"재시작 시 완료 산출물 확인 실패: {error}")

    def event(self, kind, **fields):
        with (self.root / "queue_events.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(at=now(), kind=kind, **fields), ensure_ascii=False) + "\n")

    def update(self):
        self.state["updated_at"] = now()
        save(self.root / "queue_status.json", self.state)
        summary = ROOT / "scripts/summarize_final_local_aug_queue.py"
        if summary.is_file() and self.plan.get("report_path") and time.monotonic() - self.last_report >= 30:
            self.last_report = time.monotonic()
            try:
                subprocess.run([sys.executable, str(summary), "--root", str(self.root), "--out", self.plan["report_path"], "--once"],
                    cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, check=False, timeout=20)
            except (OSError, subprocess.TimeoutExpired):
                pass

    def fail(self, job, error):
        job.update(state="failed", error=str(error), finished_at=now())
        self.state["settings"][job["setting"]].update(phase="failed", error=str(error), failed_job=job["id"])
        self.event("job_failed", job=job["id"], error=str(error))

    def reconcile(self, processes):
        for job in self.state["jobs"].values():
            if job["state"] not in ACTIVE:
                continue
            matches = [process for process in processes.values() if same_job_process(job, process)]
            if len(matches) > 1 and not job.get("start_ticks"):
                ids = {process["pid"] for process in matches}
                matches = [process for process in matches if process.get("parent_pid") not in ids]
            if len(matches) > 1:
                self.fail(job, "같은 작업 명령의 프로세스가 여러 개 존재함. 자동 조작하지 않음")
                continue
            if matches:
                process = matches[0]
                job.update(state="running", pid=process["pid"], start_ticks=process["start_ticks"])
                continue
            child = self.children.pop(job["id"], None)
            code = child.poll() if child is not None else None
            if child is not None and code is None:
                continue
            try:
                if code not in (None, 0):
                    raise RuntimeError(f"작업 exit code={code}")
                validate_terminal(job, self.root)
                job.update(state="complete", returncode=code, completion_verified=True, finished_at=now())
                self.event("job_complete", job=job["id"], returncode=code)
            except Exception as error:
                self.fail(job, error)

    def expand_prepared(self):
        for setting, state in self.state["settings"].items():
            prepare = self.state["jobs"].get(f"{setting}.prepare")
            if not prepare or prepare["state"] != "complete" or state.get("prepared"):
                continue
            preparation = read(prepare["out"])
            try:
                for job in setting_jobs(self.root, setting, preparation):
                    if job["state"] == "complete":
                        validate_terminal(job, self.root)
                    self.state["jobs"].setdefault(job["id"], job)
                state.update(prepared=True, phase="cache", checkpoint_sha256=preparation["checkpoint_sha256"],
                             source_epoch=preparation["selection"].get("selected_epoch"),
                             same_checkpoint_as_previous=preparation.get("same_checkpoint_as_previous"))
                self.event("setting_prepared", setting=setting, checkpoint_sha256=preparation["checkpoint_sha256"])
            except Exception as error:
                self.fail(prepare, error)

    def launch(self, job, gpu=None):
        verify_code(self.root)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu["uuid"] if gpu else "", OMP_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MPLCONFIGDIR=str(ROOT / ".cache/matplotlib"))
        log = self.root / "logs" / f"{job['id']}.log"
        if log.exists():
            raise FileExistsError(f"작업 로그가 이미 존재함. 자동 중복 실행을 거부함: {log}")
        job.update(state="launching", log=str(log), started_at=now(),
                   gpu_index=gpu["index"] if gpu else None, gpu_uuid=gpu["uuid"] if gpu else None)
        self.update()  # PID 기록 직전 중단된 실행도 command scan으로 재결합할 수 있게 한다.
        with log.open("x") as stream:
            child = subprocess.Popen(job["command"], cwd=ROOT, env=env, stdout=stream,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        self.children[job["id"]] = child
        process = process_table().get(child.pid)
        job.update(state="running", pid=child.pid, start_ticks=process["start_ticks"] if process else None)
        self.event("job_started", job=job["id"], pid=child.pid, gpu=job["gpu_index"])
        self.update()

    def tick(self):
        processes = process_table()
        self.reconcile(processes)
        self.expand_prepared()
        for setting, state in self.state["settings"].items():
            if state.get("phase") in ("failed", "complete"):
                continue
            ready, reason, failure = source_readiness(self.plan["source_runs"][setting], setting, processes)
            state["waiting_reason"] = reason
            if failure:
                state.update(phase="failed", error=reason)
            elif ready and f"{setting}.prepare" not in self.state["jobs"]:
                job = prepare_job(self.root, self.plan, setting)
                self.state["jobs"][job["id"]] = job
                state["phase"] = "preparing"
        self.state["disk"] = disk_reservation(self.root, self.state["jobs"], self.plan.get("minimum_free_disk_gib", 30))
        for job in self.state["jobs"].values():
            if job["kind"] == "prepare" and runnable(job, self.state):
                try:
                    self.launch(job)
                except Exception as error:
                    self.fail(job, error)
                break
        try:
            observed = gpu_snapshot(self.plan["gpu_uuids"])
        except Exception as error:
            self.state["gpu_error"] = f"GPU 상태 조회 대기: {type(error).__name__}"
            observed = {}
        slots = {}
        for index, gpu in observed.items():
            reason = reservation_reason(index, self.plan, processes)
            if index in (0, 3):
                setting = "seen" if index == 0 else "unseen"
                predecessor = read(Path(self.plan["previous_root"]) / f"pipeline_status_{setting}.json")
                warning = f"중간 {setting} pipeline 실패: 완료로 간주하지 않고 프로세스 종료 후 GPU만 재사용함"
            elif index == 1:
                predecessor = read(self.plan["seen_finalizer_status"])
                warning = "seen 최종 finalizer 실패: 실패 결과를 보존하고 프로세스 종료 후 GPU만 재사용함"
            else:
                predecessor = dict(stage="failed") if (Path(self.plan["source_runs"]["unseen"]) / "failure.json").exists() else {}
                warning = "unseen 원본 학습 실패: unseen 추가 학습은 중단하고 프로세스 종료 후 GPU2를 다른 setting에만 재사용함"
            if predecessor.get("stage") == "failed" and warning not in self.state.setdefault("warnings", []):
                self.state["warnings"].append(warning)
                self.event("predecessor_failed", gpu=index, warning=warning)
            active = next((job["id"] for job in self.state["jobs"].values()
                           if job["state"] in ACTIVE and job.get("gpu_index") == index), None)
            slots[str(index)] = dict(gpu, released=reason is None, idle=not gpu["processes"] and not active,
                                     waiting_reason=reason or ("다른 GPU 프로세스 종료 대기" if gpu["processes"] else None),
                                     active_job=active)
            if reason or gpu["processes"] or active or gpu["free_gib"] < 44:
                continue
            eligible = [job for job in self.state["jobs"].values() if job["kind"] != "prepare" and runnable(job, self.state)]
            if not eligible:
                continue
            if not self.state["disk"]["sufficient"]:
                slots[str(index)]["waiting_reason"] = "미완료 cache 전체 예약량 및 protocol 최소 여유 공간 확보 대기"
                continue
            job = eligible[0]
            # 이전 슬롯 launch 동안 타 프로세스가 시작했는지 할당 직전에 다시 읽는다.
            try:
                refreshed = gpu_snapshot(self.plan["gpu_uuids"])[index]
            except Exception as error:
                slots[str(index)]["waiting_reason"] = f"GPU 상태 재확인 대기: {type(error).__name__}"
                continue
            if refreshed["processes"] or refreshed["free_gib"] < 44:
                continue
            try:
                self.launch(job, dict(refreshed, index=index))
                slots[str(index)].update(active_job=job["id"], idle=False)
            except Exception as error:
                self.fail(job, error)
        self.state["gpu_slots"] = slots
        for setting, state in self.state["settings"].items():
            if state.get("phase") == "failed":
                continue
            jobs = [job for job in self.state["jobs"].values() if job["setting"] == setting]
            training = [job for job in jobs if job["kind"] == "train"]
            if len(training) == 4 and all(job["state"] == "complete" for job in training):
                state.update(phase="complete", waiting_reason=None, completed_at=now())
            elif any(job["kind"] == "train" and job["state"] in ACTIVE for job in jobs):
                state.update(phase="training", waiting_reason=None)
            elif any(job["kind"] == "smoke" and job["state"] in ACTIVE for job in jobs):
                state.update(phase="smoke", waiting_reason=None)
        terminal = all(state["phase"] in ("complete", "failed") for state in self.state["settings"].values())
        terminal &= not any(job["state"] in ACTIVE for job in self.state["jobs"].values())
        if terminal:
            self.state.update(done=all(state["phase"] == "complete" for state in self.state["settings"].values()),
                              stage="complete" if all(state["phase"] == "complete" for state in self.state["settings"].values())
                              else "finished_with_failures", finished_at=now())
        self.update()
        return terminal


def cpu_check():
    """GPU 조회와 프로세스 실행 없이 readiness·예약·DAG·중복·실패 격리를 검증."""
    with tempfile.TemporaryDirectory(prefix="final_local_queue_check_") as directory:
        root = Path(directory)
        for name in ("seen", "unseen", "previous"):
            (root / name).mkdir()
        plan = dict(previous_root=str(root / "previous"), source_runs={s: str(root / s) for s in ("seen", "unseen")},
                    seen_finalizer_status=str(root / "finalizer.json"))
        assert not source_readiness(root / "seen", "seen", {})[0]
        for setting in ("seen", "unseen"):
            save(root / setting / "status.json", dict(done=True, epoch=50, stop_reason="maximum_epochs", test_evaluated=True))
            save(root / setting / "evaluation_val_best.json", dict(split="val", overall=dict(n=1215)))
            save(root / setting / "test_metrics.json", dict(split="test", overall=dict(n=2416)))
        process = dict(pid=123, start_ticks=234, command=["python", "-m", "experiments.train_espresso_vision_parallel",
                                                        "--out", str(root / "seen")])
        assert not source_readiness(root / "seen", "seen", {123: process})[0]
        assert source_readiness(root / "seen", "seen", {})[0]
        assert source_readiness(root / "unseen", "unseen", {})[0]
        save(root / "unseen" / "test_metrics.json", dict(split="test", overall=dict(n=24)))
        assert not source_readiness(root / "unseen", "unseen", {})[0]
        save(root / "unseen" / "test_metrics.json", dict(split="test", overall=dict(n=2416)))
        assert reservation_reason(0, plan, {})
        child = dict(pid=77, command=["python", "worker"], start_ticks=432)
        save(root / "previous/pipeline_status_seen.json", dict(done=True, pid=99, jobs=[child]))
        assert reservation_reason(0, plan, {77: child})
        assert reservation_reason(0, plan, {}) is None
        save(root / "previous/pipeline_status_seen.json", dict(done=False, stage="failed", pid=99, jobs=[child]))
        assert reservation_reason(0, plan, {77: child})
        assert reservation_reason(0, plan, {}) is None
        save(root / "finalizer.json", dict(stage="evaluating_test"))
        assert reservation_reason(1, plan, {})
        save(root / "finalizer.json", dict(stage="complete_wandb_failed"))
        finalizer = dict(pid=100, command=["python", "scripts/finalize_espresso_vision.py"], start_ticks=1)
        assert reservation_reason(1, plan, {100: finalizer})
        assert reservation_reason(1, plan, {}) is None
        save(root / "finalizer.json", dict(stage="failed"))
        assert reservation_reason(1, plan, {100: finalizer})
        evaluator = dict(pid=101, command=["python", "-m", "experiments.evaluate_espresso_audit", "--run", str(root / "seen")])
        assert reservation_reason(1, plan, {101: evaluator})
        assert reservation_reason(1, plan, {}) is None
        assert reservation_reason(2, plan, {}) is None
        save(root / "unseen/failure.json", dict(error="fixture"))
        unseen_process = dict(process, command=["python", "-m", "experiments.train_espresso_vision_parallel",
                                               "--out", str(root / "unseen")])
        assert reservation_reason(2, plan, {123: unseen_process})
        assert reservation_reason(2, plan, {}) is None
        assert source_readiness(root / "unseen", "unseen", {})[2]
        prep = dict(snapshot="/snapshot/best.pt", cache_root=str(root / "cache"), checkpoint_sha256="a" * 64,
                    cache_missing=[dict(split=split, condition=condition, expected_bytes=1000)
                                   for split, condition in [("val", "clean"), *[("train", x) for x in CONDITIONS]]])
        jobs = setting_jobs(root, "seen", prep)
        state = dict(settings={s: dict(phase="cache") for s in ("seen", "unseen")}, jobs={j["id"]: j for j in jobs})
        state["jobs"]["seen.prepare"] = dict(id="seen.prepare", setting="seen", kind="prepare", state="complete")
        assert sum(runnable(j, state) for j in jobs) == 7
        for job in jobs:
            if job["kind"] == "cache":
                job["state"] = "complete"
        assert [j["kind"] for j in jobs if runnable(j, state)] == ["smoke"]
        state["jobs"]["seen.smoke"]["state"] = "complete"
        assert [j["arm"] for j in jobs if runnable(j, state)] == list(ARMS)
        state["jobs"]["seen.train.control"]["state"] = "running"
        assert len([j for j in jobs if runnable(j, state)]) == 3
        state["settings"]["seen"]["phase"] = "failed"
        assert not any(runnable(j, state) for j in jobs)
        unseen = new_job("unseen", "cache.test", "cache", [], root / "unseen_cache")
        state["jobs"]["unseen.prepare"] = dict(state="complete", setting="unseen", kind="prepare")
        assert runnable(unseen, state)
        assert same_job_process(child, child)
        assert not same_job_process(child, dict(child, start_ticks=999))
        assert not same_job_process(child, dict(child, command=["python", "unrelated"]))
        manager = Manager(root, plan)
        prepared = root / "snapshots/seen/preparation.json"
        prepared.parent.mkdir(parents=True)
        snapshot = prepared.parent / "best.pt"
        snapshot.write_bytes(b"CPU fixture")
        save(prepared, dict(done=True, state="prepared", setting="seen", out_root=str(root), snapshot=str(snapshot)))
        recorded = new_job("seen", "prepare", "prepare", child["command"], prepared)
        recorded.update(state="running", pid=77, start_ticks=432)
        manager.state["jobs"][recorded["id"]] = recorded
        manager.reconcile({77: child})
        assert recorded["state"] == "running"
        manager.reconcile({})
        assert recorded["state"] == "complete" and recorded["completion_verified"]
        save(root / "queue_status.json", manager.state)
        restarted = Manager(root, plan)
        assert restarted.state["jobs"][recorded["id"]]["state"] == "complete"
        failed = new_job("unseen", "prepare", "prepare", ["python", "missing"], root / "absent.json")
        failed.update(state="running", pid=78, start_ticks=433)
        restarted.state["jobs"][failed["id"]] = failed
        restarted.reconcile({})
        assert failed["state"] == "failed" and restarted.state["settings"]["unseen"]["phase"] == "failed"
        assert restarted.state["settings"]["seen"]["phase"] != "failed"
        with (root / "mock.lock").open("a") as first, (root / "mock.lock").open("a") as second:
            fcntl.flock(first, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise AssertionError("동일 root의 manager lock 중복 획득이 허용됨")
    return dict(source_readiness=True, actual_process_exit_required=True, unseen_test_required=True,
                pipeline_child_reservation=True, finalizer_reservation=True, dag_cache_smoke_four_arms=True,
                failed_predecessor_release_only_after_process_exit=True,
                completed_and_running_jobs_not_relaunched=True, failure_isolated_by_setting=True,
                manager_restart_reattach_and_terminal_validation=True, duplicate_manager_lock_rejected=True,
                pid_command_starttime_identity=True, gpu_calls=0, child_processes_started=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=15)
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    if args.cpu_check:
        print(json.dumps(cpu_check(), ensure_ascii=False, indent=2))
        return 0
    root = args.root.resolve()
    plan = read(root / "protocol.json")
    if not plan:
        raise RuntimeError("protocol.json이 없음")
    if not args.execute:
        print(json.dumps(dict(mode="dry-run", writes=False, gpu_calls=False, launches=False,
              source_runs=plan["source_runs"], previous_root=plan["previous_root"],
              finalizer_terminal_stages=sorted(FINALIZER_TERMINAL), execution_order=list(ARMS),
              policy="최종 50에폭 best가 중간 snapshot과 같아도 4조건 모두 새 실행; cache만 재사용"), ensure_ascii=False, indent=2))
        return 0
    if not 1 <= args.poll_seconds <= 60:
        parser.error("poll-seconds는 1..60이어야 함")
    if os.readlink("/proc/self/ns/pid") != plan["host_pid_namespace"]:
        raise RuntimeError("host PID namespace에서 실행해야 함")
    if len(plan["gpu_uuids"]) != 4 or len(set(plan["gpu_uuids"])) != 4:
        raise ValueError("물리 GPU0..3 UUID 네 개가 필요함")
    guard = (root / "queue.lock").open("a")
    try:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("동일 root의 queue manager가 이미 실행 중임")
    verify_code(root)
    manager = Manager(root, plan)
    manager.event("manager_started", pid=os.getpid())
    try:
        while not manager.tick():
            time.sleep(args.poll_seconds)
        return 0 if manager.state["done"] else 1
    except BaseException as error:
        manager.state.update(stage="manager_stopped", error=f"{type(error).__name__}: {error}")
        manager.event("manager_stopped", error=f"{type(error).__name__}: {error}")
        manager.update()
        raise
    finally:
        guard.close()


if __name__ == "__main__":
    raise SystemExit(main())
