"""GPU 0·2·3의 승인된 비교 실험 대기열. 기본 실행은 파일 변경 없는 dry-run."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/espresso_repro_audit_20261207"
MANIFEST = BASE / "manifest.json"
LAUNCHER = ROOT / "scripts/launch_espresso_audit.py"
TZ = ZoneInfo("Asia/Seoul")
DEADLINE = datetime(2026, 12, 7, 19, 0, tzinfo=TZ)
# GPU 1은 조회·실행 대상에서 모두 제외한다.
GPUS = {
    0: "GPU-2c059e6e-4337-fcb1-17d6-edc7e70ac897",
    2: "GPU-e0f47558-81e5-d77d-188f-409cab68db12",
    3: "GPU-b1fb191a-5076-af2a-9da6-9fb02eee2818",
}
CHAINS = {
    0: ["text_lr_1e6_unseen", "scaled_dot_unseen"],
    2: ["text_lr_1e6_seen", "sentence_query_unseen", "adam_seen"],
    3: ["scaled_dot_seen", "adam_unseen", "frozen_text_unseen"],
}
TERMINAL = {"complete", "halted", "skipped_deadline"}


def now():
    return datetime.now(TZ)


def read_json(path):
    return json.loads(path.read_text())


def isolated_pid_namespace():
    # Codex 파일 시스템은 공유되지만 sandbox의 /proc에는 host PID가 없다.
    return Path("/proc/1/comm").read_text().strip().startswith("codex-linux-san")


def alive(pid):
    if isolated_pid_namespace():
        return None
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        # 좀비 프로세스를 실행 중인 작업으로 취급하지 않는다.
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def classify(job, status, failure, live):
    """완료 증거가 없는 사망·중단 작업은 자동 재시작하지 않는다."""
    if failure:
        return "halted", "failure.json 존재"
    state = str(status.get("state", "")).lower()
    reason = str(status.get("stop_reason", "")).lower()
    if state in {"failed", "failure", "stopped", "cancelled", "canceled", "interrupted"}:
        return "halted", f"이전 작업 상태: {state}"
    if status.get("done") is True:
        if status.get("epoch") != 50 or job.get("target_epochs") != 50:
            return "halted", "50 epoch 완료 조건 불충족"
        if reason not in {"", "maximum_epochs"}:
            return "halted", f"정상 종료가 아닌 중단 사유: {reason}"
        return "complete", "50 epoch 정상 완료"
    if reason and reason != "maximum_epochs":
        return "halted", f"이전 작업 중단 사유: {reason}"
    if live is None:
        return "waiting", "격리 환경에서 host PID 확인 불가; 실패로 간주하지 않음"
    if not live:
        return "halted", "완료 기록 없이 trainer 프로세스 종료"
    return "waiting", "이전 작업 학습 중"


def inspect_job(name, gpu, jobs):
    job = jobs.get(name)
    if not job:
        return "halted", "manifest에서 이전 작업을 찾지 못함", {}
    expected = (BASE / name).resolve()
    if job.get("gpu") != gpu or Path(job.get("out", "")).resolve() != expected:
        return "halted", "manifest의 GPU 또는 출력 경로 불일치", {}
    if job.get("target_epochs") != 50:
        return "halted", "manifest의 목표 epoch가 50이 아님", {}
    status_file = expected / "status.json"
    try:
        status = read_json(status_file) if status_file.exists() else {}
    except json.JSONDecodeError:
        return "waiting", "status.json 갱신 중; 다음 poll에서 재확인", {}
    state, reason = classify(job, status, (expected / "failure.json").exists(), alive(job.get("pid")))
    return state, reason, {"epoch": status.get("epoch"), "pid": job.get("pid")}


def duration_minutes(name):
    return 14 if name == "frozen_text_unseen" else (26 if name.endswith("_unseen") else 36)


def fits_deadline(name, timestamp):
    return timestamp + timedelta(minutes=duration_minutes(name) + 3) <= DEADLINE


def command_for(name, gpu):
    if gpu not in GPUS or name not in CHAINS[gpu][1:]:
        raise ValueError("승인된 대기열에 없는 작업")
    variant, setting = name.rsplit("_", 1)
    return [sys.executable, str(LAUNCHER), "--variant", variant, "--setting", setting, "--gpu", str(gpu)]


def gpu_memory(gpu):
    if gpu not in GPUS:
        raise ValueError("허용되지 않은 GPU 조회")
    result = subprocess.run(
        ["nvidia-smi", "-i", GPUS[gpu], "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=15,
    )
    return int(result.stdout.strip())


def inspect_queue(gpu, jobs, timestamp):
    chain = CHAINS[gpu]
    for index, name in enumerate(chain):
        if name in jobs or index == 0:
            state, reason, details = inspect_job(name, gpu, jobs)
            if state != "complete":
                return dict(state=state, current=name, remaining=chain[index + 1:], reason=reason, **details)
            continue
        remaining = chain[index:]
        if (BASE / name).exists():
            return dict(state="halted", current=name, remaining=remaining,
                        reason="manifest 없이 출력 디렉터리가 존재함; 자동 재시작 금지")
        if not fits_deadline(name, timestamp):
            return dict(state="skipped_deadline", current=name, remaining=remaining,
                        skipped=remaining, reason="예상 실행 시간과 여유 3분이 19시 마감을 초과함")
        return dict(state="ready", current=name, remaining=remaining,
                    expected_minutes=duration_minutes(name), slack_minutes=3,
                    expected_finish_with_slack=(timestamp + timedelta(minutes=duration_minutes(name) + 3)).isoformat(),
                    command=command_for(name, gpu), reason="앞선 작업 50 epoch 완료; GPU 메모리 확인 필요")
    return dict(state="complete", current=chain[-1], remaining=[], reason="대기열 모든 작업 정상 완료")


def save_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def tick(state, execute):
    for gpu in GPUS:
        key = str(gpu)
        previous = state["queues"].get(key, {})
        if previous.get("state") in TERMINAL:
            continue
        try:
            # 각 GPU 처리 직전에 최신 manifest를 읽어 다른 실행의 기록을 보존한다.
            jobs = read_json(MANIFEST)["jobs"]
            entry = inspect_queue(gpu, jobs, now())
            if entry["state"] == "ready" and execute:
                memory = gpu_memory(gpu)
                entry["memory_mib"] = memory
                if memory >= 1000:
                    entry.update(state="waiting_gpu", reason="GPU 메모리가 1000 MiB 미만이 될 때까지 대기")
                elif not fits_deadline(entry["current"], now()):
                    entry.update(state="skipped_deadline", skipped=entry["remaining"], reason="실행 직전 마감 조건 불충족")
                else:
                    # 시작 시도를 먼저 저장한다. 런처 실패·중단 뒤에는 자동 재시도하지 않는다.
                    entry.update(state="launching", reason="기존 launcher 호출 중")
                    state["queues"][key] = entry
                    save_state(Path(state["state_path"]), state)
                    result = subprocess.run(entry["command"], cwd=ROOT, text=True, capture_output=True,
                                            stdin=subprocess.DEVNULL, timeout=90)
                    entry["launcher_returncode"] = result.returncode
                    entry["launcher_stdout"] = result.stdout[-16000:]
                    entry["launcher_stderr"] = result.stderr[-4000:]
                    if result.returncode:
                        entry.update(state="halted", reason="launcher 실패; 자동 재시작 금지")
                    else:
                        refreshed = read_json(MANIFEST)["jobs"]
                        if entry["current"] not in refreshed:
                            entry.update(state="halted", reason="launcher 성공 후 manifest 등록 확인 실패")
                        else:
                            job = refreshed[entry["current"]]
                            entry.update(state="waiting", pid=job["pid"], started_at=job["started_at"],
                                         reason="새 실험 시작 완료")
            elif entry["state"] == "ready":
                entry["reason"] = "dry-run: GPU 조회와 launcher 실행은 생략함"
        except Exception as exc:
            entry = dict(state="halted", reason=f"안전 확인 실패; 이 GPU 대기열만 중단: {type(exc).__name__}: {exc}")
        state["queues"][key] = entry
        # 매 step 증가를 로그로 반복하지 않고 상태 전이와 새 실행만 남긴다.
        if (previous.get("state"), previous.get("current")) != (entry.get("state"), entry.get("current")):
            print(json.dumps({"at": now().isoformat(), "gpu": gpu, **entry}, ensure_ascii=False), flush=True)
    state["updated_at"] = now().isoformat()


def self_test():
    job = {"target_epochs": 50}
    assert classify(job, {"done": True, "epoch": 50}, False, False)[0] == "complete"
    assert classify(job, {"done": True, "epoch": 49}, False, False)[0] == "halted"
    assert classify(job, {"done": True, "epoch": 50}, True, False)[0] == "halted"
    assert classify(job, {"done": False, "epoch": 50}, False, False)[0] == "halted"
    assert classify(job, {"done": False, "epoch": 20}, False, True)[0] == "waiting"
    assert classify(job, {"done": False, "epoch": 20}, False, None)[0] == "waiting"
    assert classify(job, {"state": "stopped"}, False, True)[0] == "halted"
    assert classify(job, {"done": True, "epoch": 50, "stop_reason": "early_stop"}, False, False)[0] == "halted"
    assert fits_deadline("adam_seen", DEADLINE - timedelta(minutes=39))
    assert not fits_deadline("adam_seen", DEADLINE - timedelta(minutes=39) + timedelta(seconds=1))
    assert fits_deadline("adam_unseen", DEADLINE - timedelta(minutes=29))
    assert fits_deadline("frozen_text_unseen", DEADLINE - timedelta(minutes=17))
    assert set(GPUS) == {0, 2, 3} == set(CHAINS)
    for gpu, chain in CHAINS.items():
        for name in chain[1:]:
            command = command_for(name, gpu)
            assert command[-1] == str(gpu) and "--gpu" in command
    try:
        command_for("adam_seen", 1)
    except ValueError:
        pass
    else:
        raise AssertionError("GPU 1 거부 실패")
    print("자체 검증 통과: 완료·실패·중단·마감 경계·GPU 1 제외")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="실제 대기열 실행; 기본은 한 번의 dry-run")
    parser.add_argument("--poll-seconds", type=float, default=7, help="확인 간격: 5~10초")
    parser.add_argument("--state", type=Path, default=BASE / "queue_plan/state.json")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if Path(sys.prefix).name != "LASO" or not (Path(sys.prefix) / "conda-meta").is_dir():
        parser.error("LASO conda 환경의 Python으로 실행해야 함")
    if not 5 <= args.poll_seconds <= 10:
        parser.error("poll 간격은 5~10초이어야 함")
    if args.execute and isolated_pid_namespace():
        parser.error("host trainer PID가 보이지 않는 Codex sandbox에서는 실제 실행할 수 없음; host 환경에서 실행 필요")
    state_path = args.state.resolve()
    state = dict(schema_version=1, queue_pid=os.getpid(), execute=args.execute,
                 started_at=now().isoformat(), deadline=DEADLINE.isoformat(),
                 state_path=str(state_path), poll_seconds=args.poll_seconds,
                 chains={str(g): c for g, c in CHAINS.items()}, queues={})
    if not args.execute:
        tick(state, False)
        print(json.dumps(state, ensure_ascii=False, indent=2))
        return
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with state_path.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("같은 state 경로에서 대기열 프로세스가 이미 실행 중임")
        if state_path.exists():
            old = read_json(state_path)
            if old.get("chains") != state["chains"] or old.get("deadline") != state["deadline"]:
                parser.error("기존 state의 계획 또는 마감이 일치하지 않음")
            state["queues"] = old.get("queues", {})
            for entry in state["queues"].values():
                if entry.get("state") == "launching":
                    entry.update(state="halted", reason="이전 대기열이 launcher 실행 중 종료됨; 자동 재시작 금지")
        try:
            while now() < DEADLINE:
                tick(state, True)
                save_state(state_path, state)
                if all(entry.get("state") in TERMINAL for entry in state["queues"].values()):
                    break
                time.sleep(args.poll_seconds)
            else:
                state["stop_reason"] = "19시 마감 도달; 추가 실행 금지. 이미 실행 중인 trainer는 종료하지 않음"
                for entry in state["queues"].values():
                    if entry.get("state") not in TERMINAL:
                        entry["monitoring_ended_at_deadline"] = True
                        entry["skipped"] = entry.get("remaining", [])
                        entry["skipped_reason"] = "19시 마감 도달"
        except KeyboardInterrupt:
            state["stop_reason"] = "대기열 수동 중단; 이미 실행 중인 trainer는 종료하지 않음"
        finally:
            state["queue_finished_at"] = now().isoformat()
            save_state(state_path, state)


if __name__ == "__main__":
    main()
