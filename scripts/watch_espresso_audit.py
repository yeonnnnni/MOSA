"""진행 중인 비교 실험의 문서·곡선을 갱신하는 읽기 전용 모니터.

학습 프로세스를 중단하거나 재실행하지 않는다. 학습 종료 후 자동으로 끝난다.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "runs/espresso_repro_audit_20261207"


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="CPU에서 한 번 갱신하고 종료")
    args = parser.parse_args()
    last_plot = 0.0
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", MPLCONFIGDIR=str(ROOT / ".cache/matplotlib"))
    while True:
        jobs = read(AUDIT / "manifest.json").get("jobs", {})
        active, stopped_without_status, active_details = [], [], []
        for name, job in jobs.items():
            status = read(Path(job["out"]) / "status.json")
            if status.get("done") or status.get("state") == "stopped":
                continue
            if alive(job["pid"]):
                active.append(name)
                active_details.append(dict(name=name, setting=job["setting"],
                                           physical_gpus=job.get("gpus", [job["gpu"]]),
                                           epoch=status.get("epoch", 0), target_epochs=job.get("target_epochs", 50)))
            else:
                stopped_without_status.append(name)
        should_exit = bool(jobs) and not active
        final = should_exit and not stopped_without_status
        subprocess.run([sys.executable, "scripts/summarize_espresso_audit.py"], cwd=ROOT,
                       env=env, check=False, stdout=subprocess.DEVNULL)
        if time.monotonic() - last_plot > 300 or final:
            subprocess.run([sys.executable, "scripts/plot_espresso_audit.py"], cwd=ROOT,
                           env=env, check=False, stdout=subprocess.DEVNULL)
            subprocess.run([sys.executable, "scripts/plot_espresso_vision_progress.py"], cwd=ROOT,
                           env=env, check=False, stdout=subprocess.DEVNULL)
            subprocess.run([sys.executable, "-B", "-m", "experiments.summarize_espresso_paired"],
                           cwd=ROOT, env=env, check=False, stdout=subprocess.DEVNULL)
            last_plot = time.monotonic()
        status = dict(updated_at=datetime.now().astimezone().isoformat(), active=active, active_details=active_details,
                      stopped_without_final_status=stopped_without_status, finished=final,
                      policy="read-only monitoring; no automatic stop/restart/test")
        target = AUDIT / "monitor_status.json"
        temporary = target.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(target)
        print(json.dumps(status, ensure_ascii=False), flush=True)
        if should_exit or args.once:
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
