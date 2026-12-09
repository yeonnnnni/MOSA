"""GPU 하나씩 배정해 네 baseline을 실행하고 PID와 실행 조건을 기록한다."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

import psutil

ROOT = Path(__file__).resolve().parents[1]
JOBS = {
    "pointrefer_seen": (0, "GPU-2c059e6e-4337-fcb1-17d6-edc7e70ac897", "pointrefer", "seen", 16),
    "pointrefer_unseen": (1, "GPU-a49013fb-9237-9e67-2523-368996c5d94a", "pointrefer", "unseen", 16),
    "espresso_seen": (2, "GPU-e0f47558-81e5-d77d-188f-409cab68db12", "espresso", "seen", 64),
    "espresso_unseen": (3, "GPU-b1fb191a-5076-af2a-9da6-9fb02eee2818", "espresso", "unseen", 64),
}


def read_json(path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text())


def alive(pid):
    try:
        process = psutil.Process(pid)
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def status(out):
    manifest = read_json(out / "manifest.json", {"jobs": {}})
    for name, job in manifest["jobs"].items():
        progress = read_json(Path(job["out"]) / "status.json", {})
        row = {"job": name, "gpu": job["gpu"], "pid": job["pid"], "alive": alive(job["pid"])}
        row.update(progress)
        print(json.dumps(row, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/baseline_reproduction_20261207")
    parser.add_argument("--only", nargs="+", choices=JOBS, default=list(JOBS))
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    parser.add_argument("--wandb-entity", default="ljy5786-")
    parser.add_argument("--wandb-project", default="LASO-baseline")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--resume", action="store_true", help="중단된 Espresso를 last.pt에서 총 50 epoch까지 재개")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.status:
        status(out)
        return
    if Path(sys.prefix).name != "LASO":
        raise RuntimeError("conda activate LASO로 활성화한 Python에서 실행해야 함")
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = read_json(manifest_path, {"created_at": datetime.now().astimezone().isoformat(), "jobs": {}})
    if args.resume:
        for name in args.only:
            if not name.startswith("espresso_") or name not in manifest["jobs"]:
                raise RuntimeError("--resume은 등록된 Espresso 실행만 --only로 지정해야 함")
            previous = manifest["jobs"][name]
            if alive(previous["pid"]):
                raise RuntimeError(f"기존 실행이 아직 진행 중임: {name}, PID {previous['pid']}")
            job_out = Path(previous["out"])
            if not (job_out / "ckpt/last.pt").exists():
                raise FileNotFoundError(job_out / "ckpt/last.pt")
            progress = read_json(job_out / "status.json", {})
            if progress.get("epoch", 0) >= 50:
                raise RuntimeError(f"이미 50 epoch를 수행한 실행임: {name}")
    for name in args.only:
        if name in manifest["jobs"] and not args.resume:
            previous = manifest["jobs"][name]
            raise RuntimeError(f"이미 등록된 실행임: {name}, PID {previous['pid']}. 기존 실행을 덮어쓰지 않음")
        gpu, uuid, model, setting, batch = JOBS[name]
        module = f"experiments.train_{model}_baseline"
        if not (ROOT / "experiments" / f"train_{model}_baseline.py").exists():
            raise FileNotFoundError(module)
        job_out = out / name
        if job_out.exists() and any(job_out.iterdir()) and not args.resume:
            raise RuntimeError(f"기존 산출물이 있는 경로임: {job_out}")
        job_out.mkdir(exist_ok=True)
        cmd = [sys.executable, "-u", "-m", module, "--setting", setting, "--out", str(job_out),
               "--epochs", "50", "--seed", "42", "--batch-size", str(batch),
               "--workers", "2", "--threads", "2", "--interop-threads", "1", "--log-every", "50",
               "--wandb-mode", args.wandb_mode, "--wandb-entity", args.wandb_entity,
               "--wandb-project", args.wandb_project]
        history = []
        if model == "espresso":
            cmd.extend(["--patience", "0"])
        if args.resume:
            previous = manifest["jobs"][name]
            history = list(previous.get("previous_sessions", []))
            history.append({key: value for key, value in previous.items() if key != "previous_sessions"})
            archive = job_out / "history" / datetime.now().strftime("before_resume_%Y%m%d_%H%M%S_%f")
            archive.mkdir(parents=True)
            # atomic replace 방식의 checkpoint이므로 hard link로 이전 상태를 보존할 수 있음.
            for relative in ("status.json", "protocol.json", "cache_audit.json", "test_metrics.json",
                             "test_predictions.npz", "ckpt/last.pt", "ckpt/final.pt", "ckpt/best.pt"):
                source = job_out / relative
                if source.exists():
                    target = archive / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.link(source, target)
                    if relative in ("test_metrics.json", "test_predictions.npz"):
                        source.unlink()
            (archive / "resume_note.json").write_text(json.dumps({
                "reason": "사용자 요청: 조기 종료 해제 후 총 50 epoch 완주",
                "resume_checkpoint": "ckpt/last.pt", "patience": 0,
                "prior_test_role": "재개 전 중간 평가이며 학습 설정이나 checkpoint 선택에 사용하지 않음",
                "previous_session": previous,
            }, indent=2, ensure_ascii=False) + "\n")
            progress = read_json(job_out / "status.json", {})
            progress.update(done=False, stop_reason=None, resumed=True, target_epochs=50,
                            early_stopping_enabled=False, state="initializing_resume")
            progress.pop("test", None)
            temporary = job_out / "status.json.tmp"
            temporary.write_text(json.dumps(progress, indent=2, ensure_ascii=False) + "\n")
            temporary.replace(job_out / "status.json")
            cmd.append("--resume")
        env = os.environ.copy()
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=uuid,
                   OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
                   NUMEXPR_NUM_THREADS="1", RAYON_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false",
                   HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1", WANDB_MODE=args.wandb_mode,
                   WANDB_ENTITY=args.wandb_entity, WANDB_PROJECT=args.wandb_project,
                   WANDB_CACHE_DIR=str(ROOT / ".cache/wandb"),
                   WANDB_CONFIG_DIR=str(ROOT / ".cache/wandb/config"))
        with (job_out / "console.log").open("ab", buffering=0) as output:
            process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                       stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        job = {"pid": process.pid, "gpu": gpu, "gpu_uuid": uuid, "model": model,
               "setting": setting, "out": str(job_out), "command": cmd,
               "started_at": datetime.now().astimezone().isoformat()}
        if args.resume:
            job.update(previous_sessions=history, resume_archive=str(archive), target_epochs=50,
                       early_stopping_enabled=False)
        manifest["jobs"][name] = job
        temp = manifest_path.with_suffix(".tmp")
        temp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        temp.replace(manifest_path)
        print(json.dumps({"started": name, **job}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
