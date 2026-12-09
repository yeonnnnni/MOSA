"""GPU 2에서 Seen/Unseen의 추가 단독 대조군을 순차 실행한다."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.evaluate_scene_v3_test import atomic_json, digest, now


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "logs").mkdir(exist_ok=True)
    code = ROOT / "experiments/evaluate_count_scale_controls_v4.py"
    code_sha = digest(code)
    state = dict(started_at=now(), gpu=2, code_sha256=code_sha, jobs={})
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
    for setting in ("seen", "unseen"):
        if digest(code) != code_sha:
            raise RuntimeError("예약 후 평가 소스가 바뀜")
        command = [sys.executable, "-m", "experiments.evaluate_count_scale_controls_v4",
                   "--setting", setting, "--out", str(args.out / setting)]
        logfile = args.out / "logs" / f"{setting}.log"
        with logfile.open("a") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            state["jobs"][setting] = dict(status="running", pid=process.pid, started_at=now(),
                                           command=command, log=str(logfile))
            atomic_json(args.out / "state.json", state)
            result = process.wait()
        state["jobs"][setting].update(status="done" if result == 0 else "failed", exit_code=result, ended_at=now())
        atomic_json(args.out / "state.json", state)
        if result:
            raise RuntimeError(f"{setting} 대조군 평가 실패: {logfile}")
    state.update(done=True, ended_at=now())
    atomic_json(args.out / "state.json", state)
    print(json.dumps(state, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
