"""최종 checkpoint용 장면 cache와 시간 측정만 준비한다. 전체 학습은 실행하지 않는다."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "runs/local_aug_final50_20261207_2154"
GPU_UUIDS = {
    0: "GPU-2c059e6e-4337-fcb1-17d6-edc7e70ac897",
    1: "GPU-a49013fb-9237-9e67-2523-368996c5d94a",
    2: "GPU-e0f47558-81e5-d77d-188f-409cab68db12",
    3: "GPU-b1fb191a-5076-af2a-9da6-9fb02eee2818",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    if (out / "preparation_status.json").exists():
        raise FileExistsError("이미 시작된 준비 작업은 중복 실행하지 않음")
    mutex = threading.Lock()
    state = dict(started_at=datetime.now(timezone.utc).isoformat(), done=False, stage="preparing",
                 full_training_launched=False, jobs={}, errors=[])

    def save():
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        temporary = out / "preparation_status.tmp"
        temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(out / "preparation_status.json")

    def command(setting, split, condition):
        return [sys.executable, "-u", "-m", "experiments.cache_final_scenes", "--checkpoint",
            str(FINAL / "snapshots" / setting / "best.pt"), "--setting", setting,
            "--out", str(out / "cache" / setting), "--split", split, "--condition", condition]

    def train_command(setting, arm, benchmark=False):
        c = [sys.executable, "-u", "-m", "experiments.train_final_scene_snapshot",
            "--checkpoint", str(FINAL / "snapshots" / setting / "best.pt"),
            "--single-cache-root", str(FINAL / "cache" / setting),
            "--scene-cache-root", str(out / "cache" / setting), "--setting", setting,
            "--arm", arm, "--epochs", "12", "--out",
            str(out / ("benchmarks" if benchmark else "runs") / f"{setting}_{arm}")]
        return c + (["--smoke-steps", "20", "--smoke-val-samples", "1215"] if benchmark else ["--wandb-mode", "online"])

    plans = {f"{s}_{arm}": train_command(s, arm) for s in ("seen", "unseen")
             for arm in ("control", "aug", "local", "local_aug")}
    (out / "ready_commands.json").write_text(json.dumps(dict(
        executed=False, commands=plans, environment="conda LASO; CUDA_VISIBLE_DEVICES는 사용 가능한 GPU 하나로 지정",
        scope="단일 물체 GT + 합성 장면 GT; scene validation으로 선택; teacher/anchor 없음",
        source="50epoch 완료 후 validation으로 선정한 최종 frozen snapshot"), ensure_ascii=False, indent=2) + "\n")

    def execute(key, gpu, c):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU_UUIDS[gpu], OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                   PYTHONUNBUFFERED="1", WANDB_MODE="disabled")
        with mutex:
            state["jobs"][key] = dict(gpu=gpu, state="running", command=c,
                                      started_at=datetime.now(timezone.utc).isoformat())
            save()
        with (out / "logs" / f"{key}.log").open("x") as log:
            result = subprocess.run(c, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        with mutex:
            state["jobs"][key].update(state="complete" if result.returncode == 0 else "failed",
                returncode=result.returncode, finished_at=datetime.now(timezone.utc).isoformat())
            if result.returncode:
                state["errors"].append(key)
            save()
        if result.returncode:
            raise RuntimeError(f"{key} 실패: {result.returncode}")

    # GPU는 호출 직전에 비어 있음을 확인한 4개를 사용한다.
    # 각 GPU에는 하나의 자식 프로세스만 올라간다.
    def cache_worker(gpu, setting, augmented):
        if not augmented:
            execute(f"{setting}.val.clean", gpu, command(setting, "val", "clean"))
        condition = "augmented" if augmented else "clean"
        execute(f"{setting}.train.{condition}", gpu, command(setting, "train", condition))

    save()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(cache_worker, *args) for args in
                   ((0, "seen", False), (1, "unseen", False), (2, "seen", True), (3, "unseen", True))]
        for future in futures:
            try:
                future.result()
            except Exception as error:
                print(str(error), flush=True)
    if state["errors"]:
        state["stage"] = "failed"
        save()
        return 1
    state["stage"] = "benchmarking"
    save()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(execute, f"{s}.benchmark.{arm}", gpu, train_command(s, arm, True))
                   for gpu, s, arm in ((0, "seen", "control"), (1, "unseen", "control"),
                                      (2, "seen", "local_aug"), (3, "unseen", "local_aug"))]
        for future in futures:
            try:
                future.result()
            except Exception as error:
                print(str(error), flush=True)
    state["done"] = not state["errors"]
    state["stage"] = "ready" if state["done"] else "failed"
    state["finished_at"] = datetime.now(timezone.utc).isoformat()
    save()
    return 0 if state["done"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
