"""크기·위치 유지 단독 학습 대조군 8개와 공통 장면 Test를 GPU 0/1/2로 실행한다.

기존 M_n, source A, Ours E와 원본 manifest는 보존한다. 새 S_n은 원래
장면의 대상 2,048점만 학습하고 M_n과 동일한 전체 장면 Val/Test를 사용한다.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE = Path("/4T/data/affordance")
DATA = BASE / "datasets/scene_count_layout_v4_20261208"
SCENE_CACHE = BASE / "cache/count_layout_v4_20261208"
CACHE = BASE / "cache/matched_single_count_v6_20261208"
OLD_RUN = BASE / "runs/count_layout_v4_20261208_1920"
OLD_NEIGHBORS = BASE / "cache/scene_v3_neighbors_20261208"
PYTHON = "/home/user/anaconda3/envs/LASO/bin/python"
MIN_FREE_GIB = 30


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def command(script, **kwargs):
    result = [PYTHON, str(ROOT / "experiments" / script)]
    for key, value in kwargs.items():
        if value is None or value is False:
            continue
        result.append("--" + key.replace("_", "-"))
        if value is not True:
            result.append(str(value))
    return result


def make_plan(out):
    jobs, pairs = [], []
    fingerprints, manifests, sources = {}, {}, set()
    order = [(5, "seen"), (5, "unseen"), (2, "seen"), (2, "unseen"),
             (3, "seen"), (3, "unseen"), (4, "seen"), (4, "unseen")]

    def add(jid, role, deps=(), **values):
        jobs.append(dict(id=jid, role=role, deps=list(deps), **values))
        return jid

    for n, setting in order:
        key = f"n{n}_{setting}"
        reference = OLD_RUN / "training" / f"E_count{n}_{setting}"
        original = json.loads((reference / "protocol.json").read_text())
        original_result = json.loads((reference / "results.json").read_text())
        if not original_result["done"] or original_result["epochs_completed"] != 12:
            raise ValueError("완료한 M_n 12epoch 비교만 허용함")
        source = Path(original["source_checkpoint"])
        if digest(source) != original["source_checkpoint_sha256"]:
            raise ValueError("source A fingerprint 불일치")
        val_manifest = DATA / f"val_n{n}.json"
        train_manifest = DATA / f"{setting}_train_n{n}.json"
        model_name = f"S_count{n}_{setting}"
        training = out / "training" / model_name
        cache = CACHE / setting / f"train_n{n}"
        val_cache = (SCENE_CACHE / "bundles" / setting / f"val_n{n}" if n <= 3
                     else SCENE_CACHE / setting / f"val_n{n}")
        val_neighbors = OLD_NEIGHBORS / "val" if n <= 3 else SCENE_CACHE / "neighbors/val"
        m = json.loads(train_manifest.read_text())
        geometries = len(m["geometries"])
        # FP16 448D 특징 + FP32 좌표 + uint16 k24 indices + FP32 거리.
        cache_bytes = geometries * 2048 * (448*2 + 3*4 + 24*6) + 64*2**20
        cache_job = add(f"cache_{key}", "cache", priority=60,
            storage_bytes=cache_bytes, storage_dir=str(cache),
            command=command("cache_matched_single_count_v6.py", manifest=train_manifest,
                checkpoint=source, setting=setting, out=cache, batch_size=8,
                workers=2, threads=2, parity=True), marker=str(cache / "complete.json"))
        train_command = command("train_matched_single_count_v6.py", checkpoint=source,
                setting=setting, train_counts=n, train_domain="matched_single",
                train_manifest=train_manifest, val_manifest=val_manifest,
                train_cache=cache, val_cache=val_cache, train_neighbors=cache,
                val_neighbors=val_neighbors, paired_scene_run=reference, out=training,
                workers=4, threads=2, epochs=12, seed=42, batch_size=64,
                microbatch=32, max_microbatch_points=131072, wandb_mode="offline")
        smoke = (n, setting) in order[:3]
        smoke_job = f"smoke_{key}" if smoke else f"smoke_n5_{setting}"
        if smoke:
            smoke_command = copy.copy(train_command)
            smoke_command[smoke_command.index("--out")+1] = str(out / "smoke_training" / model_name)
            smoke_command[smoke_command.index("--wandb-mode")+1] = "disabled"
            smoke_command += ["--smoke-steps", "2", "--smoke-val-samples", "32"]
            add(smoke_job, "train", deps=[cache_job], priority=115,
                storage_bytes=6*2**30, storage_dir=str(out / "smoke_training" / model_name),
                command=smoke_command, marker=str(out / "smoke_training" / model_name / "benchmark.json"))
        train_job = add(f"train_{key}", "train", deps=[cache_job, smoke_job], priority=100,
            storage_bytes=8*2**30, storage_dir=str(training), command=train_command,
            marker=str(training / "results.json"))
        eval_jobs = []
        for suite, part in (("count", "test"), ("layout", "test_layout")):
            destination = out / "eval" / f"{model_name}_{suite}"
            eval_jobs.append(add(f"eval_{key}_{suite}", "eval", deps=[train_job], priority=110,
                command=command("evaluate_count_layout_v4.py", checkpoint=training / "ckpt/best.pt",
                    setting=setting, manifest=DATA / f"{part}.json",
                    feature_cache=(SCENE_CACHE / "bundles" / setting / "test" if suite == "count"
                                   else SCENE_CACHE / setting / part),
                    neighbor_cache=SCENE_CACHE / "neighbors" / part,
                    out=destination, microbatch=12, cpu_threads=2, workers=2,
                    label=f"S_count{n}"), marker=str(destination / "results.json")))
        add(f"cleanup_{key}", "cleanup", deps=eval_jobs, priority=120,
            cache=str(cache), training=str(training),
            smoke_training=str(out / "smoke_training" / model_name) if smoke else None,
            marker=str(out / "cleanup" / f"{key}.json"))
        pairs.append(dict(setting=setting, train_count=n, single_training=str(training),
                          scene_training=str(reference),
                          single_evaluation=str(out / "eval" / f"{model_name}_count"),
                          scene_evaluation=str(OLD_RUN / "eval" / f"E_count{n}_{setting}_count")))
        for p in (reference / "protocol.json", reference / "results.json", source,
                  Path(original_result["best_checkpoint"])):
            fingerprints[str(p)] = digest(p)
        for p in (train_manifest, val_manifest, DATA / "test.json", DATA / "test_layout.json"):
            manifests[str(p)] = digest(p)
        sources.add(str(source))

    files = ["run_matched_single_count_v6.py", "train_matched_single_count_v6.py",
             "cache_matched_single_count_v6.py", "report_matched_single_count_v6.py",
             "train_count_layout_v4.py", "evaluate_count_layout_v4.py", "cache_count_layout_v4.py",
             "cache_local_neighbors_v3.py", "scene_dataset_v3.py", "local_field_ablation.py",
             "evaluate_scene_v3_test.py", "train_scene_v3_ablation.py", "train_scene_v3_frozen.py"]
    hashes = {str(ROOT / "experiments" / file): digest(ROOT / "experiments" / file) for file in files}
    for file in ("model.py", "metrics.py", "data.py"):
        path = ROOT / "espresso/espresso" / file
        hashes[str(path)] = digest(path)
    ids = {j["id"] for j in jobs}
    if len(ids) != len(jobs) or any(not set(j["deps"]) <= ids for j in jobs):
        raise ValueError("작업 의존성 오류")
    return dict(created_at=now(), gpus=[0, 1, 2], forbidden_gpu=3, jobs=jobs, pairs=pairs,
        new_training_runs=8, gpu_training_smokes=3, source_sha256=hashes, manifest_sha256=manifests,
        preserved_fingerprints=fingerprints, minimum_free_gib=MIN_FREE_GIB,
        concurrency=dict(max_jobs_per_gpu=2, max_cache_jobs_per_gpu=1,
                         max_train_jobs_per_gpu=2, max_feature_cache_jobs=3,
                         note="독립 실행의 유효 batch를 보존하며 학습/캐시/평가를 최대 두 개 겹침"),
        training_policy="S_n: 같은 source A·E full 구조·annotation·12epoch·macro/micro plan; 학습에만 고정 frame 단독 입력",
        selection_policy="M_n과 동일한 전체 장면 n-Val873으로 checkpoint 선택; scene 학습 gradient는 없음",
        evaluation_policy="같은 전체 장면 Test8490과 배치 Test3456; Test로 checkpoint 선택하지 않음",
        effect="M_n(Test n)−S_n(Test n); 크기·위치에 적응한 단독 학습 대비 장면 학습의 추가 이득",
        limitations=["scene Val에 노출되므로 개발 전체가 장면 미노출인 설정은 아님",
                     "문맥·특징·local 이웃·전체점 loss와 주변0 GT 학습 효과가 함께 포함됨",
                     "seed 반복 없음", "기존 Ours E는 유지"])


def select_gpu(job, active, plan):
    if plan["gpus"] != [0, 1, 2] or plan["forbidden_gpu"] != 3:
        raise ValueError("GPU 0/1/2만 허용함")
    choices = []
    for gpu in plan["gpus"]:
        occupants = [item for item in active.values() if item["gpu"] == gpu]
        if len(occupants) >= 2:
            continue
        if job["role"] == "cache" and any(item["job"]["role"] == "cache" for item in occupants):
            continue
        if job["role"] == "train" and sum(item["job"]["role"] == "train" for item in occupants) >= 2:
            continue
        choices.append((len(occupants), sum(item["job"]["role"] != "eval" for item in occupants), gpu))
    return min(choices)[2] if choices else None


def allocated_bytes(directory):
    directory = Path(directory)
    if not directory.exists():
        return 0
    return sum(p.stat().st_blocks * 512 for p in directory.rglob("*") if p.is_file())


def storage_available(job, active):
    remaining = sum(max(0, item["job"].get("storage_bytes", 0) -
                        allocated_bytes(item["job"]["storage_dir"]))
                    for item in active.values() if item["job"].get("storage_dir"))
    return shutil.disk_usage(BASE).free - remaining >= job.get("storage_bytes", 0) + MIN_FREE_GIB * 2**30


def cleanup(job, out):
    cache, training = Path(job["cache"]), Path(job["training"])
    allowed = {CACHE / setting / f"train_n{n}" for setting in ("seen", "unseen") for n in range(2, 6)}
    if cache not in allowed or cache.is_symlink() or not cache.resolve().is_relative_to(CACHE):
        raise ValueError("이번 S_n 임시 cache 이외 삭제 거부")
    if not (cache / "complete.json").exists() or not (training / "results.json").exists():
        raise ValueError("미완료 학습·cache 정리 거부")
    best = training / "ckpt/best.pt"
    best_sha = digest(best)
    record = dict(finished=True, at=now(), cache=str(cache), best_checkpoint=str(best),
                  best_sha256=best_sha, cache_complete_sha256=digest(cache / "complete.json"),
                  files=[], removed_intermediate_checkpoints=[])
    archive = out / "cache_archive" / cache.relative_to(CACHE)
    archive.mkdir(parents=True, exist_ok=True)
    for path in cache.iterdir():
        record["files"].append(dict(name=path.name, bytes=path.stat().st_size))
        if path.suffix in (".json", ".jsonl"):
            shutil.copy2(path, archive / path.name)
    shutil.rmtree(cache)
    for name in ("last.pt", "epoch06.pt"):
        path = training / "ckpt" / name
        if path.exists():
            if path.is_symlink():
                raise ValueError("checkpoint symlink 정리 거부")
            record["removed_intermediate_checkpoints"].append(dict(path=str(path), bytes=path.stat().st_size))
            path.unlink()
    if job.get("smoke_training"):
        smoke = Path(job["smoke_training"])
        if smoke.parent != out / "smoke_training" or smoke.is_symlink():
            raise ValueError("이번 smoke 경로 이외 정리 거부")
        marker = smoke / "benchmark.json"
        if not marker.exists() or not json.loads(marker.read_text()).get("smoke"):
            raise ValueError("미완료 smoke checkpoint 정리 거부")
        for name in ("last.pt", "best.pt"):
            path = smoke / "ckpt" / name
            if path.exists():
                if path.is_symlink():
                    raise ValueError("smoke checkpoint symlink 정리 거부")
                record["removed_intermediate_checkpoints"].append(dict(path=str(path), bytes=path.stat().st_size))
                path.unlink()
    if digest(best) != best_sha:
        raise RuntimeError("선택 best checkpoint 변경 감지")
    write(job["marker"], record)


def state_report(out, plan, state):
    lines = ["# 크기·위치 유지 단독 학습 대조군 실행 상태", "",
             f"갱신: {state['updated_at']}", "",
             "기존 E/M_n을 유지하고 S_n의 학습 입력만 크기·위치를 맞춘 단독 물체로 바꿈.", "",
             "| 작업 | 상태 | GPU |", "|---|---|---|"]
    for job in plan["jobs"]:
        row = state["jobs"][job["id"]]
        lines.append(f"| {job['id']} | {row['status']} | {row.get('gpu', '—')} |")
    (out / "execution.md").write_text("\n".join(lines)+"\n")


def verify_plan(plan):
    for mapping in (plan["source_sha256"], plan["manifest_sha256"], plan["preserved_fingerprints"]):
        for path, expected in mapping.items():
            if digest(path) != expected:
                raise ValueError(f"동결한 소스·입력·기존 결과 변경 감지: {path}")


def verify_final_report(path, expected_pairs):
    report = json.loads(Path(path).read_text())
    if (report.get("done") is not True
            or report.get("completed_pairs") != expected_pairs
            or report.get("planned_pairs") != expected_pairs
            or len(report.get("rows", [])) != expected_pairs
            or any(row.get("status") != "done" for row in report.get("rows", []))):
        raise RuntimeError("최종 보고서에 미완료·감사 실패가 있어 전체 완료로 표시하지 않음")


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "controller.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = json.loads((out / "plan.json").read_text())
    verify_plan(plan)
    if (out / "state.json").exists():
        state = json.loads((out / "state.json").read_text())
        if any(row["status"] == "running" for row in state["jobs"].values()):
            raise RuntimeError("진행 중 자식이 있으면 먼저 확인해야 함")
    else:
        state = dict(started_at=now(), jobs={j["id"]: {"status": "pending"} for j in plan["jobs"]})
    active, report_running, last_completed_evals = {}, None, -1
    CACHE.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    while True:
        for jid, item in list(active.items()):
            code = item["process"].poll()
            if code is None:
                continue
            item["stream"].close()
            marker = Path(item["job"]["marker"])
            good = False
            if marker.exists():
                value = json.loads(marker.read_text())
                good = bool(value.get("done") or value.get("finished"))
            state["jobs"][jid].update(status="done" if code == 0 and good else "failed",
                exit_code=code, ended_at=now(), elapsed_seconds=time.monotonic()-item["started"])
            del active[jid]
        failed = [jid for jid, row in state["jobs"].items() if row["status"] == "failed"]
        stopped = (out / "STOP").exists()
        if not failed and not stopped:
            done = {jid for jid, row in state["jobs"].items() if row["status"] == "done"}
            pending = sorted([j for j in plan["jobs"] if state["jobs"][j["id"]]["status"] == "pending"
                              and set(j["deps"]) <= done], key=lambda j: -j["priority"])
            for job in pending:
                jid = job["id"]
                if job["role"] == "cleanup":
                    try:
                        cleanup(job, out)
                        state["jobs"][jid].update(status="done", ended_at=now())
                    except Exception as exc:
                        state["jobs"][jid].update(status="failed", error=repr(exc), ended_at=now())
                    continue
                gpu = select_gpu(job, active, plan)
                if gpu is None:
                    continue
                if not storage_available(job, active):
                    state["jobs"][jid]["waiting_reason"] = "생성 중 캐시 예약분과 30GiB 여유 공간 확보 대기"
                    continue
                state["jobs"][jid].pop("waiting_reason", None)
                env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu),
                    OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                    TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
                logfile = out / "logs" / f"{jid}.log"
                stream = logfile.open("a")
                process = subprocess.Popen(job["command"], cwd=ROOT, env=env,
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                active[jid] = dict(job=job, process=process, stream=stream, gpu=gpu, started=time.monotonic())
                state["jobs"][jid].update(status="running", gpu=gpu, pid=process.pid,
                                          started_at=now(), log=str(logfile))
        state.update(updated_at=now(), controller_pid=os.getpid(), failed=failed,
                     free_gib=shutil.disk_usage(BASE).free/2**30,
                     gpu_slots={str(g): [jid for jid, item in active.items() if item["gpu"] == g]
                                for g in plan["gpus"]}, concurrency=plan["concurrency"])
        write(out / "state.json", state)
        state_report(out, plan, state)
        completed_evals = sum(row["status"] == "done" and jid.startswith("eval_") and jid.endswith("_count")
                              for jid, row in state["jobs"].items())
        if report_running is not None and report_running.poll() is not None:
            report_running = None
        if completed_evals != last_completed_evals and report_running is None:
            log = (out / "logs/report.log").open("a")
            report_running = subprocess.Popen(command("report_matched_single_count_v6.py", root=out, out=out / "report.md"),
                cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", MPLCONFIGDIR="/tmp/affordance_matplotlib"),
                stdout=log, stderr=subprocess.STDOUT)
            log.close()
            last_completed_evals = completed_evals
        if not active:
            if all(row["status"] == "done" for row in state["jobs"].values()):
                verify_plan(plan)
                if report_running is not None:
                    report_running.wait()
                final_report = subprocess.run(command("report_matched_single_count_v6.py", root=out, out=out / "report.md", strict_hashes=True),
                    cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", MPLCONFIGDIR="/tmp/affordance_matplotlib"))
                if final_report.returncode:
                    raise RuntimeError("학습·평가는 완료됐지만 최종 보고서 검증 실패")
                verify_final_report(out / "report.json", len(plan["pairs"]))
                write(out / "complete.json", dict(finished=True, at=now(), jobs=len(plan["jobs"]),
                                                  preserved_models_rechecked=True, source_and_manifest_rechecked=True))
                return
            if failed or stopped:
                write(out / "halted.json", dict(at=now(), failed=failed, stop_requested=stopped))
                return
        time.sleep(3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    if not args.out.resolve().is_relative_to(BASE / "runs"):
        raise ValueError("출력은 별도 /4T/data/affordance/runs 경로여야 함")
    if args.prepare_only:
        if (args.out / "plan.json").exists():
            raise FileExistsError("기존 계획 덮어쓰기 거부")
        write(args.out / "plan.json", make_plan(args.out))
    else:
        run(args.out)


if __name__ == "__main__":
    main()
