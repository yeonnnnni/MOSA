"""공통 Val 기반 line/bent 혼합 ablation의 GPU 배정과 저장 공간을 관리한다.

Seen 특징은 GPU2 대조군 평가 완료 후 선추출하고, 학습은 GPU0/1의 기존 n5
작업 종료를 기다린다. GPU3과 기존 소스·캐시는 사용 또는 변경하지 않는다.
"""
from __future__ import annotations

import argparse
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
DATA = BASE / "datasets/scene_layout_mix_v5_20261208"
CACHE = BASE / "cache/layout_mix_v5_20261208"
OLD_DATA = BASE / "datasets/scene_count_layout_v4_20261208"
OLD_CACHE = BASE / "cache/count_layout_v4_20261208"
OLD_RUN = BASE / "runs/count_layout_v4_20261208_1920"
CONTROLS = BASE / "runs/count_scale_controls_v4_20261208"
LINE_CACHE = BASE / "cache/scene_v3_20261208"
LINE_NEIGHBORS = BASE / "cache/scene_v3_neighbors_20261208"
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
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def command(script, **kwargs):
    values = [PYTHON, str(ROOT / "experiments" / script)]
    for name, value in kwargs.items():
        if value is None or value is False:
            continue
        values.append("--" + name.replace("_", "-"))
        if isinstance(value, (list, tuple)):
            values.extend(map(str, value))
        elif value is not True:
            values.append(str(value))
    return values


def make_plan(out):
    jobs, manifests = [], set()
    for setting, gpu in (("seen", 0), ("unseen", 1)):
        source = BASE / "checkpoints/laso_finetuned_baseline" / setting / "best.pt"
        mixed = DATA / f"{setting}_train_mixed.json"
        bent = DATA / f"{setting}_train_bent.json"
        manifests.update([mixed, bent, OLD_DATA / "val_n3.json", OLD_DATA / "test.json", OLD_DATA / "test_layout.json"])
        m = json.loads(bent.read_text())
        n = m["n_geometries"]
        feature = CACHE / setting / "train_bent"
        neighbors = CACHE / "neighbors" / f"{setting}_train_bent"
        train_bundle = CACHE / "bundles" / setting / "train"
        neighbor_bundle = CACHE / "bundles" / setting / "neighbors"
        training = out / "training" / f"E_layout_mix_{setting}"

        def add(name, kind, deps=(), **values):
            job = {"id": f"{name}_{setting}", "setting": setting, "gpu": gpu if kind == "gpu" else None,
                   "kind": kind, "deps": list(deps), **values}
            jobs.append(job)
            return job["id"]

        njob = add("neighbors", "cpu", storage_bytes=n * 6144 * 24 * 6,
            storage_dir=str(neighbors), command=command("cache_local_neighbors_v3.py", manifest=bent,
                out=neighbors, workers=8), marker=str(neighbors / "complete.json"))
        fjob = add("cache", "gpu", storage_bytes=n * 6144 * 448 * 2,
            storage_dir=str(feature), command=command("cache_count_layout_v4.py", manifest=bent,
                checkpoint=source, setting=setting, out=feature, batch_size=8, workers=3, threads=2,
                parity=True), marker=str(feature / "complete.json"))
        if setting == "seen":
            jobs[-1]["gpu"] = 2
        bjob = add("feature_bundle", "bundle", deps=[fjob], manifest=str(mixed), out=str(train_bundle),
            components=[str(LINE_CACHE / setting / "train"), str(feature)],
            marker=str(train_bundle / "cache_bundle.json"))
        nbjob = add("neighbor_bundle", "cpu", deps=[njob], command=command("layout_neighbor_bundle_v5.py",
            manifest=mixed, out=neighbor_bundle, components=[LINE_NEIGHBORS / f"{setting}_train", neighbors]),
            marker=str(neighbor_bundle / "complete.json"))
        tjob = add("train", "gpu", deps=[bjob, nbjob], command=command("train_layout_mix_v5.py",
            checkpoint=source, setting=setting, train_counts="3", train_manifest=mixed,
            val_manifest=OLD_DATA / "val_n3.json", train_cache=train_bundle,
            val_cache=OLD_CACHE / "bundles" / setting / "val_n3", train_neighbors=neighbor_bundle,
            val_neighbors=LINE_NEIGHBORS / "val", out=training,
            workers=4, threads=2, epochs=12, seed=42, batch_size=64, microbatch=32,
            max_microbatch_points=131072, wandb_mode="offline"),
            marker=str(training / "results.json"))
        eval_jobs = []
        for suite in ("count", "layout"):
            count = suite == "count"
            part = "test" if count else "test_layout"
            dest = out / "eval" / f"E_layout_mix_{setting}_{suite}"
            eval_jobs.append(add(f"eval_{suite}", "gpu", deps=[tjob],
                command=command("evaluate_count_layout_v4.py", checkpoint=training / "ckpt/best.pt",
                    setting=setting, manifest=OLD_DATA / f"{part}.json",
                    feature_cache=OLD_CACHE / "bundles" / setting / "test" if count else OLD_CACHE / setting / "test_layout",
                    neighbor_cache=OLD_CACHE / "neighbors" / part, out=dest,
                    microbatch=12, cpu_threads=2, workers=3, label="E_layout_mix"),
                marker=str(dest / "results.json")))
        add("cleanup", "cleanup", deps=eval_jobs, paths=[str(feature), str(neighbors)],
            marker=str(out / "cleanup" / f"{setting}.json"))
    sources = ["prepare_layout_mix_v5.py", "audit_layout_mix_v5.py", "train_layout_mix_v5.py", "layout_neighbor_bundle_v5.py",
               "run_layout_mix_v5.py", "cache_count_layout_v4.py", "cache_local_neighbors_v3.py",
               "scene_dataset_v3.py", "scene_count_layout_v4.py", "local_field_ablation.py",
               "evaluate_count_layout_v4.py", "train_count_layout_v4.py"]
    source_paths = [ROOT / "experiments" / f for f in sources]
    source_paths += [ROOT / "espresso/espresso/model.py", ROOT / "espresso/espresso/metrics.py",
                     ROOT / "espresso/espresso/data.py"]
    source_paths += sorted((ROOT / "espresso/partfield").rglob("*.py"))
    return {"created_at": now(), "fixed_ours": "기존 E 고정", "gpus": [0, 1, 2], "forbidden_gpus": [3],
            "jobs": jobs, "new_training_runs": 2, "reused_line_controls": 2,
            "minimum_free_gib": MIN_FREE_GIB,
            "training_protocol": "source A, E 구조, 모든 annotation, 3gap, 12epoch, batch64, 매epoch gap 대조군 일치",
            "validation": "기존 n3 line-only Val873의 동일 aIoU 선택 규칙",
            "source_sha256": {str(p): digest(p) for p in source_paths},
            "manifest_sha256": {str(p): digest(p) for p in sorted(manifests)},
            "external_prerequisites": "기존 n5 train·두 진단·cleanup 및 GPU slot 종료; Seen 캐시/이웃만 controls 완료 후 선행 가능",
            "seen_prefetch_gpu": 2, "controls_prerequisite_root": str(CONTROLS),
            "line_control_root": str(OLD_RUN), "test_subset_fixed": True}


def external_ready(setting, gpu, job_id):
    if job_id in ("cache_seen", "neighbors_seen"):
        marker = CONTROLS / "state.json"
        if not marker.exists():
            return False
        control = json.loads(marker.read_text())
        if not control.get("done"):
            return False
        for name in ("seen", "unseen"):
            result_path = CONTROLS / name / "results.json"
            if control.get("jobs", {}).get(name, {}).get("status") != "done" or not result_path.exists():
                return False
            result = json.loads(result_path.read_text())
            if not result.get("done") or result.get("smoke") or result.get("n_samples") != 5094:
                return False
        return True
    state = json.loads((OLD_RUN / "state.json").read_text())
    required = [f"train_n5_{setting}", f"eval_E_count5_{setting}_count",
                f"eval_E_count5_{setting}_layout", f"cleanup_{setting}_n5"]
    if any(state["jobs"].get(name, {}).get("status") != "done" for name in required):
        return False
    if state.get("gpu_slots", {}).get(str(gpu)):
        return False
    marker = OLD_RUN / "cleanup" / f"{setting}_n5.json"
    return marker.exists() and json.loads(marker.read_text()).get("finished", False)


def allocated_bytes(directory):
    directory = Path(directory)
    if not directory.exists():
        return 0
    return sum(path.stat().st_blocks * 512 for path in directory.rglob("*") if path.is_file())


def storage_available(job, active):
    # 동시에 추출 중인 캐시의 미할당 공간도 예약하여 sparse npy의 용량을 반영한다.
    remaining = sum(max(0, entry["job"].get("storage_bytes", 0) -
                        allocated_bytes(entry["job"].get("storage_dir", "/tmp/no_layout_cache")))
                    for entry in active.values())
    needed = job.get("storage_bytes", 0)
    free = shutil.disk_usage(BASE).free
    return free - remaining >= needed + MIN_FREE_GIB * 2**30


def cleanup(job, out):
    setting = job["setting"]
    allowed = {CACHE / setting / "train_bent", CACHE / "neighbors" / f"{setting}_train_bent"}
    records = []
    for value in job["paths"]:
        path = Path(value)
        if path not in allowed or path.is_symlink() or not path.resolve().is_relative_to(CACHE):
            raise ValueError("신규 bent Train 캐시 이외 정리 거부")
        if not (path / "complete.json").exists():
            raise ValueError("미완료 캐시 정리 거부")
        archive = out / "cache_archive" / path.relative_to(CACHE)
        archive.mkdir(parents=True, exist_ok=True)
        files = []
        for child in path.iterdir():
            files.append({"name": child.name, "bytes": child.stat().st_size})
            if child.suffix in (".json", ".jsonl"):
                shutil.copy2(child, archive / child.name)
        records.append({"path": str(path), "complete_sha256": digest(path / "complete.json"), "files": files})
        shutil.rmtree(path)
    write(job["marker"], {"finished": True, "at": now(), "deleted_new_bent_train_cache": records,
                          "preserved": "모든 checkpoint/metrics/logs/manifest/원본linecache/기존E"})


def report(out, plan, state):
    lines = ["# E 구조의 line/bent 혼합 학습 추가 분석", "",
             "기존 E는 Ours로 고정함. 아래는 추가 ablation의 실행 상태이며 최종 성능 주장이 아님.", "",
             f"갱신: {state['updated_at']}", "", "| 작업 | 상태 | GPU |", "|---|---|---|"]
    for job in plan["jobs"]:
        entry = state["jobs"][job["id"]]
        lines.append(f"| {job['id']} | {entry['status']} | {entry.get('gpu', '—')} |")
    lines += ["", "공통 line-only Val873, 원본 annotation당 매 epoch 한 번, 12epoch, 세 간격 및 같은 source A를 사용함.",
              "기존 count3 line-only checkpoint를 대조군으로 재사용하고 같은 Test count/layout manifest로 평가함."]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "controller.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = json.loads((out / "plan.json").read_text())
    if plan["gpus"] != [0, 1, 2] or plan["forbidden_gpus"] != [3]:
        raise ValueError("이 추가 실행은 GPU0/1/2만 허용함")
    for mapping in (plan["source_sha256"], plan["manifest_sha256"]):
        for path, expected in mapping.items():
            if digest(path) != expected:
                raise ValueError(f"동결한 소스/manifest 변경: {path}")
    state_path = out / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "started_at": now(), "jobs": {job["id"]: {"status": "pending"} for job in plan["jobs"]}}
    if any(row["status"] == "running" for row in state["jobs"].values()):
        raise RuntimeError("기존 실행 중 작업이 있으면 재시작하지 않고 먼저 상태를 확인해야 함")
    CACHE.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    active = {}
    while True:
        for jid, item in list(active.items()):
            code = item["process"].poll()
            if code is None:
                continue
            item["stream"].close()
            state["jobs"][jid].update(status="done" if code == 0 and Path(item["job"]["marker"]).exists() else "failed",
                exit_code=code, ended_at=now(), elapsed_seconds=time.monotonic() - item["started"])
            del active[jid]
        failures = [key for key, row in state["jobs"].items() if row["status"] == "failed"]
        stopped = (out / "STOP").exists()
        if not failures and not stopped:
            done = {key for key, row in state["jobs"].items() if row["status"] == "done"}
            for job in plan["jobs"]:
                jid, setting = job["id"], job["setting"]
                if state["jobs"][jid]["status"] != "pending" or not set(job["deps"]) <= done:
                    continue
                gpu = job["gpu"] if job["kind"] == "gpu" else (0 if setting == "seen" else 1)
                if not external_ready(setting, gpu, jid):
                    state["jobs"][jid]["waiting_reason"] = "기존 n5 train·Test2개·cleanup 및 GPU 종료 대기"
                    continue
                if job["kind"] == "gpu" and any(item["job"]["gpu"] == gpu for item in active.values()):
                    continue
                if job["kind"] == "cpu" and any(item["job"]["kind"] == "cpu" for item in active.values()):
                    continue
                if job["kind"] != "cleanup" and not storage_available(job, active):
                    state["jobs"][jid]["waiting_reason"] = "동시 추출 예약분 및 30GiB 안전 여유 확보 대기"
                    continue
                state["jobs"][jid].pop("waiting_reason", None)
                if job["kind"] in ("bundle", "cleanup"):
                    try:
                        if job["kind"] == "bundle":
                            from experiments.cache_count_layout_v4 import write_bundle
                            write_bundle(job["out"], job["manifest"], job["components"])
                        else:
                            cleanup(job, out)
                        state["jobs"][jid].update(status="done", ended_at=now())
                    except Exception as exc:
                        state["jobs"][jid].update(status="failed", error=repr(exc), ended_at=now())
                    continue
                env = os.environ.copy()
                env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu) if job["kind"] == "gpu" else "",
                           OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                           TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
                log = out / "logs" / (jid + ".log")
                stream = log.open("a")
                process = subprocess.Popen(job["command"], cwd=ROOT, env=env, stdout=stream,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                active[jid] = {"process": process, "stream": stream, "job": job, "started": time.monotonic()}
                state["jobs"][jid].update(status="running", gpu=job["gpu"], pid=process.pid,
                                          started_at=now(), log=str(log))
        state.update(updated_at=now(), controller_pid=os.getpid(), free_gib=shutil.disk_usage(BASE).free / 2**30,
                     minimum_free_gib=MIN_FREE_GIB, failed=failures)
        write(state_path, state)
        report(out, plan, state)
        if not active:
            if all(row["status"] == "done" for row in state["jobs"].values()):
                # 원본 evaluator는 수정하지 않고 이 실행의 추가 소스도 종료 시 다시 검사한다.
                for mapping in (plan["source_sha256"], plan["manifest_sha256"]):
                    for path, expected in mapping.items():
                        if digest(path) != expected:
                            raise ValueError(f"종료 시 동결한 소스/manifest 변경 감지: {path}")
                write(out / "complete.json", {"finished": True, "at": now(), "jobs": len(plan["jobs"]),
                    "all_source_and_manifest_hashes_rechecked": True,
                    "extra_sources_pinned": ["train_layout_mix_v5.py", "layout_neighbor_bundle_v5.py",
                                             "prepare_layout_mix_v5.py"]})
                return
            if failures or stopped:
                write(out / "halted.json", {"at": now(), "failed": failures, "stop_requested": stopped})
                return
        time.sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "runs/layout_mix_v5_20261208")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(BASE / "runs"):
        raise ValueError("출력은 /4T/data/affordance/runs의 별도 경로여야 함")
    if args.prepare_only:
        if (args.out / "plan.json").exists():
            raise FileExistsError("기존 계획 덮어쓰기 거부")
        write(args.out / "plan.json", make_plan(args.out))
    else:
        run(args.out)


if __name__ == "__main__":
    main()
