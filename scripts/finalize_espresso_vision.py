#!/usr/bin/env python3
"""50 epoch 완료 후 validation으로 선정한 vision 후보만 최종 평가한다.

기본은 읽기 전용 dry-run이다. --execute는 host 환경에서만 사용하며 학습을
시작하거나 중단하지 않는다. GPU 평가와 W&B 기록은 학습 종료 후 수행한다.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "runs/espresso_repro_audit_20261207"
GPU1_UUID = "GPU-a49013fb-9237-9e67-2523-368996c5d94a"
HOST_NAMESPACE = "pid:[4026531836]"
METRICS = ("aIoU", "AUC", "SIM", "MAE")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def load_reference(path, verify_hash=False):
    reference = read_json(path)["frozen_reference_seen"]
    run = Path(reference["run"])
    if not run.is_absolute() or not finite(reference.get("best_val_aIoU")):
        raise ValueError("reference에는 절대 run 경로와 유한한 best_val_aIoU가 필요합니다.")
    sha = reference.get("checkpoint_sha256", "")
    if len(sha) != 64 or any(character not in "0123456789abcdef" for character in sha.lower()):
        raise ValueError("reference checkpoint_sha256이 올바르지 않습니다.")
    if verify_hash and digest(run / "ckpt/best.pt") != sha:
        raise ValueError("고정한 reference checkpoint의 SHA256이 달라졌습니다.")
    return reference


def assert_host(expected_namespace):
    if os.readlink("/proc/self/ns/pid") != expected_namespace:
        raise RuntimeError("host PID namespace가 아닙니다. host 권한으로 실행해야 합니다.")
    if Path("/proc/1/comm").read_text().strip() not in {"systemd", "init"}:
        raise RuntimeError("host init 프로세스를 확인할 수 없습니다.")


def process_alive(pid):
    if not pid:
        return False
    try:
        status = Path(f"/proc/{int(pid)}/stat").read_text()
        return status.rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False
    except PermissionError:
        raise RuntimeError("프로세스 상태를 읽을 권한이 없습니다.")


def trainer_pids(run, manifest):
    # PID는 재개 시 바뀔 수 있으므로 호출할 때마다 manifest와 /proc을 다시 읽는다.
    job = read_json(manifest).get("jobs", {}).get(run.name)
    if not job or Path(job.get("out", "")).resolve() != run:
        raise RuntimeError("manifest에서 해당 학습 실행을 확인할 수 없습니다.")
    alive = []
    recorded_pid = job.get("pid")
    if process_alive(recorded_pid):
        try:
            recorded_command = Path(f"/proc/{recorded_pid}/cmdline").read_bytes().decode(errors="replace")
        except PermissionError:
            raise RuntimeError("manifest의 학습 PID 종료 여부를 확인할 수 없습니다.")
        except (FileNotFoundError, ProcessLookupError):
            recorded_command = ""
        if str(run) in recorded_command and "train_espresso_vision" in recorded_command:
            alive.append(int(recorded_pid))
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        try:
            command = (process / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if "train_espresso_vision" in command and str(run) in command and process_alive(int(process.name)):
            if int(process.name) not in alive:
                alive.append(int(process.name))
    # 다른 용도로 재사용된 PID는 학습 프로세스로 오인하지 않는다.
    return alive, job


def completion(run, manifest):
    if (run / "failure.json").exists():
        raise RuntimeError("학습 failure.json이 존재하므로 후처리를 중단합니다.")
    status = read_json(run / "status.json")
    active, job = trainer_pids(run, manifest)
    if not status.get("done") or status.get("epoch") != 50 or status.get("stop_reason") != "maximum_epochs":
        return False, "정상 50 epoch 완료를 기다립니다.", job
    if active:
        return False, "실제 학습 프로세스의 종료를 기다립니다.", job
    if not (run / "evaluation_val_best.json").is_file():
        return False, "최고 validation checkpoint 평가 JSON을 기다립니다.", job
    return True, "정상 완료", job


def validated_best(run):
    import torch
    status = read_json(run / "status.json")
    protocol = read_json(run / "protocol.json")
    config = protocol["config"]
    if config.get("setting") != "seen" or config.get("epochs") != 50 or not config.get("online_vision"):
        raise ValueError("seen 50 epoch online vision 실행이 아닙니다.")
    result = read_json(run / "evaluation_val_best.json")
    checkpoint = run / "ckpt/best.pt"
    sha = digest(checkpoint)
    if result.get("split") != "val" or result.get("setting") != "seen" or result.get("checkpoint_sha256") != sha:
        raise ValueError("validation JSON의 split/setting/checkpoint SHA256이 일치하지 않습니다.")
    if Path(result.get("checkpoint", "")).resolve() != checkpoint:
        raise ValueError("validation JSON이 다른 checkpoint를 가리킵니다.")
    values = result.get("overall", {})
    if values.get("n") != 1215 or not all(finite(values.get(key)) for key in METRICS):
        raise ValueError("전체 LASO validation 1,215개의 네 지표를 확인할 수 없습니다.")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if saved.get("incomplete_epoch") or not any(name.startswith("vision.") for name in saved["model"]):
        raise ValueError("완전한 vision 가중치 checkpoint가 아닙니다.")
    if saved.get("epoch") != result.get("selected_epoch") or not 1 <= saved["epoch"] <= 50:
        raise ValueError("checkpoint의 선정 epoch가 validation JSON과 다릅니다.")
    if not finite(saved.get("best")) or not math.isclose(saved["best"], status["best_val_aIoU"], abs_tol=1e-6):
        raise ValueError("checkpoint와 최종 상태의 최고 validation 점수가 다릅니다.")
    # 실제 재평가한 같은 checkpoint의 validation 점수로 reference와 비교한다.
    return dict(sha256=sha, selected_epoch=saved["epoch"], validation=values)


def selected_by_validation(vision_aiou, reference_aiou):
    return finite(vision_aiou) and finite(reference_aiou) and vision_aiou > reference_aiou


def selection_record(path, run, reference, best):
    selected = selected_by_validation(best["validation"]["aIoU"], reference["best_val_aIoU"])
    fixed = dict(criterion="validation aIoU only; strictly higher than frozen_reference_seen",
                 frozen_reference_seen=reference, run=str(run), checkpoint_sha256=best["sha256"],
                 best_val_aIoU=best["validation"]["aIoU"], selected_epoch=best["selected_epoch"],
                 selected_runs=[run.name] if selected else [], target_epochs=50)
    if path.exists():
        existing = read_json(path)
        if any(existing.get(key) != value for key, value in fixed.items()):
            raise RuntimeError("기존 선정 기록과 다른 결과로 덮어쓸 수 없습니다.")
        return existing
    record = dict(selected_at=datetime.now().astimezone().isoformat(), **fixed)
    atomic_json(path, record)
    return record


def reusable_evaluation(run, selection, expected_sha):
    result_path = run / "evaluation_test_best.json"
    if not result_path.is_file():
        return None
    result = read_json(result_path)
    values = result.get("overall", {})
    if result.get("checkpoint_sha256") != expected_sha or result.get("split") != "test" or result.get("setting") != "seen":
        raise RuntimeError("기존 test 결과의 checkpoint 또는 split이 달라 재평가하지 않습니다.")
    if Path(result.get("selection_record") or "").resolve() != selection.resolve():
        raise RuntimeError("기존 test 결과가 현재 선정 기록과 다릅니다.")
    if values.get("n") != 2416 or not all(finite(values.get(key)) for key in METRICS):
        raise RuntimeError("기존 test 결과에 전체 2,416개 평가 지표가 없습니다.")
    receipt_path = run / "finalization_test_receipt.json"
    hashes = dict(checkpoint_sha256=expected_sha, selection_sha256=digest(selection),
                  test_result_sha256=digest(result_path))
    if receipt_path.exists() and any(read_json(receipt_path).get(key) != value for key, value in hashes.items()):
        raise RuntimeError("기존 test 결과 또는 선정 기록의 SHA256이 변경되었습니다.")
    atomic_json(receipt_path, hashes)
    return result


def runtime_command(command, gpu_uuid=None):
    # 기존 환경 스크립트로 일치하는 NVIDIA user library를 사용한다.
    script = 'source "$1"; export CUDA_VISIBLE_DEVICES="$2"; shift 2; exec "$@"'
    return ["bash", "-c", script, "vision-finalizer", str(ROOT / "scripts/env.sh"),
            gpu_uuid or "", *map(str, command)]


def gpu_free(gpu_uuid):
    def query(fields, scope="gpu"):
        command = runtime_command(["nvidia-smi", f"--query-{scope}={fields}", "--format=csv,noheader,nounits"])
        output = subprocess.run(command, check=True, text=True, capture_output=True, timeout=20).stdout
        return [[part.strip() for part in line.split(",")] for line in output.splitlines() if line.strip()]
    devices = query("index,uuid")
    if not any(row == ["1", gpu_uuid] for row in devices):
        raise RuntimeError("물리 GPU 1번의 UUID가 사전 지정한 값과 다릅니다.")
    return not any(row[0] == gpu_uuid for row in query("gpu_uuid,pid", "compute-apps"))


def sidecar_stopped(run, job):
    pid = job.get("sync_pid")
    if pid and process_alive(pid):
        try:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
        except FileNotFoundError:
            command = ""
        if "baseline_wandb_sync" in command and str(run) in command:
            return False
    lock_path = run / "wandb_sync.lock"
    if lock_path.exists():
        with lock_path.open() as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
    return True


def write_report(path, reference, best, selected, test=None, test_reason=None):
    lines = ["# PartField 미세조정 최종 결과", "",
             "PartField 전체 가중치를 미세조정한 LASO seen 실행이 50 epoch를 정상 완료했습니다.", "",
             "선정 기준은 사전에 고정한 frozen reference보다 최고 checkpoint의 validation aIoU가 높은지입니다. "
             "동점이면 미선정하며 test 점수로 후보를 다시 고르지 않습니다.", "",
             f"- Frozen reference: `{reference['run']}`", f"- Reference validation aIoU: {reference['best_val_aIoU']:.4f}%",
             f"- Vision validation aIoU: {best['validation']['aIoU']:.4f}%",
             f"- 최고 checkpoint epoch: {best['selected_epoch']} / 총 학습 50 epoch",
             f"- Validation 기준 선정: {'선정' if selected else '미선정'}", "",
             "| 지표 | Vision validation |" + (" 최종 test |" if test else ""),
             "|---|---:|" + ("---:|" if test else "")]
    for key in METRICS:
        unit = "%" if key != "MAE" else ""
        lines.append(f"| {key} | {best['validation'][key]:.4f}{unit} |" +
                     (f" {test['overall'][key]:.4f}{unit} |" if test else ""))
    if not selected:
        lines += ["", "Validation 선정 기준을 통과하지 않아 test를 평가하지 않았습니다."]
    elif test_reason:
        lines += ["", test_reason]
    lines += ["", "이 결과는 논문의 LASO-only 조건을 대상으로 한 재현 실험입니다. 저자 코드와 일부 학습 설정이 공개되지 않았고 vision 고정 여부도 본문·서플 사이에 차이가 있어, 저자 구현과 완전히 같은 재현이라고 단정하지 않습니다.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(path)


def execute(args):
    run, analysis = args.run.resolve(), args.run.resolve().parent / "analysis"
    manifest, selection = args.manifest.resolve(), analysis / "vision_final_selection.json"
    reference = load_reference(args.reference)
    if not args.execute:
        status = read_json(run / "status.json")
        print(json.dumps(dict(mode="dry-run", writes=False, gpu_calls=False, wandb_calls=False,
                              done=status.get("done"), epoch=status.get("epoch"), reference=reference,
                              selection=str(selection), requires="정상50epoch/실제trainer종료/validation gate/GPU1 free"), ensure_ascii=False))
        return 0
    assert_host(args.host_pid_namespace)
    analysis.mkdir(parents=True, exist_ok=True)
    guard = (analysis / "vision_finalization.lock").open("a")
    try:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        guard.close()
        print("같은 vision 실행의 후처리가 이미 진행 중입니다.", file=sys.stderr)
        return 1
    status_path = analysis / "vision_finalization_status.json"
    deadline = time.monotonic() + args.max_wait_hours * 3600

    def update(stage, **fields):
        atomic_json(status_path, dict(at=datetime.now().astimezone().isoformat(), stage=stage, **fields))

    def wait(reason):
        update("waiting", reason=reason)
        if time.monotonic() >= deadline:
            raise TimeoutError("후처리 대기가 설정한 시간 상한에 도달했습니다.")
        time.sleep(args.poll_seconds)

    best = None
    test = None
    selected = False
    try:
        while True:
            ready, reason, job = completion(run, manifest)
            if ready:
                break
            wait(reason)
        reference = load_reference(args.reference, verify_hash=True)
        best = validated_best(run)
        record = selection_record(selection, run, reference, best)
        selected = bool(record["selected_runs"])
        update("selected" if selected else "not_selected", selection=str(selection), checkpoint_sha256=best["sha256"])
        if not selected:
            write_report(args.report, reference, best, selected=False)
            return 0
        test = reusable_evaluation(run, selection, best["sha256"])
        if test is None:
            while True:
                ready, _, job = completion(run, manifest)
                if not ready:
                    raise RuntimeError("선정 후 학습 상태가 변경되어 test를 실행하지 않습니다.")
                if gpu_free(args.gpu_uuid):
                    break
                wait("물리 GPU 1번에서 다른 compute 프로세스가 끝나기를 기다립니다.")
            if digest(run / "ckpt/best.pt") != best["sha256"]:
                raise RuntimeError("선정 이후 checkpoint가 변경되었습니다.")
            update("evaluating_test", selection=str(selection))
            command = runtime_command([sys.executable, "-u", "-m", "experiments.evaluate_espresso_audit",
                                       "--run", run, "--split", "test", "--checkpoint", "best", "--selection", selection], args.gpu_uuid)
            with (analysis / "vision_final_test_console.log").open("a") as stream:
                evaluation = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                            timeout=max(1, deadline - time.monotonic()))
            if evaluation.returncode:
                raise RuntimeError(f"test 평가가 종료 코드 {evaluation.returncode}로 끝났습니다. vision_final_test_console.log를 확인해야 합니다.")
            test = reusable_evaluation(run, selection, best["sha256"])
            if test is None:
                raise RuntimeError("test 결과 JSON이 생성되지 않았습니다.")
        write_report(args.report, reference, best, selected=True, test=test)
        update("test_complete", result_sha256=digest(run / "evaluation_test_best.json"), report=str(args.report))
        if not args.skip_wandb_sync:
            while True:
                _, _, job = completion(run, manifest)
                if sidecar_stopped(run, job):
                    break
                wait("기존 W&B 기록 프로세스의 정상 종료를 기다립니다.")
            command = runtime_command([sys.executable, "-u", "-m", "experiments.baseline_wandb_sync", "--out", run,
                                       "--entity", "ljy5786-", "--project", "LASO-baseline", "--once"])
            with (analysis / "vision_final_wandb_console.log").open("a") as stream:
                result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=120)
            if result.returncode == 0:
                update("complete", report=str(args.report))
            else:
                update("complete_wandb_failed", report=str(args.report),
                       reason=f"W&B 동기화 종료 코드 {result.returncode}. 로컬 test 결과와 보고서는 보존했습니다.")
        else:
            update("complete", report=str(args.report))
        return 0
    except Exception as error:
        # 원래 학습 프로세스는 조작하지 않고 후처리 상태만 보존한다.
        update("failed", reason=str(error) if isinstance(error, (ValueError, RuntimeError, TimeoutError)) else type(error).__name__)
        if best is not None:
            reason = ("Test 평가는 완료했으나 추가 후처리가 완료되지 않았습니다." if test is not None else
                      "최종 후처리가 완료되지 않았습니다. 확인되지 않은 test 수치는 기재하지 않았습니다.")
            write_report(args.report, reference, best, selected, test=test, test_reason=reason)
        return 1
    finally:
        guard.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--run", type=Path, default=AUDIT / "vision_finetune_seen")
    parser.add_argument("--manifest", type=Path, default=AUDIT / "manifest.json")
    parser.add_argument("--report", type=Path, default=ROOT / "doc/espresso_vision_final_20261207.md")
    parser.add_argument("--poll-seconds", type=float, default=30)
    parser.add_argument("--max-wait-hours", type=float, default=24)
    parser.add_argument("--host-pid-namespace", default=HOST_NAMESPACE)
    parser.add_argument("--gpu-uuid", default=GPU1_UUID)
    parser.add_argument("--skip-wandb-sync", action="store_true")
    args = parser.parse_args()
    if not 0 < args.max_wait_hours <= 24 or args.poll_seconds <= 0:
        parser.error("대기 상한은 0시간 초과 24시간 이하이고 poll 간격은 양수여야 합니다.")
    raise SystemExit(execute(args))


if __name__ == "__main__":
    main()
