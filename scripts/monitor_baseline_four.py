"""학습을 건드리지 않고 자원 사용량과 baseline 진행 보고서를 갱신한다."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import statistics
import subprocess
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {"pointrefer_seen": 20.8, "pointrefer_unseen": 14.6,
           "espresso_seen": 20.4, "espresso_unseen": 18.7}


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def rows(path):
    if not path.exists():
        return []
    values = []
    for line in path.read_text().splitlines():
        try:
            values.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return values


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def percent(value):
    return "—" if value is None else f"{float(value):.2f}"


def snapshot(out, processes):
    manifest = read_json(out / "manifest.json", {"jobs": {}})
    result = {"at": datetime.now().astimezone().isoformat(), "cpu_percent": psutil.cpu_percent(),
              "available_ram_gib": round(psutil.virtual_memory().available / 2 ** 30, 1), "jobs": {}}
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=5, check=True)
        result["gpus"] = [dict(zip(("gpu", "utilization", "used_mib", "total_mib"),
                                   [int(x.strip()) for x in line.split(",")]))
                          for line in gpu.stdout.strip().splitlines()]
    except (OSError, subprocess.SubprocessError, ValueError):
        result["gpus"] = []
    report = ["# Baseline 재현 진행 및 결과", "", f"갱신: {result['at']}", "",
              "GPU 0: PointRefer seen · 1: PointRefer unseen · 2: Espresso seen · 3: Espresso unseen.", "",
              "PointRefer는 저자 코드의 모델·loss를 보존하고 batch 16, seed 42, 최대 50 epoch로 실행함. "
              "Espresso는 공식 PartField·Recap-CLIP에서 초기화한 LASO 단독 재구현이며 batch 64임. "
              "Affogato 사전학습 결과와 구분해 비교함.", "",
              "| 실행 | GPU | 상태 | epoch | best val aIoU (%) | best-val 선택 test aIoU (%) | 논문 test (%) | 예상 완료 |",
              "|---|---:|---|---:|---:|---:|---:|---|"]
    for name, job in manifest["jobs"].items():
        directory = Path(job["out"])
        progress = read_json(directory / "status.json", {})
        try:
            process = processes.setdefault(job["pid"], psutil.Process(job["pid"]))
            alive = process.is_running() and process.status() != psutil.STATUS_ZOMBIE
            cpu = process.cpu_percent()
        except psutil.Error:
            alive, cpu = False, 0.0
        complete = progress.get("state") == "complete" or progress.get("done", False)
        stopped = progress.get("state") == "stopped"
        state = "사용자 요청 중단" if stopped else "완료" if complete else "학습 중" if alive else "중단·로그 확인 필요"
        validation = rows(directory / "val_log.jsonl")
        latest = validation[-1] if validation else {}
        training = rows(directory / "train_log.jsonl")
        train = training[-1] if training else {}
        pointrefer = name.startswith("pointrefer")
        best = progress.get("best_val_aiou", progress.get("best_val_aIoU"))
        if pointrefer and best is not None:
            best *= 100
        test = read_json(directory / "test_metrics.json", {})
        if pointrefer:
            test_value = test.get("bestval", {}).get("aiou")
            test_value = None if test_value is None else test_value * 100
        else:
            test_value = test.get("overall", {}).get("aIoU")
        eta = None
        if validation and alive:
            completed = latest["epoch"]
            if completed > 0:
                if pointrefer:
                    seconds_per_epoch = train.get("estimated_epoch_seconds", 170) + latest.get("seconds", 8) + 3
                    config = read_json(directory / "config.json", {})
                    steps_per_epoch = config.get("train_pairs", 16120) // config.get("batch_size", 16)
                    completed = progress.get("step", 0) / steps_per_epoch
                else:
                    seconds_per_epoch = statistics.median(v["epoch_seconds"] for v in validation[-3:]) + 2
                    pairs = 16120 if name.endswith("_seen") else 11558
                    completed = progress.get("step", 0) / math.ceil(pairs / 64)
                remaining = max(0, 50 - completed) * seconds_per_epoch + 60
                eta = (datetime.now().astimezone() + timedelta(seconds=remaining)).strftime("%m/%d %H:%M")
        connection = read_json(directory / "wandb_connection.json", {})
        url = connection.get("url", progress.get("wandb_url"))
        report.append(f"| {name} | {job['gpu']} | {state} | {float(progress.get('epoch', 0)):.2f} | "
                      f"{percent(best)} | {percent(test_value)} | {TARGETS[name]:.1f} | {eta or ('—' if complete or stopped else '측정 중')} |")
        result["jobs"][name] = dict(pid=job["pid"], gpu=job["gpu"], alive=alive,
                    cpu_percent=cpu, state=state, epoch=progress.get("epoch", 0),
                    step=progress.get("step", 0), best_val_aiou_percent=best,
                    test_aiou_percent=test_value, eta=eta, wandb_url=url,
                    step_seconds=train.get("step_seconds", train.get("seconds_per_step")),
                    data_wait_seconds=train.get("data_wait_seconds"))
    report.extend(["", "예상 완료 시각은 현재 속도로 50 epoch를 채울 때의 추정치이며 검증·저장 시간과 자원 경합에 따라 달라짐. "
                   "사용자 요청으로 Espresso의 조기 종료를 해제하고 24 epoch 마지막 checkpoint에서 재개함. "
                   "Espresso 두 기준 실행은 50 epoch를 완료함. PointRefer는 이후 사용자 요청으로 중단하고 checkpoint를 보존함. "
                   "Espresso의 재개 전 중간 test 결과와 checkpoint는 각 실행의 history/에 보존함.", "",
                   "W&B는 학습과 분리한 프로세스가 숫자 로그를 전송함. 인증은 저장된 키를 사용하고 "
                   "실제 개인 workspace 주소는 `ljy5786-`임.", ""])
    for name, value in result["jobs"].items():
        if value["wandb_url"]:
            report.append(f"- [{name}]({value['wandb_url']})")
    report.extend(["", "검증 기준과 남는 차이", "",
                   "- PointRefer: 저자 commit `c412ec376310fd9d2de0d3ea06516dea50b9d4e8`. "
                   "공식 loader와 좌표·GT·질문 일치 및 metric 수식을 검사했음. 원본 attention/FPS/loss 동작을 유지함.",
                   "- PointRefer: validation은 1회 추론, test는 seed 0/1/2의 3회 평균. "
                   "best validation 선택 모델과 마지막 모델을 모두 저장하고 test 결과를 구분함.",
                   "- Espresso: 저자 코드가 공개되지 않아 decoder 세부값은 재구현의 가정임. "
                   "frozen PartField, text finetune, BCE+양·음 Dice, AdamW·warmup·cosine을 사용함. "
                   "전체 설정은 각 실행의 protocol.json에 기록함.",
                   "- Espresso: frozen PartField cache만 재사용함. 학습된 LASO/scene checkpoint는 초기화에 사용하지 않음. "
                   "자산·물체 순서·정규화 identity와 현재 encoder 출력을 검사했으며 "
                   "bfloat16/scatter 수치 차이와 허용 상한은 cache_audit.json에 남김.",
                   "- Seen train 16,120쌍, unseen train 11,558쌍, 공통 val 1,215쌍/test 2,416쌍. "
                   "PointRefer는 원본의 drop_last=True, Espresso는 마지막 불완전 batch도 포함함.",
                   "- GPU마다 CPU 연산 2 threads, DataLoader worker 2개. "
                   "resources.jsonl에 CPU/RAM/GPU 사용량을 기록함.", "",
                   "학습 상태 확인", "", "```bash", "conda activate LASO",
                   "cd /home/user/Desktop/JY_workspace/affordance",
                   "python scripts/launch_baseline_four.py --status", "```", "",
                   "각 실행 폴더의 train_log.jsonl, val_log.jsonl, test_metrics.json과 checkpoint로 재실행과 비교가 가능함.", ""])
    (ROOT / "doc/baseline_reproduction_20261207.md").write_text("\n".join(report))
    write_json(out / "resources.json", result)
    with (out / "resources.jsonl").open("a") as handle:
        handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/baseline_reproduction_20261207")
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    processes = {}
    while True:
        result = snapshot(args.out, processes)
        if args.once or (len(result["jobs"]) == 4 and not any(j["alive"] for j in result["jobs"].values())):
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
