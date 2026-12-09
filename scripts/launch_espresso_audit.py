"""검증 목적이 명확한 Espresso 실행 하나를 독립 GPU에 배치한다."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
GPUS = {
    0: "GPU-2c059e6e-4337-fcb1-17d6-edc7e70ac897",
    1: "GPU-a49013fb-9237-9e67-2523-368996c5d94a",
    2: "GPU-e0f47558-81e5-d77d-188f-409cab68db12",
    3: "GPU-b1fb191a-5076-af2a-9da6-9fb02eee2818",
}
VARIANTS = {
    "frozen_text": (["--freeze-text"], "text encoder 학습으로 인한 과적합 가능성 확인; decoder와 loss 유지"),
    "sentence_query": (["--query-mode", "sentence_only"], "논문에 명시되지 않은 token query 추가의 영향 확인"),
    "laso_loss": (["--loss-kind", "laso_focal_dice"], "논문 BCE 서술과 LASO 공식 Focal 구현 사이의 차이 확인"),
    "text_lr_1e6": (["--text-lr", "0.000001"], "text finetuning은 유지하면서 초기 설정 대비 학습률만 1/5로 변경"),
    "one_layer": (["--decoder-layers", "1"], "논문에 미공개인 decoder 깊이 가정의 영향 확인"),
    "adam": (["--optimizer", "adam"], "참조 LASO의 Adam coupled L2와 현재 AdamW decoupled decay의 차이 확인"),
    "scaled_dot": (["--similarity", "scaled_dot"], "인용 모델 OOAL의 scaled raw-dot head와 현재 cosine affine head의 차이 확인"),
    "vision_finetune": (["--vision-lr", "0.00001", "--microbatch", "32", "--memory-cap-gib", "80"],
                        "PartField 가중치 미세조정 효과 확인; eval 통계 유지, online 추출, global batch64 유지"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--setting", choices=["seen", "unseen"], required=True)
    p.add_argument("--gpu", type=int, choices=GPUS, required=True)
    args = p.parse_args()
    if Path(sys.prefix).name != "LASO":
        raise RuntimeError("LASO conda 환경에서 실행해야 함")
    out = ROOT / "runs/espresso_repro_audit_20261207"
    out.mkdir(exist_ok=True)
    name = f"{args.variant}_{args.setting}"
    directory = out / name
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"jobs": {}}
    if name in manifest["jobs"] or directory.exists():
        raise RuntimeError(f"이미 존재하는 실행은 덮어쓰지 않음: {name}")
    gpu = subprocess.run(["nvidia-smi", "-i", GPUS[args.gpu], "--query-gpu=memory.used",
                          "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    if int(gpu.stdout.strip()) > 1000:
        raise RuntimeError(f"GPU {args.gpu}가 사용 중이므로 실행하지 않음")
    options, reason = VARIANTS[args.variant]
    directory.mkdir()
    source = directory / "source"
    source.mkdir()
    hashes = {}
    sources = ["experiments/train_espresso_baseline.py", "experiments/espresso_reproduction_variants.py",
               "espresso/espresso/model.py", "espresso/espresso/data.py", "espresso/espresso/metrics.py"]
    vision_run = args.variant == "vision_finetune"
    if vision_run:
        sources.append("experiments/train_espresso_vision_finetune.py")
    for relative in sources:
        path = ROOT / relative
        hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    module = "experiments.train_espresso_vision_finetune" if vision_run else "experiments.train_espresso_baseline"
    command = [sys.executable, "-u", "-m", module,
               "--setting", args.setting, "--out", str(directory), "--epochs", "50", "--seed", "42",
               "--batch-size", "64", "--workers", "4" if vision_run else "2",
               "--threads", "4" if vision_run else "2", "--interop-threads", "1",
               "--log-every", "25" if vision_run else "50", "--skip-test", "--save-final-val-predictions",
               "--wandb-mode", "disabled", *([] if vision_run else ["--patience", "0"]), *options]
    env = os.environ.copy()
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=GPUS[args.gpu],
               OMP_NUM_THREADS="4" if vision_run else "2", OPENBLAS_NUM_THREADS="2",
               MKL_NUM_THREADS="4" if vision_run else "2", NUMEXPR_NUM_THREADS="1",
               RAYON_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
               PYTHONUNBUFFERED="1", WANDB_MODE="disabled", WANDB_CACHE_DIR=str(ROOT / ".cache/wandb"),
               WANDB_CONFIG_DIR=str(ROOT / ".cache/wandb/config"))
    with (directory / "console.log").open("ab", buffering=0) as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    sync_env = dict(env, CUDA_VISIBLE_DEVICES="", WANDB_MODE="online")
    sync_command = [sys.executable, "-u", "-m", "experiments.baseline_wandb_sync", "--out", str(directory),
                    "--entity", "ljy5786-", "--project", "LASO-baseline", "--trainer-pid", str(process.pid),
                    "--poll-seconds", "10"]
    with (directory / "wandb_sync_console.log").open("ab", buffering=0) as stream:
        sync = subprocess.Popen(sync_command, cwd=ROOT, env=sync_env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    job = dict(name=name, variant=args.variant, setting=args.setting, gpu=args.gpu, pid=process.pid,
               sync_pid=sync.pid, out=str(directory), command=command,
               started_at=datetime.now().astimezone().isoformat(), reason=reason, source_sha256=hashes,
               target_epochs=50, selection="validation aIoU only; no test in comparison stage")
    manifest["jobs"][name] = job
    temp = manifest_path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    temp.replace(manifest_path)
    print(json.dumps(job, ensure_ascii=False))


if __name__ == "__main__":
    main()
