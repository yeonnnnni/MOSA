"""공식 PointRefer 모델과 loss를 수정하지 않는 재현 실행기."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "baselines/pointrefer/upstream"
UPSTREAM_COMMIT = "c412ec376310fd9d2de0d3ea06516dea50b9d4e8"
sys.path.insert(0, str(UPSTREAM))
from data_utils.shapenetpart import AffordQ, pc_normalize
from eval_lyc import calculate_batch_iou_auc, calculate_batch_mae, calculate_batch_sim
from model.PointRefer import PointRefer
from utils.loss import HM_Loss
from utils.util import seed_torch

CLASSES = ["Bag", "Bed", "Bowl", "Clock", "Dishwasher", "Display", "Door", "Earphone", "Faucet",
           "Hat", "StorageFurniture", "Keyboard", "Knife", "Laptop", "Microwave", "Mug",
           "Refrigerator", "Chair", "Scissors", "Table", "TrashCan", "Vase", "Bottle"]
AFFORDANCES = ["lay", "sit", "support", "grasp", "lift", "contain", "open", "wrap_grasp", "pour",
               "move", "display", "push", "pull", "listen", "wear", "press", "cut", "stab"]
# LASO 서플 Table 6: 해당 affordance/object 조합만 학습에서 제외함.
UNSEEN_REMOVED = {"contain": ["microwave", "vase"], "cut": ["scissors"], "display": ["display"],
                  "grasp": ["mug", "scissors"], "move": ["table"], "open": ["microwave", "trashcan"],
                  "pour": ["mug", "trashcan"], "press": ["keyboard"], "stab": ["scissors"],
                  "support": ["chair"], "wrap_grasp": ["vase"]}


def is_heldout(cls, aff):
    return cls.lower() in UNSEEN_REMOVED.get(aff, [])


class OfficialLASO(Dataset):
    """공식 정규화와 질문 선택을 유지하고 반복 pandas 조회만 사전 계산함."""

    def __init__(self, root, split, setting="seen"):
        self.split = split
        with open(Path(root) / f"anno_{split}.pkl", "rb") as f:
            self.anno = pickle.load(f)
        with open(Path(root) / f"objects_{split}.pkl", "rb") as f:
            self.objects = pickle.load(f)
        if setting == "unseen" and split == "train":
            self.anno = [a for a in self.anno if not is_heldout(a["class"], a["affordance"])]
        self.question_df = pd.read_csv(Path(root) / "Affordance-Question.csv")
        self.questions = {(r["Object"], r["Affordance"]): r for _, r in self.question_df.iterrows()}
        self.cls2idx = {c.lower(): np.array(i, dtype=np.int64) for i, c in enumerate(CLASSES)}
        self.aff2idx = {a: np.array(i, dtype=np.int64) for i, a in enumerate(AFFORDANCES)}
        self.normalized = {sid: pc_normalize(points)[0].T.copy() for sid, points in self.objects.items()}

    def __len__(self):
        return len(self.anno)

    def __getitem__(self, i):
        a = self.anno[i]
        qid = str(np.random.randint(1, 15)) if self.split == "train" else "0"
        text = self.questions[a["class"], a["affordance"]]["Question" + qid]
        return self.normalized[str(a["shape_id"])], self.cls2idx[a["class"]], a["mask"], text, self.aff2idx[a["affordance"]]

    def audit(self):
        """정규화·질문·라벨이 저자 loader와 동일한지 실제 데이터로 검사함."""
        state = np.random.get_state()
        reference = AffordQ.__new__(AffordQ)
        for key in ("split", "anno", "objects", "question_df", "cls2idx", "aff2idx"):
            setattr(reference, key, getattr(self, key))
        checked = sorted(set([0, 1, len(self) // 2, len(self) - 1]))
        for i in checked:
            np.random.seed(100 + i)
            a = self[i]
            np.random.seed(100 + i)
            b = reference[i]
            for x, y in zip(a, b):
                if isinstance(x, str):
                    assert x == y, (i, x, y)
                else:
                    assert np.array_equal(x, y), (i, "공식 loader 결과 불일치")
        np.random.set_state(state)
        return {"checked_indices": checked, "exact_match": True}


def atomic_json(path, value):
    temp = Path(str(path) + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def append_json(path, value):
    with open(path, "a") as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def finite(value):
    return None if not math.isfinite(float(value)) else float(value)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def save_checkpoint(path, model, optimizer, scheduler, epoch, global_step, best, args):
    temp = Path(str(path) + ".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "epoch": epoch, "global_step": global_step,
                "best_val_aiou": best, "rng": rng_state(), "config": vars(args),
                "upstream_commit": UPSTREAM_COMMIT}, temp)
    temp.replace(path)


def evaluate(model, loader, device, votes=1, max_batches=None):
    model.eval()
    preds, targets, classes, affs = [], [], [], []
    start = time.perf_counter()
    with torch.no_grad():
        for i, (points, cls, gt, text, aff) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            points = points.float().to(device, non_blocking=True)
            prediction = torch.zeros(gt.shape, device=device)
            for vote in range(votes):
                # 저자 eval_lyc.evaluate와 동일하게 매 batch/vote마다 seed를 초기화함.
                if votes > 1:
                    seed_torch(vote)
                prediction += model(text, points)
            preds.append((prediction / votes).cpu().numpy())
            targets.append(gt.numpy())
            classes.append(cls.numpy())
            affs.append(aff.numpy())
    p, t = np.concatenate(preds), np.concatenate(targets)
    c, a = np.concatenate(classes), np.concatenate(affs)
    iou, auc = calculate_batch_iou_auc(p, t)
    sim, mae = calculate_batch_sim(p, t), calculate_batch_mae(p, t)
    arrays = {"aiou": iou, "auc": auc, "sim": sim, "mae": mae}
    result = {k: finite(np.nanmean(v)) for k, v in arrays.items()}
    result.update(n=len(p), votes=votes, seconds=time.perf_counter() - start,
                  empty_gt=int((t.max(1) < .5).sum()))
    result["heldout"] = {}
    held = np.asarray([is_heldout(CLASSES[int(ci)], AFFORDANCES[int(ai)]) for ci, ai in zip(c, a)])
    for name, mask in (("heldout", held), ("retained", ~held)):
        result[name] = {k: finite(np.nanmean(v[mask])) for k, v in arrays.items()} if mask.any() else {}
        result[name]["n"] = int(mask.sum())
    return result, {"prediction": p, "target": t, "cls": c, "aff": a}


def metric_audit():
    """작은 독립 계산으로 공식 aIoU/SIM/MAE 정의의 적용을 확인함."""
    rng = np.random.default_rng(17)
    p, t = rng.random((4, 2048)), rng.random((4, 2048))
    iou, _ = calculate_batch_iou_auc(p, t)
    binary = t >= .5
    independent = np.asarray([np.mean([np.logical_and(pi >= z, ti).sum() /
                                       np.logical_or(pi >= z, ti).sum()
                                       for z in np.linspace(0, 1, 20)]) for pi, ti in zip(p, binary)])
    assert np.allclose(iou, independent, rtol=0, atol=1e-14)
    assert np.allclose(calculate_batch_sim(p, t), np.minimum(p / p.sum(1, keepdims=True), t / t.sum(1, keepdims=True)).sum(1))
    assert np.allclose(calculate_batch_mae(p, t), np.abs(p - t).mean(1))
    return {"official_functions": "eval_lyc.py", "independent_aiou_match": True, "thresholds": 20}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", choices=["seen", "unseen"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data/LASO_dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--interop-threads", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--text-lr", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--text-model", default="FacebookAI/roberta-base")
    parser.add_argument("--wandb-mode", choices=["offline", "disabled", "online"], default="offline")
    parser.add_argument("--wandb-project", default="LASO-baseline")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-group", default="baseline-reproduction")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(args.interop_threads)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA를 사용할 수 없어 학습을 시작하지 않았음")
    seed_torch(args.seed)
    device = torch.device("cuda:0")
    train, val = OfficialLASO(args.data, "train", args.setting), OfficialLASO(args.data, "val", args.setting)
    expected = 16120 if args.setting == "seen" else 11558
    assert len(train) == expected and len(val) == 1215, (len(train), len(val))
    checks = {"train": train.audit(), "val": val.audit(), "metrics": metric_audit()}
    atomic_json(args.out / "audit.json", checks)
    loaders = [DataLoader(d, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
                          shuffle=training, drop_last=training) for d, training in ((train, True), (val, False))]
    train_loader, val_loader = loaders
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(upstream_commit=UPSTREAM_COMMIT, train_pairs=len(train), val_pairs=len(val),
                  gpu=torch.cuda.get_device_name(), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  torch_version=torch.__version__, precision="fp32", source_files={
                      str(p.relative_to(UPSTREAM)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted((UPSTREAM / "model").glob("*.py"))},
                  validation_votes=1, test_votes=3, test_checkpoint_selection="best_val_and_final")
    atomic_json(args.out / "config.json", config)
    # transformers 4.30 당시 계산을 유지하도록 모델 생성 때 eager를 명시함.
    # 저자 PointRefer 소스는 그대로 두고 checkpoint loader 인자만 보충함.
    from transformers import AutoModel
    original_loader = AutoModel.from_pretrained

    def eager_loader(*loader_args, **loader_kwargs):
        loader_kwargs["attn_implementation"] = "eager"
        return original_loader(*loader_args, **loader_kwargs)

    with patch.object(AutoModel, "from_pretrained", side_effect=eager_loader):
        model = PointRefer(emb_dim=512, proj_dim=512, num_heads=4, N_raw=2048,
                          num_affordance=23, n_groups=40, text_encoder_type=args.text_model).to(device)
    assert model.text_encoder.config._attn_implementation == "eager"
    criterion = HM_Loss().to(device)
    groups = [{"params": [p for n, p in model.named_parameters() if "text_encoder" not in n and p.requires_grad]},
              {"params": [p for n, p in model.named_parameters() if "text_encoder" in n and p.requires_grad], "lr": args.text_lr}]
    optimizer = torch.optim.Adam(groups, lr=args.lr, betas=(.9, .999), eps=1e-8, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=.5)
    best, start_epoch, global_step = -math.inf, 0, 0
    if args.resume:
        cp = torch.load(args.resume, map_location="cpu", weights_only=False)
        assert cp["upstream_commit"] == UPSTREAM_COMMIT
        model.load_state_dict(cp["model"])
        optimizer.load_state_dict(cp["optimizer"])
        scheduler.load_state_dict(cp["scheduler"])
        best, start_epoch, global_step = cp["best_val_aiou"], cp["epoch"] + 1, cp["global_step"]
        restore_rng(cp["rng"])
    logger = None
    try:
        from experiments.baseline_logging import BaselineLogger
        logger = BaselineLogger(args.out, f"PointRefer-{args.setting}", config,
                                enabled=args.wandb_mode != "disabled", entity=args.wandb_entity,
                                project=args.wandb_project, mode=args.wandb_mode)
    except ImportError:
        print("공통 W&B 모듈 없음: local JSONL 기록 사용", flush=True)
    run_start = time.perf_counter()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_start = time.perf_counter()
        loss_sum, data_wait, compute, batches = 0., 0., 0., 0
        last_end = time.perf_counter()
        for batch_index, (points, cls, gt, text, aff) in enumerate(train_loader):
            now = time.perf_counter()
            data_wait += now - last_end
            step_start = now
            points, gt = points.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            optimizer.zero_grad()
            prediction = model(text, points)
            loss = criterion(prediction, gt)
            if not torch.isfinite(loss):
                raise RuntimeError(f"유한하지 않은 loss: epoch={epoch} step={global_step}")
            loss.backward()
            if global_step == 0:
                grad = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
                assert grad and all(torch.isfinite(g).all().item() for g in grad), "gradient NaN/Inf"
                assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.text_encoder.parameters()), "text gradient 단절"
            optimizer.step()
            scalar = loss.item()
            loss_sum += scalar
            compute += time.perf_counter() - step_start
            batches += 1
            global_step += 1
            if global_step % args.log_every == 0 or global_step <= 3 or (args.smoke_steps and global_step == args.smoke_steps):
                elapsed = time.perf_counter() - epoch_start
                row = dict(epoch=epoch + 1, step=global_step, batch=batch_index + 1,
                           loss=scalar, mean_loss=loss_sum / batches, lr=optimizer.param_groups[0]["lr"],
                           data_wait_seconds=data_wait / batches, step_seconds=compute / batches,
                           samples_per_second=batches * args.batch_size / elapsed,
                           gpu_memory_gb=torch.cuda.max_memory_allocated() / 2**30,
                           estimated_epoch_seconds=elapsed / batches * len(train_loader),
                           elapsed_seconds=time.perf_counter() - run_start)
                append_json(args.out / "train_log.jsonl", row)
                atomic_json(args.out / "status.json", {"state": "training", **row,
                            "best_val_aiou": finite(best), "wandb_url": getattr(logger, "url", None)})
                if logger:
                    logger.log({"epoch": epoch + 1, **{"train/" + k: v for k, v in row.items() if isinstance(v, (float, int))}}, global_step)
                print(json.dumps(row), flush=True)
            last_end = time.perf_counter()
            if args.smoke_steps and global_step >= args.smoke_steps:
                break
        metrics, arrays = evaluate(model, val_loader, device, max_batches=1 if args.smoke_steps else None)
        row = {"epoch": epoch + 1, "step": global_step, "train_loss": loss_sum / batches, **metrics}
        append_json(args.out / "val_log.jsonl", row)
        print("validation " + json.dumps(row), flush=True)
        improved = metrics["aiou"] > best
        if improved:
            best = metrics["aiou"]
        scheduler.step()
        save_checkpoint(args.out / "last.pt", model, optimizer, scheduler, epoch, global_step, best, args)
        if improved:
            best_path = args.out / "bestval.pt"
            if best_path.exists():
                best_path.unlink()
            os.link(args.out / "last.pt", best_path)
        if logger:
            logger.log({"epoch": epoch + 1, **{"val/" + k: v for k, v in metrics.items() if isinstance(v, (float, int))}}, global_step)
        if args.smoke_steps:
            original = {k: v.detach().clone() for k, v in model.state_dict().items()}
            cp = torch.load(args.out / "last.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(cp["model"])
            assert all(torch.equal(v, model.state_dict()[k]) for k, v in original.items())
            atomic_json(args.out / "status.json", {"state": "smoke_passed", **row, "checkpoint_exact_reload": True})
            if logger:
                logger.finish()
            return
    # final은 last와 동일한 checkpoint임. 큰 optimizer state 중복 쓰기를 피함.
    final = args.out / "final.pt"
    if final.exists():
        final.unlink()
    os.link(args.out / "last.pt", final)
    test = OfficialLASO(args.data, "test", args.setting)
    assert len(test) == 2416
    test_loader = DataLoader(test, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True, shuffle=False)
    results = {}
    for name in ("bestval", "final"):
        cp = torch.load(args.out / f"{name}.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(cp["model"])
        metrics, arrays = evaluate(model, test_loader, device, votes=3)
        results[name] = {"checkpoint_epoch": cp["epoch"] + 1, **metrics}
        np.savez_compressed(args.out / f"test_{name}_predictions.npz", **arrays)
        atomic_json(args.out / "test_metrics.json", results)
        print("test " + name + " " + json.dumps(results[name]), flush=True)
        if logger:
            logger.log({"epoch": cp["epoch"] + 1, **{f"test/{name}/" + k: v for k, v in metrics.items() if isinstance(v, (float, int))}}, global_step)
    atomic_json(args.out / "status.json", {"state": "complete", "test": results,
                "elapsed_seconds": time.perf_counter() - run_start, "wandb_url": getattr(logger, "url", None)})
    if logger:
        logger.finish()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
