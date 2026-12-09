"""공통 수치 로그. 로컬 JSONL을 보존하고 선택적으로 W&B에 기록한다.

W&B에는 허용한 학습 설정과 Python 수치만 전달한다. 코드, 로그 원문,
질문, point cloud, checkpoint와 환경 변수는 업로드하지 않는다.
학습 루프에서는 train 지표를 50 step마다, val 지표를 epoch마다 호출한다.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import netrc
import numbers
import os
from pathlib import Path
import re
from typing import Any, Mapping
import warnings


# 경로, 사용자 정보, 데이터 내용, 인증 정보는 이 목록에 포함하지 않는다.
_CONFIG_KEYS = frozenset({
    "model", "architecture", "setting", "split", "dataset", "seed", "epochs",
    "batch_size", "batch", "lr", "learning_rate", "weight_decay", "optimizer",
    "scheduler", "scheduler_step", "scheduler_gamma", "warmup_epochs",
    "num_workers", "prefetch_factor", "persistent_workers", "amp", "precision",
    "num_points", "npoints", "dropout", "decoder_layers", "decoder_dim",
    "decoder_heads", "hidden_dim", "text_frozen", "vision_frozen",
    "train_text", "freeze_vision", "train_samples", "val_samples",
    "train_pairs", "pretrained", "pretraining", "loss", "loss_bce_weight",
    "loss_dice_weight", "voting", "num_votes", "log_every", "official_commit",
    "max_epochs", "patience", "min_delta", "partfield_frozen", "text_encoder",
    "drop_last", "bestmodel_initialization", "best_model_initialization",
    "attention_preserving", "attention_mode", "gradient_accumulation",
    "grad_accum_steps", "clip_grad_norm", "cudnn_benchmark", "tf32",
    "torch_compile", "num_train", "num_val", "num_test", "evaluation_protocol",
    "workers", "threads", "interop_threads", "text_lr", "text_model",
    "upstream_commit", "val_pairs", "torch_version", "validation_votes",
    "test_votes", "test_checkpoint_selection", "early_stop_min_epochs",
    "freeze_text", "query_mode", "similarity", "loss_kind", "vision_lr",
    "micro_batch_size", "vision_normalization_mode", "online_vision",
    "vision_parallel_devices", "validation_vision_devices",
})
_METRIC_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_./-]{0,127}$")
_SECRET_NAME = re.compile(r"api.?key|secret|password|token|credential", re.I)


def _numeric(value: Any) -> float | int | bool | None:
    # Tensor.item()를 여기서 호출하면 GPU 동기화가 생기므로 자동 변환하지 않는다.
    if isinstance(value, bool):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real) and math.isfinite(float(value)):
        return float(value)
    return None


def _safe_config(config: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in config.items():
        if key not in _CONFIG_KEYS:
            continue
        number = _numeric(value)
        if number is not None:
            result[key] = number
        elif isinstance(value, str) and len(value) <= 200:
            result[key] = value
        elif value is None:
            result[key] = None
    return result


def _has_credentials() -> bool:
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        entry = netrc.netrc().authenticators("api.wandb.ai")
        return bool(entry and entry[2])
    except (OSError, netrc.NetrcParseError):
        return False


class BaselineLogger:
    """SDK나 네트워크 오류가 있어도 학습을 계속하는 수치 기록기.

    ``step``은 optimizer의 전역 step이다. ``val/*`` 및 ``test/*``를
    기록할 때는 ``epoch``을 함께 전달한다. W&B의 내부 step은 직접
    지정하지 않아 같은 optimizer step에서 train/val을 함께 기록할 수 있다.
    ``enabled=False``이면 W&B 자체를 import하지 않는다.
    """

    def __init__(self, out, name, config, enabled=False, entity=None,
                 project="LASO-baseline", mode="offline"):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self._stream = (self.out / "metrics.jsonl").open("a", encoding="utf-8", buffering=1)
        self._run = None
        self._finished = False
        self._warned: set[str] = set()
        self.mode = "disabled"
        self.config = _safe_config(config)
        if not enabled:
            return

        # 명시적으로 환경 변수에 지정했을 때만 online으로 전환한다.
        requested = os.environ.get("WANDB_MODE", mode).lower()
        if requested in {"disabled", "off"}:
            return
        self.mode = "online" if requested == "online" else "offline"
        if self.mode == "online" and (not entity or not _has_credentials()):
            self.mode = "offline"
            self._warn("offline", "W&B 계정 또는 인증이 확정되지 않아 offline으로 기록합니다.")
        try:
            import wandb

            # SDK 자체의 로그 캡처, 소스 및 Git 수집과 시스템 관측을 끈다.
            # init/login/service 대기의 합이 최대 약 21초가 되도록 제한한다.
            settings = wandb.Settings(
                init_timeout=10, login_timeout=1, x_service_wait=10,
                finish_timeout=10, finish_timeout_raises=False,
                console="off", silent=True, quiet=True,
                save_code=False, disable_code=True, disable_git=True,
                disable_job_creation=True, x_disable_stats=True,
                x_disable_meta=True, x_disable_viewer=True,
            )
            self._run = wandb.init(
                entity=entity, project=project, name=name, config=self.config,
                dir=str(self.out), mode=self.mode, settings=settings, reinit="create_new",
            )
            self._run.define_metric("global_step")
            self._run.define_metric("epoch")
            for prefix in ("train/*", "perf/*", "time/*"):
                self._run.define_metric(prefix, step_metric="global_step")
            # W&B는 문자열 끝의 wildcard만 허용한다.
            for prefix in ("val/*", "validation/*", "test/*", "test_*"):
                self._run.define_metric(prefix, step_metric="epoch")
        except Exception:
            # SDK의 예외 문자열에 서버 응답이나 인증 정보가 있을 수 있다.
            self._run = None
            self.mode = "disabled"
            self._warn("init", "W&B 초기화가 완료되지 않아 로컬 JSONL 기록을 계속합니다.")

    def _warn(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            warnings.warn(message, RuntimeWarning, stacklevel=3)

    @property
    def url(self):
        if self._run is None or self.mode != "online":
            return None
        return self._run.url

    def log(self, data: Mapping[str, Any], step: int) -> None:
        if self._finished:
            return
        metrics = {}
        for key, value in data.items():
            if not isinstance(key, str) or not _METRIC_NAME.fullmatch(key) or _SECRET_NAME.search(key):
                continue
            number = _numeric(value)
            if number is not None:
                metrics[key] = number
        if not metrics:
            return
        metrics["global_step"] = int(step)
        record = {"at": datetime.now(timezone.utc).isoformat(), **metrics}
        self._stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        if self._run is None:
            return
        is_evaluation = any(k.startswith(("val/", "validation/", "test/", "test_")) for k in metrics)
        is_epoch_summary = "epoch" in metrics and not any(k.startswith("train/") for k in metrics)
        if step % 50 and not is_evaluation and not is_epoch_summary:
            return
        try:
            self._run.log(metrics)
        except Exception:
            self._run = None
            self._warn("log", "W&B 기록이 중단되어 로컬 JSONL 기록을 계속합니다.")

    def finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        self._stream.close()
        if self._run is not None:
            try:
                self._run.finish()
            except Exception:
                self._warn("finish", "W&B 종료가 완료되지 않았습니다. 로컬 JSONL은 보존했습니다.")

