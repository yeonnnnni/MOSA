"""local_aug 비교 실험의 경량 checkpoint를 원본 snapshot과 결합해 추론 모델로 복원.

load_local_aug_snapshot()은 CUDA 추론용이다. import, --help, --inspect,
--cpu-check는 CUDA 초기화나 encoder 다운로드 없이 동작한다. 원본 snapshot 위치를
바꿔도 SHA256이 같아야 하며, smoke checkpoint는 명시적으로 허용해야 한다.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ARMS = ("control", "aug", "local", "local_aug")


def _digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _state_digest(state):
    result = hashlib.sha256()
    for key, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        result.update(key.encode())
        result.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        result.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def _read_bundle(checkpoint, source_checkpoint=None, allow_smoke=False, verify_code=True):
    path = Path(checkpoint).expanduser().resolve(strict=True)
    light = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if not light.get("requires_source_snapshot") or light.get("arm") not in ARMS:
        raise ValueError("지원되는 local_aug 비교 실험의 경량 checkpoint가 아님")
    if light.get("incomplete_epoch") and not allow_smoke:
        raise ValueError("smoke checkpoint는 allow_smoke=True로 명시적으로 허용해야 함")
    if light.get("setting") not in ("seen", "unseen"):
        raise ValueError("checkpoint의 seen/unseen 설정이 없음")
    protocol = light.get("protocol", {})
    if protocol.get("config", {}).get("arm") != light["arm"]:
        raise ValueError("checkpoint와 protocol의 arm이 다름")
    expected_sha = light.get("checkpoint_sha256", "")
    if not re.fullmatch(r"[a-f0-9]{64}", expected_sha):
        raise ValueError("원본 snapshot SHA256이 없음")
    if protocol.get("checkpoint_sha256") != expected_sha:
        raise ValueError("checkpoint와 protocol의 원본 snapshot SHA256이 다름")
    pointer = source_checkpoint if source_checkpoint is not None else light.get("source_checkpoint")
    if not pointer:
        raise FileNotFoundError("source_checkpoint 인자로 원본 snapshot 경로를 지정해야 함")
    source = Path(pointer).expanduser()
    if source_checkpoint is None and not source.is_absolute():
        source = path.parent / source
    # 명시적으로 전달한 상대경로는 일반 파일 API처럼 호출자의 현재 작업 폴더 기준이다.
    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"원본 snapshot이 없음. source_checkpoint로 경로를 지정할 수 있음: {source}")
    source_stat = source.stat()
    if _digest(source) != expected_sha:
        raise ValueError("원본 snapshot SHA256 불일치: 다른 encoder 가중치를 사용할 수 없음")
    full = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
    if full.get("setting") != light["setting"] or full.get("incomplete_epoch", False):
        raise ValueError("원본 snapshot의 setting 또는 완료 epoch 상태가 다름")
    state = light.get("model")
    if not isinstance(state, dict) or not state or any(
            key.startswith(("vision.", "text.")) or not isinstance(value, torch.Tensor)
            for key, value in state.items()):
        raise ValueError("경량 checkpoint에 encoder 가중치 또는 잘못된 state가 포함됨")
    full_state = full.get("model", {})
    if not any(key.startswith("vision.") for key in full_state) or not any(
            key.startswith("text.") for key in full_state):
        raise ValueError("원본 snapshot에 전체 vision/text 가중치가 없음")
    initial = {key: value for key, value in full_state.items()
               if not key.startswith(("vision.", "text."))}
    if _state_digest(initial) != light.get("initial_decoder_sha256"):
        raise ValueError("원본 snapshot decoder와 학습 초기 decoder SHA256이 다름")
    if verify_code:
        files = ["espresso/espresso/model.py"]
        if light["arm"] in ("local", "local_aug"):
            files.append("experiments/local_field.py")
        for name in files:
            if protocol.get("source_sha256", {}).get(name) != _digest(ROOT / name):
                raise ValueError(f"학습 시점과 추론 구현의 SHA256이 다름: {name}")
    if source.stat().st_size != source_stat.st_size or source.stat().st_mtime_ns != source_stat.st_mtime_ns:
        raise RuntimeError("원본 snapshot이 읽는 도중 변경됨")
    info = dict(checkpoint=str(path), checkpoint_sha256=_digest(path), arm=light["arm"],
                setting=light["setting"], epoch=light.get("epoch"), best_epoch=light.get("best_epoch"),
                source_checkpoint=str(source), source_checkpoint_sha256=expected_sha,
                source_epoch=full.get("epoch"), adapter=protocol.get("adapter"),
                validation=light.get("validation"), smoke=bool(light.get("incomplete_epoch")),
                source_code_verified=verify_code,
                feature_policy="online PartField 후 float16 반올림; 학습 feature cache의 dtype과 일치")
    return light, full, info


def inspect_local_aug_checkpoint(checkpoint, source_checkpoint=None, *, allow_smoke=False):
    """파일·SHA·구현 identity를 CPU에서 검증하고 모델을 생성하지 않고 metadata를 반환."""
    _, _, info = _read_bundle(checkpoint, source_checkpoint, allow_smoke)
    return info


def _adapter_kwargs(configuration):
    if not isinstance(configuration, dict) or configuration.get("method") != "local_field_adapter":
        raise ValueError("local arm의 LocalFieldAdapter 설정이 없음")
    names = ("feature_dim", "kind", "projected_dim", "hidden_dim", "neighbors", "chunk_size")
    if any(name not in configuration for name in names):
        raise ValueError("LocalFieldAdapter의 필수 구조 설정이 누락됨")
    return {name: configuration[name] for name in names}


def _restore_weights(model, light, full, adapter_factory):
    """전체 snapshot strict load 뒤 decoder/adapter의 키를 정확히 대조한다."""
    model.load_state_dict(full["model"], strict=True)
    if light["arm"] in ("local", "local_aug"):
        model.local_adapter = adapter_factory(**_adapter_kwargs(light["protocol"].get("adapter")))
    elif light["protocol"].get("adapter") is not None:
        raise ValueError("local이 없는 arm에 adapter 설정이 포함됨")
    expected = {key for key in model.state_dict() if not key.startswith(("vision.", "text."))}
    actual = set(light["model"])
    if expected != actual:
        raise ValueError(f"경량 decoder/adapter 키 불일치: missing={sorted(expected - actual)}, extra={sorted(actual - expected)}")
    missing, unexpected = model.load_state_dict(light["model"], strict=False)
    encoder_keys = {key for key in model.state_dict() if key.startswith(("vision.", "text."))}
    if set(missing) != encoder_keys or unexpected:
        raise ValueError("경량 checkpoint 적용 후 예상하지 않은 가중치 불일치가 남음")
    for key, value in model.state_dict().items():
        reference = full["model"][key] if key in encoder_keys else light["model"][key]
        if not torch.equal(value.cpu(), reference.cpu()):
            raise AssertionError(f"복원 가중치의 값이 다름: {key}")
    return model


class LocalAugSnapshot(nn.Module):
    """완전히 동결된 추론 모델. forward는 점별 logit을 반환하며 sigmoid는 호출자가 적용."""
    def __init__(self, espresso, metadata):
        super().__init__()
        self.espresso, self.metadata = espresso, metadata
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # 이 객체는 inference 전용이며 .train()으로 encoder 통계를 변경하지 않는다.
        return super().train(False)

    @torch.no_grad()
    def forward(self, xyz, texts, obj_index=None):
        if xyz.ndim != 3 or xyz.shape[-1] != 3 or min(xyz.shape[:2]) < 1:
            raise ValueError("xyz는 비어 있지 않은 [B,N,3] tensor여야 함")
        if not torch.is_floating_point(xyz) or not torch.isfinite(xyz).all():
            raise ValueError("xyz에는 유한한 실수 좌표만 입력해야 함")
        if not texts or len(texts) % xyz.shape[0] or any(not isinstance(text, str) for text in texts):
            raise ValueError("texts는 물체마다 같은 수의 질문을 포함한 문자열 목록이어야 함")
        if xyz.device != next(self.espresso.parameters()).device:
            raise ValueError("xyz와 복원 모델의 device가 다름")
        context = torch.autocast("cuda", dtype=torch.bfloat16) if xyz.is_cuda else nullcontext()
        with context:
            feature = self.espresso.vision(xyz).to(torch.float16).float()
            if hasattr(self.espresso, "local_adapter"):
                feature = self.espresso.local_adapter(xyz, feature)
            return self.espresso(xyz, texts, obj_index=obj_index, point_feat=feature)


def load_local_aug_snapshot(checkpoint, source_checkpoint=None, *, device="cuda", allow_smoke=False):
    """학습한 경량 파일과 동일 SHA의 원본 snapshot을 CUDA 추론 모델로 복원.

    입력 xyz의 LASO pc_normalize는 dataset에서 수행하며 이 함수가 추가 회전/크기
    증강을 적용하지 않는다. arbitrary raw 점군에서는 호출자가 같은 전처리를 적용한다.
    """
    light, full, info = _read_bundle(checkpoint, source_checkpoint, allow_smoke)
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("실제 PartField 추론 모델은 CUDA device가 필요함. CPU 점검은 inspect 또는 --cpu-check 사용")
    sys.path.insert(0, str(ROOT / "espresso"))
    sys.path.insert(0, str(ROOT))
    from espresso.model import Espresso3D
    from experiments.local_field import LocalFieldAdapter
    with torch.cuda.device(device):
        model = _restore_weights(Espresso3D(None), light, full, LocalFieldAdapter)
        model = LocalAugSnapshot(model, info).to(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return model


def cpu_structure_check():
    """실제 encoder 없이 strict 복원·SHA 거절·freeze·forward 경로를 CPU에서 검증."""
    from experiments.local_field import LocalFieldAdapter

    class TinyEspresso(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision = nn.Linear(3, 448)
            self.text = nn.Linear(2, 2)
            self.decoder = nn.Linear(448, 1)

        def forward(self, xyz, texts, obj_index=None, point_feat=None):
            return self.decoder(point_feat).squeeze(-1)

    if torch.cuda.is_initialized():
        raise RuntimeError("CPU 검증 전에 CUDA가 초기화되어 있음")
    torch.manual_seed(4382)
    original = TinyEspresso()
    full = dict(model=original.state_dict(), setting="seen", epoch=19)
    initial = {key: value for key, value in full["model"].items() if not key.startswith(("vision.", "text."))}
    results = []
    with tempfile.TemporaryDirectory(prefix="local_aug_loader_cpu_") as directory:
        directory = Path(directory)
        source = directory / "source.pt"
        torch.save(full, source)
        for arm in ARMS:
            trained = TinyEspresso()
            trained.load_state_dict(full["model"])
            if arm in ("local", "local_aug"):
                trained.local_adapter = LocalFieldAdapter()
            with torch.no_grad():
                trained.decoder.bias.add_(.1)
            light = dict(model={key: value for key, value in trained.state_dict().items()
                                if not key.startswith(("vision.", "text."))},
                         requires_source_snapshot=True, setting="seen", arm=arm,
                         source_checkpoint=str(directory / "moved_original.pt"),
                         checkpoint_sha256=_digest(source), initial_decoder_sha256=_state_digest(initial),
                         epoch=1, protocol=dict(config=dict(arm=arm), checkpoint_sha256=_digest(source),
                         adapter=trained.local_adapter.configuration() if hasattr(trained, "local_adapter") else None))
            path = directory / f"{arm}.pt"
            torch.save(light, path)
            checked, source_state, info = _read_bundle(path, source, verify_code=False)
            relative_override = os.path.relpath(source, Path.cwd())
            _, _, relative_info = _read_bundle(path, relative_override, verify_code=False)
            assert relative_info["source_checkpoint"] == str(source.resolve())
            restored = LocalAugSnapshot(_restore_weights(TinyEspresso(), checked, source_state, LocalFieldAdapter), info)
            restored.train()
            assert not any(module.training for module in restored.modules())
            assert not any(parameter.requires_grad for parameter in restored.parameters())
            xyz = torch.randn(2, 5, 3)
            logits = restored(xyz, ["query one", "query two"])
            feature = trained.vision(xyz).half().float()
            if hasattr(trained, "local_adapter"):
                feature = trained.local_adapter(xyz, feature)
            torch.testing.assert_close(logits, trained(xyz, [], point_feat=feature), rtol=0, atol=0)
            wrong = dict(checked, model=dict(checked["model"]))
            wrong["model"].pop("decoder.bias")
            try:
                _restore_weights(TinyEspresso(), wrong, source_state, LocalFieldAdapter)
            except ValueError:
                pass
            else:
                raise AssertionError("누락된 decoder 키가 거절되지 않음")
            results.append(dict(arm=arm, exact_weight_restore=True, frozen_eval=True,
                                exact_forward=True, missing_key_rejected=True,
                                cwd_relative_override_verified=True))
        wrong_source = directory / "wrong.pt"
        torch.save(dict(full, epoch=20), wrong_source)
        try:
            _read_bundle(path, wrong_source, verify_code=False)
        except ValueError as error:
            assert "SHA256" in str(error)
        else:
            raise AssertionError("다른 snapshot SHA256이 거절되지 않음")
    assert not torch.cuda.is_initialized()
    return dict(arms=results, snapshot_override_sha_verified=True,
                wrong_snapshot_rejected=True, cuda_initialized=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="경량 ckpt/best.pt")
    parser.add_argument("--source-checkpoint", type=Path, help="이동한 원본 snapshot의 경로; SHA256은 같아야 함")
    parser.add_argument("--inspect", action="store_true", help="CPU에서 metadata와 원본 SHA256만 검증")
    parser.add_argument("--cpu-check", action="store_true", help="작은 가짜 encoder로 구조 검증; GPU 사용 없음")
    parser.add_argument("--allow-smoke", action="store_true", help="smoke checkpoint의 명시적 검토를 허용")
    args = parser.parse_args(argv)
    if args.cpu_check:
        result = cpu_structure_check()
    elif args.inspect and args.checkpoint:
        result = inspect_local_aug_checkpoint(args.checkpoint, args.source_checkpoint, allow_smoke=args.allow_smoke)
    else:
        parser.error("--cpu-check 또는 --inspect --checkpoint PATH를 지정해야 함. 실제 모델은 Python API로 로드")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
