"""PartField의 사용하지 않는 PVCNN 후속 block 계산을 생략하는 검증용 옵션.

TriPlanePC2Encoder의 pvcnn/use_point_scatter 경로는 첫 번째 point feature만
소비한다. 모든 하위 module과 parameter는 보존하고 forward의 실행 범위만 줄인다.
전체 PartField feature와 gradient 동등성 검증 전 학습에는 적용하지 않는다.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn

from partfield.model.PVCNN.pc_encoder import PVCNNEncoder
from partfield.model.PVCNN.encoder_pc import TriPlanePC2Encoder


class FirstBlockOnlyPVCNNEncoder(PVCNNEncoder):
    """하위 module을 제거하지 않아 기존 checkpoint/optimizer 파라미터를 유지한다."""

    def forward(self, input_pc, mv_feat=None, pc2pc_idx=None):
        if self.use_2d_feat or mv_feat is not None or pc2pc_idx is not None:
            raise RuntimeError("first-block 최적화는 multiview/2D feature 없는 입력만 지원함")
        if input_pc.ndim != 3 or input_pc.shape[-1] != 6 or self.append_channel != 2:
            raise RuntimeError("검증한 XYZ+3 feature 경로와 입력 채널이 다름")
        # 원본 PVCNNEncoder.forward의 첫 block 직전/직후 계산을 그대로 유지한다.
        features = input_pc.permute(0, 2, 1) * 2
        coords = features[:, :3, :]
        zero_padding = torch.zeros(features.shape[0], self.append_channel, features.shape[-1],
                                   device=features.device, dtype=torch.float)
        features = torch.cat([features, zero_padding], dim=1)
        features, _, voxel_feature = self.encoder[0]((features, coords))
        return [voxel_feature], [features]


def enable_first_block_only(encoder):
    """지원 조건을 검사하고 해당 TriPlanePC2Encoder 인스턴스만 변경한다.

    이 함수를 호출하는 쪽에서 전체 feature/gradient 동등성을 먼저 확인해야 한다.
    원본 공유 파일과 다른 모델 인스턴스는 변경하지 않는다.
    """
    if not isinstance(encoder, TriPlanePC2Encoder):
        raise TypeError("TriPlanePC2Encoder 인스턴스가 필요함")
    if encoder.cfg.point_encoder_type != "pvcnn" or encoder.cfg.use_point_scatter is not True:
        raise RuntimeError("pvcnn/use_point_scatter=True 설정만 지원함")
    pc = encoder.pc_encoder
    if type(pc) is FirstBlockOnlyPVCNNEncoder:
        return dict(already_enabled=True, original_blocks=len(pc.encoder), executed_blocks=1)
    if type(pc) is not PVCNNEncoder or pc.use_2d_feat or pc.append_channel != 2 or len(pc.encoder) != 4:
        raise RuntimeError("검증 대상 PVCNN 구조 또는 no-multiview 조건과 다름")
    first_ids = {id(p) for p in pc.encoder[0].parameters()}
    tail = list(pc.encoder)[1:]
    if any(id(p) in first_ids for block in tail for p in block.parameters()):
        raise RuntimeError("생략할 block과 첫 block이 파라미터를 공유함")
    for block in tail:
        for module in block.modules():
            if isinstance(module, nn.modules.dropout._DropoutNd) and module.p != 0:
                raise RuntimeError("생략할 block에 난수 상태를 바꾸는 Dropout이 있음")
            if getattr(module, "track_running_stats", False):
                raise RuntimeError("생략할 block에 running statistics 갱신이 있음")
            if module._forward_hooks or module._forward_pre_hooks:
                raise RuntimeError("생략할 block에 실행 부작용이 있는 hook이 있음")
    old_keys = tuple(encoder.state_dict())
    old_params = tuple((name, id(p)) for name, p in encoder.named_parameters())
    pc.__class__ = FirstBlockOnlyPVCNNEncoder
    if old_keys != tuple(encoder.state_dict()) or old_params != tuple(
            (name, id(p)) for name, p in encoder.named_parameters()):
        raise RuntimeError("forward 변경 후 state_dict 또는 파라미터 identity가 바뀜")
    package = Path(__file__).resolve().parents[1] / "espresso/partfield/model/PVCNN"
    return dict(already_enabled=False, original_blocks=4, executed_blocks=1,
                state_dict_keys_preserved=True, parameter_identities_preserved=True,
                point_scatter=True, multiview=False, full_partfield_parity_required=True,
                source_sha256={name: hashlib.sha256((package / name).read_bytes()).hexdigest()
                               for name in ("pc_encoder.py", "encoder_pc.py")})


def disable_first_block_only(encoder):
    """검증용 전환을 원래 forward로 복원한다. 파라미터와 통계는 보존한다."""
    if type(encoder.pc_encoder) is not FirstBlockOnlyPVCNNEncoder:
        raise RuntimeError("first-block 최적화가 적용된 인스턴스가 아님")
    encoder.pc_encoder.__class__ = PVCNNEncoder
