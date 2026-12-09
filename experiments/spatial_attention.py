"""좌표 기반 voxel 문맥을 사용하는 Espresso decoder 후보.

Mask3D/Point Transformer의 재구현이 아니다. 동일한 pretrained cross-attention에
공간별 평균 token을 공급하는 작은 비교 실험이다. 원본 decoder는 변경하지
않고 복사하며, 이미 동결된 vision/text encoder 객체만 공유한다.
"""
from __future__ import annotations

from contextlib import nullcontext
import copy
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


KINDS = ("full", "coarse_only", "fine_coarse")


def normalize_xyz(xyz: torch.Tensor) -> torch.Tensor:
    """PartField 기준: bbox 중심 0, 가장 긴 변 길이 1.8."""
    low, high = xyz.min(1, keepdim=True).values, xyz.max(1, keepdim=True).values
    scale = 1.8 / (high - low).max(-1, keepdim=True).values.clamp(min=1e-6)
    return (xyz - (low + high) * 0.5) * scale


def voxel_pool_tokens(
    xyz: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor | None = None,
    grid_sizes: Sequence[int] = (2, 4),
):
    """정규화 xyz로 voxel을 정하고 각 voxel의 key/value를 평균낸다.

    빈 voxel도 고정 크기 배열에 유지하되 True인 key_padding_mask로 제외한다.
    한 level 안의 point 수로 평균을 내므로 빽빽한 voxel의 점 수가 그대로
    attention token 수가 되지 않는다. 서로 다른 level은 별도 token으로 붙인다.
    반환: pooled_keys[B,M,D], pooled_values[B,M,D], empty_mask[B,M], counts[B,M].
    """
    if values is None:
        values = keys
    grids = tuple(grid_sizes)
    if not grids or any(not isinstance(g, int) or isinstance(g, bool) or g <= 0 for g in grids):
        raise ValueError("grid_sizes는 양의 정수로 이루어진 비어 있지 않은 목록이어야 합니다.")
    if len(set(grids)) != len(grids):
        raise ValueError("같은 grid 크기를 중복하지 마세요.")
    if xyz.ndim != 3 or xyz.shape[-1] != 3 or keys.ndim != 3 or keys.shape != values.shape:
        raise ValueError("xyz[B,N,3], 같은 shape의 keys/values[B,N,D]가 필요합니다.")
    if xyz.shape[:2] != keys.shape[:2] or xyz.shape[1] == 0:
        raise ValueError("좌표와 feature의 batch/point 수가 일치하고 점이 하나 이상이어야 합니다.")
    batch, n_points, dim = keys.shape
    pooled_keys, pooled_values, all_counts = [], [], []
    # 기존 정규화 범위는 [-0.9,0.9]. 고정 [-1,1] grid에 배치한다.
    coordinates = xyz.detach().float()
    for grid in grids:
        cells = torch.floor((coordinates + 1.0) * (grid / 2.0)).long().clamp(0, grid - 1)
        indices = cells[..., 0] * grid * grid + cells[..., 1] * grid + cells[..., 2]
        counts = torch.zeros((batch, grid ** 3, 1), device=keys.device, dtype=torch.float32)
        counts.scatter_add_(1, indices.unsqueeze(-1), torch.ones((batch, n_points, 1), device=keys.device))

        def pool(features):
            sums = torch.zeros((batch, grid ** 3, dim), device=features.device, dtype=torch.float32)
            sums.scatter_add_(1, indices.unsqueeze(-1).expand(-1, -1, dim), features.float())
            return (sums / counts.clamp(min=1.0)).to(dtype=features.dtype)

        pkeys = pool(keys)
        pooled_keys.append(pkeys)
        pooled_values.append(pkeys if values is keys else pool(values))
        all_counts.append(counts.squeeze(-1))
    counts = torch.cat(all_counts, dim=1)
    return torch.cat(pooled_keys, dim=1), torch.cat(pooled_values, dim=1), counts == 0, counts


class SpatialDecoderLayer(nn.Module):
    """원래 layer의 파라미터 이름을 유지하면서 cross-attention 문맥만 바꾼다."""

    def __init__(self, original: nn.Module, kind: str):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"지원하지 않는 kind: {kind}")
        self.kind = kind
        for name in ("n1", "cross", "n2", "self_attn", "n3", "ffn"):
            module = copy.deepcopy(getattr(original, name))
            module.requires_grad_(True)
            setattr(self, name, module)
        if kind == "fine_coarse":
            parameter = next(self.cross.parameters())
            self.coarse_gate = nn.Parameter(torch.zeros((), device=parameter.device, dtype=torch.float32))

    def forward(self, q, q_pad, k, v, k_per_obj, coarse=None):
        pairs, length, dim = q.shape
        if k_per_obj <= 0 or pairs % k_per_obj or pairs // k_per_obj != k.shape[0]:
            raise ValueError("장면별 query 개수와 cross-attention batch가 일치하지 않습니다.")
        h = self.n1(q).reshape(pairs // k_per_obj, k_per_obj * length, dim)
        if self.kind == "full":
            update = self.cross(h, k, v, need_weights=False)[0]
        else:
            if coarse is None:
                raise ValueError("공간 attention에는 pooled key/value와 빈 voxel mask가 필요합니다.")
            pooled_k, pooled_v, empty = coarse
            pooled_update = self.cross(h, pooled_k, pooled_v, key_padding_mask=empty, need_weights=False)[0]
            if self.kind == "coarse_only":
                update = pooled_update
            else:
                fine_update = self.cross(h, k, v, need_weights=False)[0]
                # 같은 pretrained cross weight를 사용한다. Gate만 추가 파라미터다.
                update = fine_update + self.coarse_gate.tanh().to(pooled_update.dtype) * pooled_update
        q = q + update.reshape(pairs, length, dim)
        h = self.n2(q)
        q = q + self.self_attn(h, h, h, key_padding_mask=q_pad, need_weights=False)[0]
        return q + self.ffn(self.n3(q))


class SpatialEspresso(nn.Module):
    """동결 encoder를 공유하고 decoder를 독립 복사한 공간 attention 후보.

    base_model의 vision/text는 생성 전에 requires_grad=False, eval이어야 한다.
    생성 과정에서 원본 decoder나 encoder의 파라미터/동결 설정을 바꾸지 않는다.
    baseline을 teacher로 남겨 두어도 이 모델의 decoder 학습은 영향을 주지 않는다.

    기존 forward(xyz,texts,obj_index=None,point_feat=None)와 같은 계약이다.
    obj_index가 있으면 원본과 같이 같은 장면의 query가 연속되고 장면당 query
    개수가 같아야 한다. 패딩된 text token은 원래 self-attention mask로 제외한다.
    """

    def __init__(self, base_model, kind="fine_coarse", grid_sizes=(2, 4)):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind는 {KINDS} 중 하나여야 합니다.")
        grids = tuple(grid_sizes)
        if not grids or any(not isinstance(g, int) or isinstance(g, bool) or g <= 0 for g in grids):
            raise ValueError("grid_sizes는 양의 정수 목록이어야 합니다.")
        if len(set(grids)) != len(grids):
            raise ValueError("grid 크기가 중복되었습니다.")
        for name in ("vision", "text"):
            encoder = getattr(base_model, name)
            if encoder.training or any(p.requires_grad for p in encoder.parameters()):
                raise ValueError(f"공유할 {name} encoder를 먼저 eval().requires_grad_(False)로 설정하세요.")
        self.kind, self.grid_sizes = kind, grids
        self.vision, self.text = base_model.vision, base_model.text
        for name in ("point_in", "pos", "kv_norm", "tok_in", "pool_in", "q_out", "p_out"):
            module = copy.deepcopy(getattr(base_model, name))
            module.requires_grad_(True)
            setattr(self, name, module)
        self.layers = nn.ModuleList(SpatialDecoderLayer(layer, kind) for layer in base_model.layers)
        self.logit_scale = nn.Parameter(base_model.logit_scale.detach().clone())
        self.logit_bias = nn.Parameter(base_model.logit_bias.detach().clone())

    def train(self, mode=True):
        super().train(mode)
        self.vision.eval()
        self.text.eval()
        return self

    def trainable_parameters(self):
        decoder = [p for name, p in self.named_parameters()
                   if p.requires_grad and not name.startswith(("vision.", "text."))]
        return decoder, []

    def decoder_state_dict(self):
        """Encoder를 제외한 CPU checkpoint. 원래 decoder의 key 이름을 유지한다."""
        return {name: value.detach().cpu().clone() for name, value in self.state_dict().items()
                if not name.startswith(("vision.", "text."))}

    def load_decoder_state_dict(self, state, strict=True):
        expected = {name for name in self.state_dict() if not name.startswith(("vision.", "text."))}
        if strict and set(state) != expected:
            raise ValueError(f"decoder checkpoint key 불일치: missing={sorted(expected-set(state))[:5]}, "
                             f"unexpected={sorted(set(state)-expected)[:5]}")
        if any(name.startswith(("vision.", "text.")) for name in state):
            raise ValueError("공유 encoder는 decoder checkpoint로 변경할 수 없습니다.")
        return self.load_state_dict(state, strict=False)

    def configuration(self):
        return {
            "kind": self.kind,
            "grid_sizes": self.grid_sizes,
            "max_coarse_tokens": sum(g ** 3 for g in self.grid_sizes),
            "pooling": "정규화 xyz의 voxel별 key/value 평균, 빈 voxel은 key_padding_mask로 제외",
            "cross_weights": "fine과 coarse가 각 layer의 기존 cross-attention weight를 공유",
            "gate": "fine_coarse는 layer별 tanh(scalar), 0 초기화" if self.kind == "fine_coarse" else "없음",
            "initial_baseline_equivalence": self.kind in {"full", "fine_coarse"},
            "trainable_parameters": sum(p.numel() for p in self.trainable_parameters()[0]),
            "encoder_sharing": "동결 vision/text만 공유, decoder는 독립 복사",
            "inference_inputs": "point cloud와 text, GT instance/target 정보 불필요",
            "scope": "공간 token pooling 비교 후보이며 특정 기존 논문의 재구현이 아님",
        }

    def forward(self, xyz, texts, obj_index=None, point_feat=None):
        if xyz.ndim != 3 or xyz.shape[-1] != 3 or xyz.shape[0] == 0 or xyz.shape[1] == 0:
            raise ValueError("비어 있지 않은 xyz[B,N,3]가 필요합니다.")
        n_objects = xyz.shape[0]
        if len(texts) == 0 or len(texts) % n_objects:
            raise ValueError("모든 장면에 같은 수의 query가 필요합니다.")
        k_per_obj = len(texts) // n_objects
        if obj_index is not None:
            expected = torch.arange(n_objects, device=obj_index.device).repeat_interleave(k_per_obj)
            if not torch.equal(obj_index, expected):
                raise ValueError("obj_index는 장면별 연속 query 순서여야 합니다.")
        with torch.no_grad():
            features = self.vision(xyz) if point_feat is None else point_feat
            pooled, tokens, pad = self.text(texts, xyz.device)
        if features.ndim != 3 or features.shape[:2] != xyz.shape[:2]:
            raise ValueError("point_feat와 xyz의 batch/point 수가 다릅니다.")
        # 기존 구현과 같이 CUDA에서 decoder는 bfloat16 autocast를 사용한다.
        context = torch.autocast("cuda", dtype=torch.bfloat16) if xyz.is_cuda else nullcontext()
        with context:
            normalized = normalize_xyz(xyz.float())
            # 외부 local adapter가 만든 feature에는 gradient를 전달한다.
            # 실제 vision encoder 계산은 위 no_grad 문맥에서 이미 동결되어 있다.
            value = self.point_in(features)
            key = self.kv_norm(value + self.pos(normalized))
            coarse = None
            if self.kind != "full":
                pooled_k, pooled_v, empty, _ = voxel_pool_tokens(normalized, key, key, self.grid_sizes)
                coarse = pooled_k, pooled_v, empty
            query = torch.cat((self.pool_in(pooled.detach()).unsqueeze(1), self.tok_in(tokens.detach())), dim=1)
            query_pad = torch.cat((pad.new_zeros(pad.shape[0], 1), pad), dim=1)
            for layer in self.layers:
                query = layer(query, query_pad, key, key, k_per_obj, coarse)
            text_vector = F.normalize(self.q_out(query[:, 0]), dim=-1).view(n_objects, k_per_obj, -1)
            point_vector = F.normalize(self.p_out(value), dim=-1)
            logits = torch.einsum("ond,okd->okn", point_vector, text_vector).reshape(len(texts), -1)
        return logits.float() * self.logit_scale.exp() + self.logit_bias


def build_spatial_model(base_model, kind="fine_coarse", grid_sizes=(2, 4)):
    """Baseline 복원·encoder 동결 후 호출한다. 반환 모델을 지정 GPU로 이동한다."""
    return SpatialEspresso(base_model, kind=kind, grid_sizes=grid_sizes)
