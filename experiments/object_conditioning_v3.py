"""전체 질문에서 학습한 대상 표현으로 기존 Espresso decoder를 조건화한다.

기존 모델/학습기는 수정하지 않고 ``attach_object_conditioning``으로 부착한다.
대상 head의 감독 정답과 loss는 학습기가 별도로 처리한다. forward에는 GT,
물체 ID, 대상 category, 수동으로 고른 명사 구간을 전달하지 않는다.

학습형 token attention은 문법적인 명사를 추출한다고 보장하지 않는다.
``none``도 같은 대상 head를 가지며, 대상 보조 loss만 비교하는 대조군이다.
``decoder``는 모든 장면 점을 유지하며 cross-attention의 soft key bias를 쓴다.
``product``는 기존 기능 확률과 대상 확률을 곱한 값을 안정적인 logit으로 돌려준다.
"""
from __future__ import annotations

from contextlib import nullcontext
import math
import types

import torch
from torch import nn
from torch.nn import functional as F


CONDITIONING_VARIANTS = ("none", "decoder", "product")


class ObjectConditioningV3(nn.Module):
    """공유 point/text 투영을 입력받는 학습형 token pooling 및 대상 head."""

    def __init__(self, dim: int, *, conditioning="decoder", attention_strength=1.0,
                 attention_floor=0.05, seed=42, object_hidden_dim=64):
        super().__init__()
        if conditioning not in CONDITIONING_VARIANTS:
            raise ValueError(f"지원하지 않는 conditioning: {conditioning}")
        if not math.isfinite(attention_strength) or attention_strength < 0:
            raise ValueError("attention_strength는 유한한 0 이상의 값이어야 함")
        if not math.isfinite(attention_floor) or not 0 < attention_floor < 1:
            raise ValueError("attention_floor는 0과 1 사이여야 함")
        if not isinstance(object_hidden_dim, int) or isinstance(object_hidden_dim, bool) or object_hidden_dim < 1:
            raise ValueError("object_hidden_dim은 양의 정수여야 함")
        self.dim = int(dim)
        self.conditioning = conditioning
        self.attention_strength = float(attention_strength)
        self.attention_floor = float(attention_floor)
        self.seed = int(seed)
        self.object_hidden_dim = object_hidden_dim

        self.object_query = nn.Parameter(torch.empty(dim))
        nn.init.normal_(self.object_query, std=0.02)
        self.query_norm = nn.LayerNorm(dim)
        self.token_norm = nn.LayerNorm(dim)
        self.point_norm = nn.LayerNorm(dim)
        self.object_norm = nn.LayerNorm(dim)
        # concat([point, object])의 첫 Linear와 동등한 분해로 큰 반복 tensor를 피한다.
        self.point_to_hidden = nn.Linear(dim, object_hidden_dim)
        self.object_to_hidden = nn.Linear(dim, object_hidden_dim, bias=False)
        self.object_score = nn.Linear(object_hidden_dim, 1)
        nn.init.zeros_(self.object_score.weight)
        nn.init.zeros_(self.object_score.bias)

    def configuration(self):
        """attach_object_conditioning(model, **config)에 그대로 전달 가능한 설정."""
        return dict(conditioning=self.conditioning,
                    attention_strength=self.attention_strength,
                    attention_floor=self.attention_floor, seed=self.seed,
                    object_hidden_dim=self.object_hidden_dim)

    def forward(self, point_features, pooled, tokens, token_pad):
        if point_features.ndim != 3 or tokens.ndim != 3:
            raise ValueError("point_features와 tokens는 [B,N,D]/[B,L,D]여야 함")
        if pooled.shape != (point_features.shape[0], self.dim):
            raise ValueError("pooled shape가 장면 batch/공유 투영 차원과 다름")
        if tokens.shape[0] != pooled.shape[0] or tokens.shape[-1] != self.dim:
            raise ValueError("tokens의 batch 또는 공유 투영 차원이 다름")
        if token_pad.shape != tokens.shape[:2] or token_pad.dtype != torch.bool:
            raise ValueError("token_pad는 [B,L] bool mask여야 함")
        if token_pad.all(dim=-1).any():
            raise ValueError("대상 표현을 만들 유효 text token이 없는 질문이 있음")
        query = self.query_norm(pooled + self.object_query)
        keys = self.token_norm(tokens)
        # softmax는 float32로 계산한다. padding token은 정확히 가중치 0이다.
        scores = torch.einsum("bd,bld->bl", query.float(), keys.float()) / math.sqrt(self.dim)
        scores = scores.masked_fill(token_pad, float("-inf"))
        weights = torch.softmax(scores.float(), dim=-1)
        object_embedding = torch.einsum("bl,bld->bd", weights.to(tokens.dtype), tokens)
        hidden = (self.point_to_hidden(self.point_norm(point_features))
                  + self.object_to_hidden(self.object_norm(object_embedding)).unsqueeze(1))
        object_logits = self.object_score(F.gelu(hidden)).squeeze(-1).float()
        return object_logits, weights

    def attention_bias(self, object_logits):
        """[B,N] bias. 첫 점의 상수를 빼도 softmax 결과는 바뀌지 않는다.

        상수 초기 예측에서 bias가 정확히 0이 되어 원래 attention을 보존한다.
        float32로 계산하고 SDPA 직전에 attention dtype으로 변환한다.
        """
        probability = object_logits.float().sigmoid()
        safe = self.attention_floor + (1.0 - self.attention_floor) * probability
        bias = self.attention_strength * safe.log()
        return bias - bias[:, :1]


def _validate_cross_attention(cross, dim):
    if (not isinstance(cross, nn.MultiheadAttention)
            or not cross.batch_first or cross.embed_dim != dim
            or not cross._qkv_same_embed_dim or cross.in_proj_weight is None
            or cross.bias_k is not None or cross.bias_v is not None or cross.add_zero_attn):
        raise ValueError("현재 Espresso의 batch_first 동일차원 cross-attention만 지원함")


def _biased_cross_attention(cross, query, key_value, point_bias):
    """기존 MHA의 projection을 재사용하고 [B,1,1,N] bias를 broadcast한다.

    [B*heads,L,N] mask를 직접 만들지 않는다. 실제 SDPA backend의 메모리와
    속도는 장치/정밀도에 따라 달라지므로 별도 측정이 필요하다.
    """
    batch, length, dim = query.shape
    heads, head_dim = cross.num_heads, dim // cross.num_heads
    weights, bias = cross.in_proj_weight, cross.in_proj_bias
    q = F.linear(query, weights[:dim], None if bias is None else bias[:dim])
    kv = F.linear(key_value, weights[dim:], None if bias is None else bias[dim:])
    k, v = kv.split(dim, dim=-1)
    q = q.reshape(batch, length, heads, head_dim).transpose(1, 2)
    k = k.reshape(batch, key_value.shape[1], heads, head_dim).transpose(1, 2)
    v = v.reshape(batch, key_value.shape[1], heads, head_dim).transpose(1, 2)
    attended = F.scaled_dot_product_attention(
        q, k, v, attn_mask=point_bias[:, None, None, :].to(q.dtype),
        dropout_p=cross.dropout if cross.training else 0.0, is_causal=False)
    attended = attended.transpose(1, 2).contiguous().reshape(batch, length, dim)
    return F.linear(attended, cross.out_proj.weight, cross.out_proj.bias)


def probability_product_logits(affordance_logits, object_logits):
    """logit(sigmoid(a)*sigmoid(o))를 확률 clamp 없이 안정적으로 계산한다.

    a+o-log(1+exp(a)+exp(o)) 항등식을 사용한다. 대상 초기 확률 0.5일 때
    product의 초기 최종 확률은 기존 모델의 절반이며 baseline parity가 아니다.
    """
    a, o = affordance_logits.float(), object_logits.float()
    return a + o - torch.logaddexp(torch.zeros_like(a), torch.logaddexp(a, o))


def _apply_existing_local(model, xyz, point_features, neighbors):
    if not hasattr(model, "local_adapter"):
        return point_features
    if neighbors is None:
        # 기존 v3 학습/평가와 동일한 CPU cKDTree 동률 규칙을 유지한다.
        import numpy as np
        from experiments.cache_local_neighbors_v3 import compute_neighbors
        mode = "random" if model.local_adapter.variant == "random" else "nearest"
        pairs = [compute_neighbors(points, mode=mode, seed=model.local_adapter.seed)
                 for points in xyz.detach().float().cpu().numpy()]
        neighbors = tuple(torch.from_numpy(np.stack([pair[i] for pair in pairs])).to(xyz.device)
                          for i in range(2))
    return model.local_adapter(xyz, point_features, neighbors=neighbors)


def _normalize_xyz(model, xyz):
    """기존 PartField의 정규화 함수를 재사용해 좌표 진단의 변경도 반영한다."""
    normalize = getattr(model.vision, "normalize", None)
    if normalize is None:
        # 특징 캐시 사용 시 vision은 UnavailableVision일 수 있다.
        from espresso.model import PartFieldEncoder
        normalize = PartFieldEncoder.normalize
    return normalize(xyz)


def _object_conditioned_forward(self, xyz, texts, obj_index=None, point_feat=None,
                                neighbors=None, return_aux=False):
    """v3의 장면당 질문 하나만 지원한다. GT/object ID 입력은 받지 않는다."""
    if xyz.ndim != 3 or xyz.shape[-1] != 3 or xyz.shape[0] != len(texts):
        raise ValueError("현재 object conditioning은 장면당 질문 하나(k=1)만 지원함")
    if obj_index is not None and not torch.equal(
            obj_index, torch.arange(xyz.shape[0], device=obj_index.device)):
        raise ValueError("obj_index는 k=1 배치 대응 인덱스여야 함; 장면 내부 ID가 아님")
    if point_feat is None:
        point_feat = self.vision(xyz)
    point_feat = _apply_existing_local(self, xyz, point_feat, neighbors)
    pooled, tokens, pad = self.text(texts, xyz.device)
    autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                if xyz.device.type == "cuda" else nullcontext())
    with autocast:
        values = self.point_in(point_feat)
        key = self.kv_norm(values + self.pos(_normalize_xyz(self, xyz)))
        projected_pool, projected_tokens = self.pool_in(pooled), self.tok_in(tokens)
        object_logits, token_weights = self.object_conditioning(
            values, projected_pool, projected_tokens, pad)
        q = torch.cat([projected_pool.unsqueeze(1), projected_tokens], dim=1)
        q_pad = torch.cat([pad.new_zeros(pad.shape[0], 1), pad], dim=1)
        point_bias = (self.object_conditioning.attention_bias(object_logits)
                      if self.object_conditioning.conditioning == "decoder" else None)
        for layer in self.layers:
            if point_bias is None:
                q = layer(q, q_pad, key, key, 1)
            else:
                q = q + _biased_cross_attention(layer.cross, layer.n1(q), key, point_bias)
                h = layer.n2(q)
                q = q + layer.self_attn(h, h, h, key_padding_mask=q_pad, need_weights=False)[0]
                q = q + layer.ffn(layer.n3(q))
        text_embedding = F.normalize(self.q_out(q[:, 0]), dim=-1)
        point_embedding = F.normalize(self.p_out(values), dim=-1)
        logits = torch.einsum("bnd,bd->bn", point_embedding, text_embedding)
    logits = logits.float() * self.logit_scale.exp() + self.logit_bias
    if self.object_conditioning.conditioning == "product":
        logits = probability_product_logits(logits, object_logits)
    return (logits, object_logits, token_weights) if return_aux else logits


def attach_object_conditioning(model, conditioning="decoder", attention_strength=1.0,
                               attention_floor=0.05, seed=42, object_hidden_dim=64):
    """기존 모델에 대상 branch를 한 번 부착한다."""
    if hasattr(model, "object_conditioning"):
        raise ValueError("object_conditioning이 이미 부착되어 있음")
    dim = model.tok_in.out_features
    if model.pool_in.out_features != dim:
        raise ValueError("text pooled/token의 공유 투영 차원이 다름")
    for layer in model.layers:
        _validate_cross_attention(layer.cross, dim)
    # CPU RNG만 저장하며 CUDA 장치를 열거나 GPU 연산을 수행하지 않는다.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        module = ObjectConditioningV3(
            dim, conditioning=conditioning, attention_strength=attention_strength,
            attention_floor=attention_floor, seed=seed, object_hidden_dim=object_hidden_dim)
    module = module.to(device=model.tok_in.weight.device, dtype=model.tok_in.weight.dtype)
    module.train(model.training)
    model.object_conditioning = module
    model.forward = types.MethodType(_object_conditioned_forward, model)
    return model
