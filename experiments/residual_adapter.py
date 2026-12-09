"""동결 baseline에 장면 전용 bounded logit residual을 추가하는 후보 방법.

원래 baseline 객체를 그대로 참조하며 복제하지 않는다. forward는 장면 경로,
forward_single 또는 .base는 기존 단일 입력 경로다. 배포 애플리케이션이 입력
모드를 명시한다는 조건이며, 물체 수나 입력 종류를 자동 판별하는 방법이 아니다.
Baseline checkpoint를 복원한 다음 wrapper를 생성해야 한다.
"""
from __future__ import annotations

import math

import torch
from torch import nn


def normalize_xyz(xyz: torch.Tensor) -> torch.Tensor:
    """기존 PartField의 bounding-box 정규화와 같은 좌표를 계산한다."""
    low = xyz.amin(dim=1, keepdim=True)
    high = xyz.amax(dim=1, keepdim=True)
    center = (low + high) * 0.5
    scale = 1.8 / (high - low).amax(dim=-1, keepdim=True).clamp(min=1e-6)
    return (xyz - center) * scale


class SceneResidualAdapter(nn.Module):
    """장면 입력에만 적용하는 작은 residual head.

    Args:
        base: 원래 Espresso3D. 같은 객체를 등록하고 전체 동결한다.
        hidden_dim: point/query projection 크기.
        max_residual: tanh로 제한할 logit 변화의 절댓값 상한.
        feature_dim: 생략하면 base.vision.out_dim을 사용한다.
        query_dim: 생략하면 base.text.embed_dim을 사용한다.

    장면 forward 입력은 xyz[B,N,3], texts[B], point_feat[B,N,F]이다.
    한 장면당 query 하나를 지원한다. LASO 평가는 .base로 수행한다.
    optimizer에는 adapter_parameters() 또는 requires_grad=True인 파라미터만
    전달한다. 저장 시 adapter_state_dict()를 쓰면 큰 baseline을 중복 저장하지 않는다.
    """

    def __init__(
        self,
        base: nn.Module,
        hidden_dim: int = 64,
        max_residual: float = 2.0,
        feature_dim: int | None = None,
        query_dim: int | None = None,
    ):
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim은 양수여야 합니다.")
        if not math.isfinite(max_residual) or max_residual <= 0:
            raise ValueError("max_residual은 유한한 양수여야 합니다.")
        self.base = base
        self.base.requires_grad_(False)
        self.base.eval()
        self.feature_dim = int(feature_dim if feature_dim is not None else base.vision.out_dim)
        self.query_dim = int(query_dim if query_dim is not None else base.text.embed_dim)
        if self.feature_dim <= 0 or self.query_dim <= 0:
            raise ValueError("feature/query 차원은 양수여야 합니다.")
        self.hidden_dim = int(hidden_dim)
        self.max_residual = float(max_residual)
        self.adapter = nn.ModuleDict({
            "point": nn.Sequential(nn.LayerNorm(self.feature_dim),
                                    nn.Linear(self.feature_dim, hidden_dim), nn.GELU()),
            "query": nn.Sequential(nn.LayerNorm(self.query_dim),
                                    nn.Linear(self.query_dim, hidden_dim), nn.GELU()),
            "head": nn.Sequential(nn.Linear(3 * hidden_dim + 4, 2 * hidden_dim), nn.GELU(),
                                   nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(),
                                   nn.Linear(hidden_dim, 1)),
        })
        # 처음에는 baseline 출력과 정확히 일치하도록 마지막 layer만 0으로 둔다.
        nn.init.zeros_(self.adapter["head"][-1].weight)
        nn.init.zeros_(self.adapter["head"][-1].bias)

    def train(self, mode: bool = True):
        """Residual은 학습 모드로 바꾸어도 baseline은 항상 eval로 유지한다."""
        super().train(mode)
        self.base.eval()
        return self

    def adapter_parameters(self):
        return self.adapter.parameters()

    def trainable_parameters(self):
        """기존 Espresso optimizer 구분 형식과 호환되는 (residual, text) 목록."""
        return list(self.adapter.parameters()), []

    def adapter_state_dict(self):
        """Baseline을 포함하지 않는 작은 CPU checkpoint를 반환한다."""
        return {name: value.detach().cpu().clone() for name, value in self.adapter.state_dict().items()}

    def load_adapter_state_dict(self, state, strict: bool = True):
        return self.adapter.load_state_dict(state, strict=strict)

    def configuration(self):
        return {
            "method": "scene_residual_adapter",
            "hidden_dim": self.hidden_dim,
            "max_residual_logits": self.max_residual,
            "feature_dim": self.feature_dim,
            "query_dim": self.query_dim,
            "trainable_parameters": sum(p.numel() for p in self.adapter.parameters()),
            "frozen": "기존 baseline의 vision/text encoder와 decoder 전체",
            "initialization": "최종 Linear의 weight와 bias를 0으로 초기화",
            "inputs": "정규화 xyz, baseline logits, projected point feature, global mean, pooled text",
            "routing": "forward는 장면, forward_single/.base는 원래 단일 입력. 애플리케이션이 경로 지정",
            "automatic_input_detection": False,
            "single_object_retention": "단일 입력 경로가 baseline을 그대로 사용하므로 구조적으로 유지; 장면 모델의 일반화 근거와 구분",
        }

    @torch.no_grad()
    def forward_single(self, xyz, texts, point_feat=None, obj_index=None):
        """명시적 단일 입력 경로. Residual을 계산하거나 적용하지 않는다."""
        self.base.eval()
        return self.base(xyz, texts, point_feat=point_feat, obj_index=obj_index)

    def forward(self, xyz, texts, point_feat=None):
        """장면 경로의 logits[B,N]. GT/instance mask 없이 전체 장면만 사용한다."""
        if xyz.ndim != 3 or xyz.shape[-1] != 3 or xyz.shape[0] != len(texts):
            raise ValueError("xyz[B,N,3]와 장면당 하나인 texts[B]가 필요합니다.")
        if xyz.shape[1] == 0:
            raise ValueError("장면 point cloud가 비어 있습니다.")
        self.base.eval()
        with torch.no_grad():
            features = self.base.vision(xyz) if point_feat is None else point_feat
            if features.shape != (*xyz.shape[:2], self.feature_dim):
                raise ValueError("point_feat의 batch/point/feature 차원이 맞지 않습니다.")
            # 원래 baseline도 정확히 같은 feature를 사용한다. 캐시가 없을 때 중복 계산하지 않는다.
            base_logits = self.base(xyz, texts, point_feat=features)
            pooled, _, _ = self.base.text(texts, xyz.device)
        if base_logits.shape != xyz.shape[:2] or pooled.shape != (xyz.shape[0], self.query_dim):
            raise ValueError("baseline logits 또는 pooled text의 차원이 계약과 다릅니다.")
        features = features.detach().float()
        pooled = pooled.detach().float()
        point = self.adapter["point"](features)
        global_context = point.mean(dim=1, keepdim=True).expand_as(point)
        query = self.adapter["query"](pooled).unsqueeze(1).expand_as(point)
        inputs = torch.cat((normalize_xyz(xyz.detach().float()), base_logits.detach().float().unsqueeze(-1),
                            point, global_context, query), dim=-1)
        raw = self.adapter["head"](inputs).squeeze(-1)
        residual = self.max_residual * raw.float().tanh()
        return base_logits.detach().float() + residual
