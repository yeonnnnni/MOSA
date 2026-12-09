"""동일 descriptor 폭으로 국소 이웃과 입력 요약의 효과를 분리하는 adapter.

기존 local_field.py의 full 8/24 계산과 가중치 이름을 유지한다. 각 ablation은
제거한 descriptor block을 0으로 채운다. 따라서 총 parameter 수는 같지만 실제
사용되는 입력과 gradient가 도달하는 일부 weight 열은 달라질 수 있다.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


VARIANTS = ("full", "k8", "k24", "distance_only", "feature_only", "mean_only",
            "max_only", "center_only", "random")


def fixed_random_indices(n: int, k: int = 24, seed: int = 42) -> np.ndarray:
    """각 행에서 self를 제외한 균일 무작위 점을 중복 없이 고른다.

    호출 순서와 epoch에 영향받지 않는다. 정렬은 거리 계산 후 수행한다.
    """
    k = min(k, max(n - 1, 0))
    if not k:
        return np.empty((n, 0), dtype=np.int64)
    rng = np.random.default_rng(seed)
    values = rng.integers(0, n - 1, size=(n, k), dtype=np.int64)
    # k=24, n>=2048에서는 대부분 첫 추출만으로 끝난다.
    for column in range(1, k):
        duplicate = (values[:, column, None] == values[:, :column]).any(axis=1)
        while duplicate.any():
            values[duplicate, column] = rng.integers(0, n - 1, size=int(duplicate.sum()))
            duplicate = (values[:, column, None] == values[:, :column]).any(axis=1)
    rows = np.arange(n, dtype=np.int64)[:, None]
    return values + (values >= rows)


class LocalFieldAblation(nn.Module):
    """forward(xyz[B,N,3], features[B,N,F], neighbors=None) -> [B,N,F].

    neighbors는 (indices, distances)이며 거리순 [B,N,min(24,N-1)] tensor다.
    distances는 mean 중심 / RMS 반경으로 정규화한 좌표에서 계산해야 한다.
    random variant에 cache를 전달할 때는 무작위 이웃 cache여야 한다.
    """
    def __init__(self, feature_dim=448, variant="full", projected_dim=32,
                 hidden_dim=64, chunk_size=128, seed=42, eps=1e-6):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"지원하지 않는 local variant: {variant}")
        if any(not isinstance(v, int) or isinstance(v, bool) or v <= 0
               for v in (feature_dim, projected_dim, hidden_dim, chunk_size)):
            raise ValueError("feature/projected/hidden/chunk 크기는 양의 정수여야 합니다.")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps는 양수여야 합니다.")
        self.feature_dim, self.projected_dim, self.hidden_dim = feature_dim, projected_dim, hidden_dim
        self.variant, self.chunk_size, self.seed, self.eps = variant, chunk_size, seed, eps
        self.neighbors = (8, 24)
        self.descriptor_dim = projected_dim * 5 + 6
        self.point_projection = nn.Sequential(nn.LayerNorm(feature_dim, elementwise_affine=False),
                                              nn.Linear(feature_dim, projected_dim), nn.GELU())
        self.head = nn.Sequential(nn.LayerNorm(self.descriptor_dim),
                                  nn.Linear(self.descriptor_dim, hidden_dim), nn.GELU(),
                                  nn.Linear(hidden_dim, feature_dim))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @torch.no_grad()
    def normalize_xyz(self, xyz):
        points = xyz.detach().float()
        centered = points - points.mean(dim=1, keepdim=True)
        radius = centered.square().sum(dim=-1).mean(dim=1, keepdim=True).sqrt().unsqueeze(-1)
        return centered / radius.clamp_min(self.eps)

    @torch.no_grad()
    def _nearest(self, normalized, start, stop):
        n = normalized.shape[1]
        k = min(24, n - 1)
        if not k:
            shape = (normalized.shape[0], stop - start, 0)
            return (torch.empty(shape, dtype=torch.long, device=normalized.device),
                    normalized.new_empty(shape))
        distance = torch.cdist(normalized[:, start:stop], normalized, p=2,
                               compute_mode="donot_use_mm_for_euclid_dist")
        row = torch.arange(stop - start, device=normalized.device)
        column = torch.arange(start, stop, device=normalized.device)
        distance[:, row, column] = float("inf")
        distances, indices = distance.topk(k, dim=-1, largest=False, sorted=True)
        return indices, distances

    @torch.no_grad()
    def _random(self, normalized):
        batch, n, _ = normalized.shape
        indices = torch.as_tensor(fixed_random_indices(n, 24, self.seed), device=normalized.device)
        indices = indices.unsqueeze(0).expand(batch, -1, -1)
        if not indices.shape[-1]:
            return indices, normalized.new_empty(indices.shape)
        offset = (torch.arange(batch, device=normalized.device) * n).view(batch, 1, 1)
        neighbor = normalized.reshape(batch*n, 3)[indices + offset]
        distances = (neighbor - normalized.unsqueeze(2)).square().sum(-1).sqrt()
        distances, order = distances.sort(dim=-1, stable=True)
        return indices.gather(-1, order), distances

    def _descriptor(self, center, difference, distances, n):
        """테스트·분석용으로 분리한 순수 descriptor 구성 연산."""
        blocks = [center]
        for requested in self.neighbors:
            k = min(requested, n - 1)
            active = self.variant not in {"center_only", "k24" if requested == 8 else "k8"}
            mean_active = active and self.variant not in {"distance_only", "max_only"}
            max_active = active and self.variant not in {"distance_only", "mean_only"}
            distance_active = active and self.variant != "feature_only"
            zero = torch.zeros_like(center)
            if k:
                selected = difference[:, :, :k]
                mean = selected.mean(dim=2) if mean_active else zero
                maximum = selected.max(dim=2).values if max_active else zero
                local = distances[:, :, :k]
                radial = (torch.stack((local.mean(dim=-1), local.square().mean(dim=-1).sqrt(),
                                       local[:, :, -1]), dim=-1) if distance_active
                          else center.new_zeros(*center.shape[:2], 3))
            else:
                mean, maximum = zero, zero
                radial = center.new_zeros(*center.shape[:2], 3)
            blocks.extend((mean, maximum, radial.to(center.dtype)))
        return torch.cat(blocks, dim=-1)

    def forward(self, xyz, features, neighbors=None):
        if xyz.ndim != 3 or xyz.shape[-1] != 3 or xyz.shape[1] < 1:
            raise ValueError("xyz는 비어 있지 않은 [B,N,3] tensor여야 합니다.")
        if features.shape != (*xyz.shape[:2], self.feature_dim):
            raise ValueError("feature의 batch/point/channel 크기가 맞지 않습니다.")
        if xyz.device != features.device or not torch.is_floating_point(features):
            raise ValueError("xyz와 feature는 같은 device에 있고 feature는 실수여야 합니다.")
        normalized = self.normalize_xyz(xyz) if neighbors is None else None
        projected = self.point_projection(features.float())
        batch, n, channels = projected.shape
        if neighbors is None and self.variant == "random":
            neighbors = self._random(normalized)
        if neighbors is not None:
            indices_all, distances_all = neighbors
            expected = (batch, n, min(24, n - 1))
            if indices_all.shape != expected or distances_all.shape != expected:
                raise ValueError(f"이웃 cache shape 불일치: 예상 {expected}")
            if indices_all.device != xyz.device or distances_all.device != xyz.device:
                raise ValueError("이웃 cache와 입력 device가 다릅니다.")
        flat = projected.reshape(batch*n, channels)
        offset = (torch.arange(batch, device=xyz.device) * n).view(batch, 1, 1)
        chunks = []
        for start in range(0, n, self.chunk_size):
            stop = min(start + self.chunk_size, n)
            indices, distances = (self._nearest(normalized, start, stop) if neighbors is None else
                                  (indices_all[:, start:stop].long(), distances_all[:, start:stop].float()))
            center = projected[:, start:stop]
            gathered = flat[(indices + offset).reshape(-1)].reshape(batch, stop-start, -1, channels)
            difference = gathered - center.unsqueeze(2)
            descriptor = self._descriptor(center, difference, distances, n)
            chunks.append(self.head(descriptor).to(features.dtype))
        return features + torch.cat(chunks, dim=1)

    def configuration(self):
        return {
            "method": "local_field_ablation", "variant": self.variant,
            "feature_dim": self.feature_dim, "projected_dim": self.projected_dim,
            "hidden_dim": self.hidden_dim, "chunk_size": self.chunk_size,
            "seed": self.seed, "eps": self.eps, "neighbors": [8, 24],
            "descriptor_dim": self.descriptor_dim,
            "trainable_parameters": sum(p.numel() for p in self.parameters()),
            "descriptor_order": ["center", "k8_difference_mean", "k8_difference_max", "k8_distance_mean_rms_max",
                                 "k24_difference_mean", "k24_difference_max", "k24_distance_mean_rms_max"],
            "ablation_policy": "모든 variant의 descriptor 폭·총 parameter 수 동일; 제거 block은 0으로 대체",
            "distance_only": "중심 feature와 거리만 유지, 이웃 feature 차이 제거",
            "feature_only": "중심 feature와 이웃 feature 차이만 유지, 거리 요약 제거",
            "mean_max_policy": "mean_only/max_only는 해당 feature 차이 요약만 유지하며 거리 요약은 유지",
            "center_only": "이웃 정보 없는 같은 폭의 점별 residual 대조군",
            "coordinate_normalization": "mean center + isotropic RMS radius",
            "random_policy": "self 제외 중복 없는 무작위 24점 고정 후 거리순 정렬; 앞 8점도 사용",
            "initialization": "최종 residual Linear weight/bias 0; 처음에는 입력과 정확히 동일",
            "tie_caveat": "같은 거리 cutoff 동률에서 이웃 선택은 구현·점 순서에 의존할 수 있음",
        }
