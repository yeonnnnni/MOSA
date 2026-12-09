"""PartField 점 feature에 국소 이웃 정보를 더하는 작은 residual adapter.

xyz는 중심 이동과 등방 RMS scale로 정규화하며 방향 좌표는 head에 넣지 않는다.
거리 descriptor만의 회전 민감도를 줄이지만, PartField feature 자체와 이웃 선택
오차가 남으므로 전체 모델의 회전 equivariance를 보장하지 않는다. GPU 선택은 호출자 책임이다.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class LocalFieldAdapter(nn.Module):
    """``forward(xyz[B,N,3], point_feat[B,N,F]) -> adapted_feature[B,N,F]``.

    kind='knn': projected feature 차이의 mean/max와 k=8/24의 거리 요약을 사용.
    kind='radial': projected center feature와 거리 요약만 쓰는 저비용 대조군.
    마지막 Linear를 0으로 초기화하므로 처음에는 입력 feature와 정확히 같다.

    cdist와 neighbor gather를 point chunk별로 수행한다. 이웃 index/거리는 no-grad며,
    작은 projected feature만 모은다. 같은 거리에서 k번째 이웃의 순위가 동률이면
    topk의 선택 순서에 따라 결과가 달라질 수 있다.
    """

    def __init__(self, feature_dim=448, kind="knn", projected_dim=32, hidden_dim=64,
                 neighbors=(8, 24), chunk_size=128, eps=1e-6):
        super().__init__()
        if kind not in {"knn", "radial"}:
            raise ValueError("kind는 'knn' 또는 'radial'이어야 합니다.")
        if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0
               for value in (feature_dim, projected_dim, hidden_dim, chunk_size)):
            raise ValueError("feature/projected/hidden/chunk 크기는 양의 정수여야 합니다.")
        if not neighbors or any(not isinstance(k, int) or isinstance(k, bool) or k < 1 for k in neighbors):
            raise ValueError("이웃 수는 양의 정수여야 합니다.")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps는 양수여야 합니다.")
        self.feature_dim, self.projected_dim, self.hidden_dim = feature_dim, projected_dim, hidden_dim
        self.kind, self.neighbors, self.chunk_size, self.eps = kind, tuple(neighbors), chunk_size, eps
        # 다음 Linear가 affine 변환을 담당한다. 동결 feature에서는 큰 LN gradient를 만들지 않는다.
        self.point_projection = nn.Sequential(nn.LayerNorm(feature_dim, elementwise_affine=False),
                                               nn.Linear(feature_dim, projected_dim), nn.GELU())
        feature_summaries = (2 * len(self.neighbors)) if kind == "knn" else 0
        self.descriptor_dim = projected_dim * (1 + feature_summaries) + 3 * len(self.neighbors)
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
    def _neighbors(self, normalized, start, stop):
        n = normalized.shape[1]
        k = min(max(self.neighbors), n - 1)
        if k == 0:
            shape = (normalized.shape[0], stop - start, 0)
            return normalized.new_empty(shape), torch.empty(shape, dtype=torch.long, device=normalized.device)
        # 3차원 거리를 직접 계산하며 거대한 [B,N,N,3] tensor는 만들지 않는다.
        distance = torch.cdist(normalized[:, start:stop], normalized, p=2,
                               compute_mode="donot_use_mm_for_euclid_dist")
        row = torch.arange(stop - start, device=normalized.device)
        column = torch.arange(start, stop, device=normalized.device)
        distance[:, row, column] = float("inf")
        return distance.topk(k, dim=-1, largest=False, sorted=True)

    def forward(self, xyz, point_feat):
        if xyz.ndim != 3 or xyz.shape[-1] != 3 or xyz.shape[1] < 1:
            raise ValueError("xyz는 비어 있지 않은 [B,N,3] tensor여야 합니다.")
        if point_feat.shape != (*xyz.shape[:2], self.feature_dim):
            raise ValueError("point_feat의 batch/point/feature 크기가 맞지 않습니다.")
        if xyz.device != point_feat.device or not torch.is_floating_point(point_feat):
            raise ValueError("xyz와 point_feat는 같은 device에 있고 feature는 실수여야 합니다.")
        normalized = self.normalize_xyz(xyz)
        projected = self.point_projection(point_feat.float())
        batch, n, channels = projected.shape
        flat = projected.reshape(batch * n, channels)
        offsets = (torch.arange(batch, device=xyz.device) * n).view(batch, 1, 1)
        chunks = []
        for start in range(0, n, self.chunk_size):
            stop = min(start + self.chunk_size, n)
            distances, indices = self._neighbors(normalized, start, stop)
            center = projected[:, start:stop]
            descriptor = [center]
            if self.kind == "knn" and indices.shape[-1]:
                gathered = flat[(indices + offsets).reshape(-1)].reshape(batch, stop - start, -1, channels)
                difference = gathered - center.unsqueeze(2)
            for requested in self.neighbors:
                k = min(requested, n - 1)
                if self.kind == "knn":
                    if k:
                        selected = difference[:, :, :k]
                        descriptor.extend((selected.mean(dim=2), selected.max(dim=2).values))
                    else:
                        descriptor.extend((torch.zeros_like(center), torch.zeros_like(center)))
                if k:
                    local = distances[:, :, :k]
                    radial = torch.stack((local.mean(dim=-1), local.square().mean(dim=-1).sqrt(), local[:, :, -1]), dim=-1)
                else:
                    radial = center.new_zeros(batch, stop - start, 3)
                descriptor.append(radial.to(dtype=center.dtype))
            residual = self.head(torch.cat(descriptor, dim=-1))
            chunks.append(residual.to(dtype=point_feat.dtype))
        return point_feat + torch.cat(chunks, dim=1)

    def configuration(self):
        return {
            "method": "local_field_adapter", "kind": self.kind, "feature_dim": self.feature_dim,
            "projected_dim": self.projected_dim, "hidden_dim": self.hidden_dim,
            "neighbors": list(self.neighbors), "chunk_size": self.chunk_size,
            "trainable_parameters": sum(p.numel() for p in self.parameters()),
            "coordinate_normalization": "mean center + isotropic RMS radius",
            "geometry": "이웃 거리 mean/RMS/max만 사용; 방향 좌표 없음",
            "rotation_caveat": "거리 descriptor는 회전에 불변이나 PartField feature를 포함한 전체 모델의 equivariance는 보장하지 않음",
            "permutation_caveat": "거리 cutoff 동률이 없을 때 point permutation에 대응; 동률 topk 선택은 순서에 의존할 수 있음",
            "initialization": "최종 residual Linear의 weight와 bias를 0으로 초기화",
            "memory_policy": "전체 N×N 행렬을 유지하지 않고 chunk×N 거리와 projected feature만 gather",
        }

    def temporary_workspace_estimate(self, batch_size=32, n_points=2048):
        """float32 기준 주요 임시 tensor 크기 추정. CUDA peak 측정값은 아니다.

        base 모델·입출력·autograd 저장 tensor·allocator overhead는 별도다.
        """
        width = min(self.chunk_size, n_points)
        k = min(max(self.neighbors), max(n_points - 1, 0))
        distance = batch_size * width * n_points * 4
        topk = batch_size * width * k * (4 + 8)
        neighbor = batch_size * width * k * self.projected_dim * 4 if self.kind == "knn" else 0
        descriptor = batch_size * width * self.descriptor_dim * 4
        return {"distance_bytes": distance, "topk_bytes": topk,
                "neighbor_and_difference_bytes": 2 * neighbor, "descriptor_bytes": descriptor,
                "major_temporary_bytes": distance + topk + 2 * neighbor + descriptor}
