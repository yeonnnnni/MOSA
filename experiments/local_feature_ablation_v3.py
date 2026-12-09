"""기존 실행을 보존하면서 중심·거리 통계·이웃 특징 표현을 추가 비교한다.

모든 조건은 기존 full adapter의 166차원 descriptor와 parameter 구조를 유지한다.
기존 부모 모듈과 이웃 cache 구현은 수정하지 않는다.
"""
from __future__ import annotations

from experiments.local_field_ablation import LocalFieldAblation


FEATURE_VARIANTS = ("no_center", "distance_mean", "distance_rms", "distance_max",
                    "absolute_neighbor")

HYPOTHESES = {
    "no_center": "이웃 feature 차이·거리 외에 중심 feature를 별도 연결할 필요가 있는가?",
    "distance_mean": "전체 거리 요약 대신 평균 거리 하나만으로 충분한가?",
    "distance_rms": "전체 거리 요약 대신 RMS 거리 하나만으로 충분한가?",
    "distance_max": "전체 거리 요약 대신 최장 거리 하나만으로 충분한가?",
    "absolute_neighbor": "중심 대비 feature 차이보다 이웃의 절대 feature 요약이 유용한가?",
}


class LocalFeatureAblation(LocalFieldAblation):
    """부모와 같은 생성자·forward·state_dict 구조를 쓰는 추가 ablation.

    distances_* 조건도 중심 feature와 이웃 feature 차이 mean/max는 유지한다.
    no_center는 중심 feature의 명시적 연결만 제거한다. feature 차이를 계산할 때
    중심 feature를 빼는 연산과 원래 feature의 residual 연결은 유지된다.
    """
    def __init__(self, feature_dim=448, variant="no_center", projected_dim=32,
                 hidden_dim=64, chunk_size=128, seed=42, eps=1e-6):
        if variant not in FEATURE_VARIANTS:
            raise ValueError(f"지원하지 않는 추가 feature variant: {variant}")
        super().__init__(feature_dim=feature_dim, variant="full", projected_dim=projected_dim,
                         hidden_dim=hidden_dim, chunk_size=chunk_size, seed=seed, eps=eps)
        self.variant = variant

    def _descriptor(self, center, difference, distances, n):
        if self.variant == "absolute_neighbor":
            # 부모가 계산한 projected_neighbor - projected_center에서 이웃 값을 복원한다.
            # 중심 feature는 descriptor 앞부분에도 기존과 같이 유지한다.
            difference = difference + center.unsqueeze(2)
        descriptor = super()._descriptor(center, difference, distances, n)
        if self.variant == "absolute_neighbor":
            return descriptor
        mask = descriptor.new_ones(self.descriptor_dim)
        if self.variant == "no_center":
            mask[:self.projected_dim] = 0
        else:
            selected = {"distance_mean": 0, "distance_rms": 1, "distance_max": 2}[self.variant]
            offset = self.projected_dim
            for _ in self.neighbors:
                radial_start = offset + 2*self.projected_dim
                mask[radial_start:radial_start+3] = 0
                mask[radial_start+selected] = 1
                offset = radial_start + 3
        return descriptor * mask

    def configuration(self):
        config = super().configuration()
        if self.variant == "absolute_neighbor":
            config["descriptor_order"] = [
                "center", "k8_neighbor_mean", "k8_neighbor_max", "k8_distance_mean_rms_max",
                "k24_neighbor_mean", "k24_neighbor_max", "k24_distance_mean_rms_max"]
        config.update(
            method="local_feature_ablation_v3", base_variant="full", variant=self.variant,
            hypothesis=HYPOTHESES[self.variant],
            neighbor_policy="기존 8/24 nearest 이웃과 cache를 그대로 재사용",
            no_center_policy="중심 descriptor block만 0; 차이 계산의 중심과 원본 residual 연결은 유지",
            distance_policy="feature 차이 mean/max는 유지하고 거리 mean/RMS/max 중 하나만 남김",
            absolute_neighbor_policy="feature 차이에 중심 projection을 더한 이웃 feature의 mean/max",
            capacity_caveat="총 parameter 수 동일; 0 block과 LayerNorm 영향으로 유효 표현력까지 같지는 않음",
        )
        return config
