"""Residual의 무변경 초기화, baseline 동결, 명시적 경로 계약을 CPU에서 검사한다."""
import torch
from torch import nn

try:
    from .residual_adapter import SceneResidualAdapter, normalize_xyz
except ImportError:
    from residual_adapter import SceneResidualAdapter, normalize_xyz


class MockVision(nn.Module):
    out_dim = 6

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(3, self.out_dim)
        self.calls = 0

    def forward(self, xyz):
        self.calls += 1
        return self.layer(xyz)


class MockText(nn.Module):
    embed_dim = 4

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(1, self.embed_dim)
        self.dropout = nn.Dropout(0.8)

    def forward(self, texts, device):
        lengths = torch.tensor([[len(t)] for t in texts], dtype=torch.float32, device=device)
        pooled = self.dropout(self.layer(lengths))
        return pooled, pooled[:, None], torch.zeros((len(texts), 1), dtype=torch.bool, device=device)


class MockBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = MockVision()
        self.text = MockText()
        self.decoder = nn.Linear(6, 1)

    def forward(self, xyz, texts, point_feat=None, obj_index=None):
        features = self.vision(xyz) if point_feat is None else point_feat
        pooled, _, _ = self.text(texts, xyz.device)
        return self.decoder(features).squeeze(-1) + 0.1 * pooled.mean(-1, keepdim=True)


def inputs():
    torch.manual_seed(41)
    return torch.randn(2, 12, 3), ["first query", "second query"]


def test_initial_scene_output_matches_baseline_and_vision_is_not_duplicated():
    xyz, texts = inputs()
    base = MockBase().eval()
    expected = base(xyz, texts).detach()
    wrapper = SceneResidualAdapter(base, hidden_dim=8)
    assert wrapper.base is base
    before = base.vision.calls
    actual = wrapper(xyz, texts)
    assert base.vision.calls == before + 1
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    cached = base.vision(xyz).detach()
    before = base.vision.calls
    torch.testing.assert_close(wrapper(xyz, texts, point_feat=cached), expected, atol=0, rtol=0)
    assert base.vision.calls == before


def test_training_updates_only_adapter_and_single_route_remains_exact():
    xyz, texts = inputs()
    base = MockBase().eval()
    reference = base(xyz, texts).detach().clone()
    baseline_state = {key: value.detach().clone() for key, value in base.state_dict().items()}
    wrapper = SceneResidualAdapter(base, hidden_dim=8).train()
    assert not base.training and not base.text.training and not base.vision.training
    assert all(not p.requires_grad for p in base.parameters())
    optimizer = torch.optim.Adam(wrapper.adapter_parameters(), lr=0.01)
    for _ in range(3):
        optimizer.zero_grad()
        prediction = wrapper(xyz, texts)
        loss = (prediction - torch.full_like(prediction, 0.7)).square().mean()
        loss.backward()
        assert all(p.grad is None for p in base.parameters())
        optimizer.step()
    assert not torch.equal(wrapper(xyz, texts), reference)
    torch.testing.assert_close(wrapper.forward_single(xyz, texts), reference, atol=0, rtol=0)
    for key, value in base.state_dict().items():
        torch.testing.assert_close(value, baseline_state[key], atol=0, rtol=0)


def test_residual_bound_and_adapter_only_checkpoint():
    xyz, texts = inputs()
    base = MockBase().eval()
    wrapper = SceneResidualAdapter(base, hidden_dim=8, max_residual=2.0)
    with torch.no_grad():
        wrapper.adapter["head"][-1].bias.fill_(100)
    delta = wrapper(xyz, texts) - base(xyz, texts)
    assert float(delta.detach().abs().max()) <= 2.000001
    saved = wrapper.adapter_state_dict()
    assert not any(key.startswith("base.") for key in saved)
    second = SceneResidualAdapter(base, hidden_dim=8)
    second.load_adapter_state_dict(saved)
    torch.testing.assert_close(second(xyz, texts), wrapper(xyz, texts), atol=0, rtol=0)


def test_normalization_and_permutation_equivariance():
    xyz, texts = inputs()
    normalized = normalize_xyz(xyz)
    centers = (normalized.amin(1) + normalized.amax(1)) / 2
    torch.testing.assert_close(centers, torch.zeros_like(centers), atol=1e-6, rtol=0)
    torch.testing.assert_close((normalized.amax(1) - normalized.amin(1)).amax(-1), torch.full((2,), 1.8))
    base = MockBase().eval()
    wrapper = SceneResidualAdapter(base, hidden_dim=8)
    with torch.no_grad():
        wrapper.adapter["head"][-1].weight.normal_()
    permutation = torch.tensor([11, 4, 8, 1, 7, 2, 9, 0, 5, 3, 10, 6])
    original = wrapper(xyz, texts)
    permuted = wrapper(xyz[:, permutation], texts)
    torch.testing.assert_close(permuted, original[:, permutation], atol=1e-6, rtol=1e-5)
