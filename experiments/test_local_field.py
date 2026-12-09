"""LocalFieldAdapter의 identity 초기화·순열 대응·gradient를 CPU에서 확인한다."""
import pytest
import torch

from experiments.local_field import LocalFieldAdapter


def inputs(n=61, feature_dim=448):
    generator = torch.Generator().manual_seed(63)
    return (torch.randn(2, n, 3, generator=generator),
            torch.randn(2, n, feature_dim, generator=generator))


@pytest.mark.parametrize("kind", ["knn", "radial"])
def test_initial_identity_and_finite_gradients(kind):
    xyz, feature = inputs()
    xyz.requires_grad_()
    feature.requires_grad_()
    model = LocalFieldAdapter(kind=kind, chunk_size=19)
    output = model(xyz, feature)
    torch.testing.assert_close(output, feature, atol=0, rtol=0)
    output.square().mean().backward()
    assert torch.isfinite(feature.grad).all()
    assert xyz.grad is None  # 이웃 구성은 no-grad 계약이다.
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.head[-1].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("kind", ["knn", "radial"])
def test_nonzero_adapter_permutation_and_chunk_equivalence(kind):
    xyz, feature = inputs()
    model = LocalFieldAdapter(kind=kind, projected_dim=48, chunk_size=17)
    torch.nn.init.normal_(model.head[-1].weight, std=.02)
    torch.nn.init.normal_(model.head[-1].bias, std=.02)
    permutation = torch.randperm(xyz.shape[1], generator=torch.Generator().manual_seed(19))
    reference = model(xyz, feature)
    permuted = model(xyz[:, permutation], feature[:, permutation])
    torch.testing.assert_close(permuted, reference[:, permutation], atol=2e-6, rtol=2e-6)
    large_chunk = LocalFieldAdapter(kind=kind, projected_dim=48, chunk_size=256)
    large_chunk.load_state_dict(model.state_dict())
    torch.testing.assert_close(large_chunk(xyz, feature), reference, atol=2e-6, rtol=2e-6)


def test_distance_geometry_translation_scale_rotation_with_fixed_features():
    xyz, feature = inputs(n=83)
    model = LocalFieldAdapter(kind="knn", chunk_size=32)
    torch.nn.init.normal_(model.head[-1].weight, std=.02)
    rotation, _ = torch.linalg.qr(torch.tensor([[.2, .8, .3], [.7, -.1, .5], [.4, .5, -.9]]))
    moved = (xyz @ rotation) * 4.7 + torch.tensor([10., -4., 2.])
    torch.testing.assert_close(model(moved, feature), model(xyz, feature), atol=3e-6, rtol=3e-6)


@pytest.mark.parametrize("n", [1, 2, 8])
def test_fewer_points_than_requested_neighbors_are_finite(n):
    xyz, feature = inputs(n=n)
    xyz.zero_()
    model = LocalFieldAdapter(chunk_size=3)
    torch.nn.init.normal_(model.head[-1].weight, std=.01)
    output = model(xyz, feature)
    assert output.shape == feature.shape and torch.isfinite(output).all()
    output.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
