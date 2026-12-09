"""공간 attention의 baseline 일치·checkpoint 독립·pooling·padding을 CPU에서 확인한다."""
import ast
from contextlib import nullcontext
import math
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

try:
    from .spatial_attention import build_spatial_model, normalize_xyz, voxel_pool_tokens
except ImportError:
    from spatial_attention import build_spatial_model, normalize_xyz, voxel_pool_tokens


class MockVision(nn.Module):
    out_dim = 6
    normalize = staticmethod(normalize_xyz)

    def __init__(self, ckpt=None):
        super().__init__()
        self.proj = nn.Linear(3, self.out_dim)

    def forward(self, xyz):
        return self.proj(xyz)


class MockText(nn.Module):
    width, embed_dim = 8, 4

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(256, self.width)
        self.pooled = nn.Linear(self.width, self.embed_dim)
        self.padding_offset = 0.0

    def forward(self, texts, device):
        ids = torch.tensor([[ord(c) % 256 for c in text[:3]] + [0] * max(0, 3 - len(text))
                            for text in texts], dtype=torch.long, device=device)
        pad = ids == 0
        tokens = self.embedding(ids)
        pooled = self.pooled(tokens[:, 0])
        tokens = tokens + pad.unsqueeze(-1) * self.padding_offset
        return pooled, tokens, pad


def original_cpu_model():
    """원본 decoder 코드를 읽고 CUDA autocast만 제거해 CPU reference로 사용한다."""
    path = Path(__file__).resolve().parents[1] / "espresso/espresso/model.py"
    tree = ast.parse(path.read_text())
    names = {"FourierPE", "ResidualMLP", "DecoderLayer", "Espresso3D"}
    definitions = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]

    class CPUContext(ast.NodeTransformer):
        def visit_Call(self, node):
            node = self.generic_visit(node)
            if (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "torch" and node.func.attr == "autocast"):
                return ast.copy_location(ast.Call(func=ast.Name(id="nullcontext", ctx=ast.Load()), args=[], keywords=[]), node)
            return node

    subset = ast.fix_missing_locations(CPUContext().visit(ast.Module(body=definitions, type_ignores=[])))
    namespace = dict(torch=torch, nn=nn, F=F, math=math, nullcontext=nullcontext, PartFieldEncoder=MockVision)
    exec(compile(subset, str(path), "exec"), namespace)
    torch.manual_seed(37)
    base = namespace["Espresso3D"](dim=8, n_layers=2, heads=2, text_encoder=MockText()).eval()
    base.vision.requires_grad_(False)
    base.text.requires_grad_(False)
    return base


def sample():
    torch.manual_seed(19)
    return torch.randn(2, 16, 3), ["a", "long", "query", "b"], torch.tensor([0, 0, 1, 1])


@pytest.mark.parametrize("kind", ["full", "fine_coarse"])
def test_initial_equal_to_actual_original_decoder_with_multiple_queries(kind):
    base = original_cpu_model()
    xyz, texts, index = sample()
    candidate = build_spatial_model(base, kind).eval()
    with torch.no_grad():
        expected = base(xyz, texts, obj_index=index)
        actual = candidate(xyz, texts, obj_index=index)
        cached = base.vision(xyz)
        from_cached = candidate(xyz, texts, obj_index=index, point_feat=cached)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(from_cached, expected, atol=0, rtol=0)


def test_voxel_means_empty_mask_and_gradient():
    xyz = torch.tensor([[[-0.8, -0.8, -0.8], [-0.7, -0.7, -0.7], [0.8, 0.8, 0.8]]])
    features = torch.tensor([[[1.], [3.], [9.]]], requires_grad=True)
    keys, values, empty, counts = voxel_pool_tokens(xyz, features, grid_sizes=(2,))
    assert keys.shape == values.shape == (1, 8, 1)
    assert empty.sum().item() == 6
    assert counts[0, 0].item() == 2 and counts[0, 7].item() == 1
    torch.testing.assert_close(keys[0, [0, 7], 0], torch.tensor([2., 9.]))
    keys.sum().backward()
    torch.testing.assert_close(features.grad.flatten(), torch.tensor([0.5, 0.5, 1.0]))


def test_encoder_sharing_decoder_independence_and_checkpoint_names():
    base = original_cpu_model()
    xyz, texts, index = sample()
    baseline = {key: value.clone() for key, value in base.state_dict().items()}
    candidate = build_spatial_model(base, "fine_coarse").train()
    assert candidate.vision is base.vision and candidate.text is base.text
    assert not candidate.vision.training and not candidate.text.training
    base_params = dict(base.named_parameters())
    for name, parameter in candidate.named_parameters():
        if name.startswith(("vision.", "text.")):
            assert parameter is base_params[name] and not parameter.requires_grad
        elif name in base_params:
            assert parameter.data_ptr() != base_params[name].data_ptr()
    decoder = candidate.decoder_state_dict()
    base_keys = {key for key in baseline if not key.startswith(("vision.", "text."))}
    assert set(decoder) - base_keys == {"layers.0.coarse_gate", "layers.1.coarse_gate"}
    for key in base_keys:
        torch.testing.assert_close(decoder[key], baseline[key], atol=0, rtol=0)
    optimizer = torch.optim.Adam(candidate.trainable_parameters()[0], lr=0.01)
    prediction = candidate(xyz, texts, obj_index=index)
    prediction.square().mean().backward()
    gate_gradients = [layer.coarse_gate.grad for layer in candidate.layers]
    assert all(gradient is not None and torch.isfinite(gradient) for gradient in gate_gradients)
    assert any(gradient.abs().item() > 0 for gradient in gate_gradients)
    optimizer.step()
    for key, value in base.state_dict().items():
        torch.testing.assert_close(value, baseline[key], atol=0, rtol=0)
    reloaded = build_spatial_model(base, "fine_coarse").eval()
    reloaded.load_decoder_state_dict(candidate.decoder_state_dict())
    torch.testing.assert_close(reloaded(xyz, texts, obj_index=index), candidate.eval()(xyz, texts, obj_index=index))


@pytest.mark.parametrize("kind", ["coarse_only", "fine_coarse"])
def test_empty_voxels_query_padding_and_permutation(kind):
    base = original_cpu_model()
    xyz, texts, index = sample()
    candidate = build_spatial_model(base, kind).eval()
    if kind == "fine_coarse":
        for layer in candidate.layers:
            layer.coarse_gate.data.fill_(0.5)
    expected = candidate(xyz, texts, obj_index=index)
    assert torch.isfinite(expected).all()
    # 패딩된 query token만 바꾸어도 유효한 pooled query의 결과는 바뀌면 안 된다.
    base.text.padding_offset = 100.0
    padded = candidate(xyz, texts, obj_index=index)
    torch.testing.assert_close(padded, expected, atol=2e-5, rtol=2e-5)
    base.text.padding_offset = 0.0
    permutation = torch.tensor([15, 0, 7, 3, 11, 2, 6, 4, 10, 5, 8, 14, 9, 1, 13, 12])
    permuted = candidate(xyz[:, permutation], texts, obj_index=index)
    torch.testing.assert_close(permuted, expected[:, permutation], atol=2e-5, rtol=2e-5)


def test_cpu_bfloat16_and_coarse_only_is_a_distinct_candidate():
    base = original_cpu_model()
    xyz, texts, index = sample()
    fine = build_spatial_model(base, "fine_coarse").eval()
    coarse = build_spatial_model(base, "coarse_only").eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = base(xyz, texts, obj_index=index)
        actual = fine(xyz, texts, obj_index=index)
        alternative = coarse(xyz, texts, obj_index=index)
    assert torch.isfinite(actual).all() and torch.isfinite(alternative).all()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert not torch.allclose(alternative, expected)


def test_invalid_query_layout_and_unfrozen_encoder_are_rejected():
    base = original_cpu_model()
    candidate = build_spatial_model(base, "fine_coarse")
    xyz, texts, index = sample()
    with pytest.raises(ValueError, match="연속"):
        candidate(xyz, texts, obj_index=torch.tensor([0, 1, 0, 1]))
    base.text.requires_grad_(True)
    with pytest.raises(ValueError, match="먼저"):
        build_spatial_model(base, "coarse_only")


def test_external_trainable_feature_adapter_receives_gradient():
    base = original_cpu_model()
    candidate = build_spatial_model(base, "fine_coarse")
    xyz, texts, index = sample()
    local = nn.Linear(6, 6)
    frozen_features = base.vision(xyz).detach()
    trained_features = local(frozen_features)
    candidate(xyz, texts, obj_index=index, point_feat=trained_features).square().mean().backward()
    assert local.weight.grad is not None
    assert torch.isfinite(local.weight.grad).all() and local.weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in base.vision.parameters())
    assert all(parameter.grad is None for parameter in base.text.parameters())
