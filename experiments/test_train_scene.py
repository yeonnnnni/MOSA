"""실제 모델·GPU 없이 anchor gradient와 학습 분리 조건을 검사한다."""
import json

import numpy as np
import pytest
import torch
from torch import nn

try:
    from .train_scene import target_anchor_loss, train_one
except ImportError:
    from train_scene import target_anchor_loss, train_one


def test_anchor_has_no_teacher_or_non_target_gradient_and_weights_samples_equally():
    prediction = torch.tensor([[0.9, 0.9, 0.8], [0.5, 0.5, 0.9]], requires_grad=True)
    teacher = torch.zeros_like(prediction, requires_grad=True)
    mask = torch.tensor([[True, False, False], [True, True, False]])
    loss = target_anchor_loss(prediction, teacher, mask)
    assert loss.item() == pytest.approx(0.7)
    loss.backward()
    assert teacher.grad is None
    torch.testing.assert_close(prediction.grad, torch.tensor([[0.5, 0, 0], [0.25, 0.25, 0]]))
    with pytest.raises(ValueError, match="at least one target"):
        target_anchor_loss(prediction, teacher, torch.zeros_like(mask))


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.text = nn.Linear(1, 1)
        self.vision = nn.Linear(1, 1)
        self.decoder = nn.Linear(1, 1)

    def forward(self, xyz, texts, point_feat=None):
        assert not self.text.training and not self.vision.training
        return self.decoder(point_feat).squeeze(-1)


def _cache():
    features = torch.tensor([[[2.0], [-1], [-2], [-2]], [[1.5], [-1], [-2], [-2]]])
    return {"xyz": torch.zeros(2, 4, 3), "features": features,
            "gt": torch.tensor([[1., 0, 0, 0], [1., 0, 0, 0]]),
            "target_mask": torch.tensor([[True, True, False, False]] * 2),
            "teacher": torch.tensor([[0.8, 0.2, 1.0, 1.0]] * 2, requires_grad=True),
            "texts": ["a", "b"],
            "items": [{"scene_id": name, "n_objects": 2, "layout": "apart",
                       "object_index": np.array([0, 0, 1, 1])} for name in ("a", "b")]}


def test_training_resets_initial_state_and_saves_decoder_only(tmp_path):
    torch.manual_seed(4)
    model = TinyModel()
    init = {name: value.clone() for name, value in model.state_dict().items() if name.startswith("decoder.")}
    encoders_before = {name: value.clone() for name, value in model.state_dict().items() if not name.startswith("decoder.")}
    cache = _cache()
    first = train_one(model, cache, cache, init, tmp_path / "first", steps=3,
                      batch_size=2, lr=0.05, lambda_anchor=1, seed=2, eval_every=2)
    best1 = torch.load(first["best_checkpoint"], weights_only=True)
    second = train_one(model, cache, cache, init, tmp_path / "second", steps=3,
                       batch_size=2, lr=0.05, lambda_anchor=1, seed=2, eval_every=2)
    best2 = torch.load(second["best_checkpoint"], weights_only=True)
    assert first["best_step"] in (2, 3)
    assert first["best_step"] == second["best_step"]
    assert cache["teacher"].grad is None
    assert all(name.startswith("decoder.") for name in best1["model"])
    for name in best1["model"]:
        torch.testing.assert_close(best1["model"][name], best2["model"][name], rtol=0, atol=0)
        torch.testing.assert_close(model.state_dict()[name], best2["model"][name], rtol=0, atol=0)
    for name, value in encoders_before.items():
        torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
    assert not model.training
    logs = [json.loads(line) for line in (tmp_path / "first" / "history.jsonl").read_text().splitlines()]
    assert len(logs) == 3
    assert "val" not in logs[0]
    assert logs[1]["val"]["scene_aiou_n_valid"] == 2
    args = json.loads((tmp_path / "first" / "args.json").read_text())
    assert args["lambda_anchor"] == 1
