from types import SimpleNamespace

import torch
from torch import nn

from causalq.losses.causal_query_effect import causal_query_effect_loss
from causalq.runtime import scs_cqe


def test_sampled_cqe_expectation_matches_existing_dense_loss():
    torch.manual_seed(4)
    labels = torch.tensor([[[0, 1], [255, 1]], [[1, 2], [2, 2]]])
    styled = torch.randn(2, 19, 2, 2)
    reference = torch.randn_like(styled)
    sampled = {}
    for draw in range(64):
        cls, active, weight = scs_cqe.sample_anchor_class(labels, draw)
        reduced = labels[active].masked_fill(labels[active].ne(255), 0)
        sampled[cls] = weight * causal_query_effect_loss(
            styled[active, cls:cls + 1], reference[active, cls:cls + 1], reduced,
        )
    assert sampled.keys() == {0, 1, 2}
    torch.testing.assert_close(torch.stack(list(sampled.values())).mean(),
                               causal_query_effect_loss(styled, reference, labels))
    assert scs_cqe.sample_anchor_class(torch.full_like(labels, 255), 0) is None


def test_anchor_cqe_trains_only_on_styled_counterfactual_with_unchanged_task_rng(monkeypatch):
    parameter = nn.Parameter(torch.tensor([1.0, 2.0]))
    model = SimpleNamespace(head=nn.Identity(),
                            backbone=SimpleNamespace(injector=SimpleNamespace(config=SimpleNamespace(
                                queries_per_class=2, selected_layers=(12, 24),
                            ))))
    calls = []

    def score(_model, images, *, patch_valid, value_transforms=None):
        calls.append((torch.is_grad_enabled(), model.head.training))
        torch.rand(1)
        memory = torch.arange(38, dtype=torch.float32).reshape(1, 38, 1)
        if value_transforms:
            memory = value_transforms[24](memory)
            assert torch.equal(memory[:, 2:], torch.arange(2, 38, dtype=torch.float32).reshape(1, 36, 1))
        scale = memory[:, :2].sum()
        first = images[:, :1] * parameter * scale
        return torch.cat((first, first.new_zeros(1, 18, 1, 2)), dim=1)

    monkeypatch.setattr(scs_cqe, "semantic_scores", score)
    original = torch.ones(1, 3, 1, 2)
    styled = original.clone()
    styled[..., 0] *= 2
    rng = torch.random.get_rng_state().clone()
    loss = scs_cqe.anchor_cqe_backward(model, original, styled,
                                      torch.zeros(1, 1, 2, dtype=torch.int64), weight=1, draw=1)
    assert loss.item() > 0 and parameter.grad.norm() > 0
    assert calls == [(False, False), (False, False), (True, False), (True, False)]
    assert model.head.training and torch.equal(torch.random.get_rng_state(), rng)
