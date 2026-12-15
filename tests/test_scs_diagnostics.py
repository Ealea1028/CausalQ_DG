import math
from types import SimpleNamespace

import pytest
import torch

from causalq.models.scs import SCSConfig, SCSInjector
from causalq.models.scs_terminal import TerminalCausalQ
from causalq.runtime import scs_diagnostics
from causalq.runtime.scs_diagnostics import (
    intervention_statistics, layer_statistics, memory_components, query_slot_cosine, remove_value_component,
    semantic_scores,
)
from tools import evaluate_scs_selected
from tools.evaluate_scs_selected import elementwise_mean


@pytest.mark.parametrize("terminal", [False, True])
def test_semantic_scores_forwards_observer_with_and_without_terminal_readout(terminal):
    patches = torch.randn(2, 4, 16)
    patch_map = patches.transpose(1, 2).reshape(2, 16, 2, 2)
    features = SimpleNamespace(patch_tokens=patches, patch_map=patch_map, intermediate_maps=(patch_map,) * 4)
    injector = SCSInjector(SCSConfig(16, 8, 3, 2, 2, (1,)))
    branch = TerminalCausalQ(16, 8, num_classes=3, num_heads=2) if terminal else None
    if branch is not None:
        torch.nn.init.constant_(branch.readout.alpha, 0.2)
    seen = []

    def backbone(views, *, observe, patch_valid, **intervention):
        if not terminal:
            injector(1, patches, observe=observe, patch_valid=patch_valid)
        return features, None

    def predict(inputs, meta, config):
        return torch.ones(2, 3, 32, 32)

    model = SimpleNamespace(backbone=backbone, terminal=branch,
                            head=SimpleNamespace(predict=predict), query_embed=torch.nn.Embedding(2, 2))
    views = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        expected = semantic_scores(model, views)
        observed = semantic_scores(model, views, observe=lambda layer, *_: seen.append(layer))
    torch.testing.assert_close(observed, expected)
    assert seen == [24 if terminal else 1]


def test_paired_memory_and_gt_responsibility_have_known_values():
    memory = torch.zeros(5, 38, 2)
    offsets = torch.arange(5, dtype=torch.float32)
    memory[:, 0] = offsets[:, None] * 3
    memory[:, 1] = -offsets[:, None]
    mass = torch.full((5, 1, 38), 1 / 38)
    auxiliary = torch.full((5, 1, 19, 2), 0.5)
    metrics = layer_statistics(memory, mass, auxiliary, torch.zeros(16, 16, dtype=torch.long))
    assert math.isclose(float(metrics["memory_anchor"][0, 0]), 2)
    assert math.isclose(float(metrics["memory_residual"][0, 0]), 8)
    torch.testing.assert_close(metrics["gt_conditional"][:, 0], torch.full((5, 2), 0.5, dtype=torch.double))
    assert metrics["gt_class_mass"][:, 1:].isnan().all()
    assert metrics["gt_slot_switch"][:, 0].eq(0).all()
    assert elementwise_mean([[1, None], [3, None]]) == [2, None]


def test_components_only_change_the_selected_values():
    original = torch.randn(5, 38, 3)
    anchor, residual = memory_components(original.unflatten(1, (19, 2)))
    torch.testing.assert_close(anchor + residual, original.unflatten(1, (19, 2)))
    cut = remove_value_component(original, 2, "anchor")
    torch.testing.assert_close(cut[:, 4:6], residual[:, 2])
    torch.testing.assert_close(cut[:, :4], original[:, :4], rtol=0, atol=0)
    torch.testing.assert_close(cut[:, 6:], original[:, 6:], rtol=0, atol=0)
    removed = remove_value_component(original, 2, "class")
    assert removed[:, 4:6].count_nonzero() == 0
    torch.testing.assert_close(removed[:, :4], original[:, :4], rtol=0, atol=0)
    torch.testing.assert_close(removed[:, 6:], original[:, 6:], rtol=0, atol=0)


def test_zeroing_every_value_matches_bypassing_the_write():
    model = SCSInjector(SCSConfig(16, 8, 3, 2, 2, (1,))).eval()
    with torch.no_grad():
        model.bridges["1"].up.weight.normal_()
    patches = torch.randn(2, 5, 16)
    full, _ = model(1, patches)
    cut, _ = model(1, patches, value_transform=torch.zeros_like)
    assert not torch.equal(full, patches)
    torch.testing.assert_close(cut, patches, rtol=0, atol=0)


def test_complete_class_removal_records_paired_utility_and_channel_selectivity(monkeypatch):
    model = SimpleNamespace(backbone=SimpleNamespace(injector=SimpleNamespace(
        config=SimpleNamespace(queries_per_class=2),
    )))
    memory = torch.tensor([[[2.0], [1.0], [0.0], [0.0]], [[4.0], [1.0], [0.0], [0.0]]])

    def scores(values):
        return values.unflatten(1, (2, 2)).sum(2).reshape(2, 2, 1, 1)

    def intervene(_model, views, *, disabled_layers=(), value_transforms=None):
        if disabled_layers:
            return scores(torch.zeros_like(memory))
        return scores(value_transforms[24](memory))

    monkeypatch.setattr(scs_diagnostics, "semantic_scores", intervene)
    report = intervention_statistics(
        model, torch.zeros(2, 3, 1, 1), torch.zeros(1, 1, dtype=torch.int64),
        scores(memory), (24,), [0], include_class=True,
    )
    utility = report["last_layer_class_value_utility"]["0"]
    assert utility["ce_delta_by_view"] == report["layer_removal_utility_by_view"]["24"]
    assert utility["ce_delta_by_view"][1] > utility["ce_delta_by_view"][0] > 0
    assert utility["own_channel_abs_mean"] == 4 and utility["other_channel_abs_mean"] == 0
    assert report["last_layer_value_effect"]["0"]["class"]["variance"] == 1


@pytest.mark.parametrize("slots", [1, 4])
def test_capacity_slot_counts_preserve_mass_and_value_intervention(slots):
    config = SCSConfig(16, 8, 19, slots, 2, (1,))
    injector = SCSInjector(config)
    patches = torch.randn(3, 1, 16)
    observed = {}
    updated, logits = injector(1, patches, return_aux=True,
                               observe=lambda _, memory, mass, aux, _q: observed.update(memory=memory, mass=mass, aux=aux))
    assert logits.shape == (3, 1, 19)
    torch.testing.assert_close(updated, patches, atol=0, rtol=0)
    metrics = layer_statistics(**observed, label=torch.zeros(16, 16, dtype=torch.long))
    assert metrics["slot_mass"].shape == (3, 19, slots)
    torch.testing.assert_close(metrics["class_mass"].sum(-1), torch.ones(3, dtype=torch.double))

    values = observed["memory"]
    cut = remove_value_component(values, 0, "anchor", queries_per_class=slots)
    torch.testing.assert_close(cut[:, slots:], values[:, slots:])
    if slots == 1:
        assert metrics["memory_residual"].count_nonzero() == 0
        assert cut[:, :slots].count_nonzero() == 0
        assert query_slot_cosine(injector.query_bank) is None
    else:
        bank = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]])
        torch.testing.assert_close(query_slot_cosine(bank), torch.tensor([-1 / 6]))


def test_observation_leaves_prediction_unchanged_and_mass_normalized():
    model = SCSInjector(SCSConfig(16, 8, 19, 2, 2, (1,))).eval()
    with torch.no_grad():
        model.bridges["1"].up.weight.normal_()
    data = torch.randn(2, 6, 16)
    expected, _ = model(1, data)
    captured = {}
    actual, _ = model(1, data, observe=lambda layer, memory, mass, aux, query:
                      captured.update(layer=layer, memory=memory, mass=mass, aux=aux))
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    torch.testing.assert_close(captured["mass"].sum(dim=-1), torch.ones(2, 6))
    torch.testing.assert_close(captured["aux"].sum(dim=-1), torch.ones(2, 6, 19))


@pytest.mark.parametrize("sharing", ["shared", "independent"])
def test_query_gradient_probe_reconstructs_query_bank_gradient(monkeypatch, sharing):
    torch.manual_seed(9)
    injector = SCSInjector(SCSConfig(16, 8, 3, 2, 2, (2, 4), query_sharing=sharing))
    with torch.no_grad():
        for bridge in injector.bridges.values():
            bridge.up.weight.normal_(std=0.1)

    def toy_scores(model, patches, *, observe):
        for layer in model.backbone.injector.config.selected_layers:
            patches, _ = model.backbone.injector(layer, patches, observe=observe)
        return patches[:, :, :3].transpose(1, 2).reshape(1, 3, 2, 3)

    monkeypatch.setattr(evaluate_scs_selected, "semantic_scores", toy_scores)
    model = SimpleNamespace(backbone=SimpleNamespace(injector=injector))
    report = evaluate_scs_selected.query_gradient_probe(
        model, torch.randn(1, 6, 16), torch.zeros(2, 3, dtype=torch.long),
    )
    assert report["per_layer_norm"].keys() == {"2", "4"}
    assert all(norm > 0 for norm in report["per_layer_norm"].values())
