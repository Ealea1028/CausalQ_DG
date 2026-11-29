import math

import torch

from causalq.models.scs import SCSConfig, SCSInjector
from causalq.runtime.scs_diagnostics import layer_statistics, memory_components, remove_value_component
from tools.evaluate_scs_selected import elementwise_mean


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
