import pytest
import torch

from causalq.models.scs import SCSConfig, SCSInjector, scs_auxiliary_loss
from tools.train_scs_p4 import static_write_gradients


def test_scs_default_parameter_count_and_layer_validation():
    config = SCSConfig()
    model = SCSInjector(config)
    assert sum(p.numel() for p in model.parameters()) == config.parameter_count == 1_194_240
    with pytest.raises(ValueError, match="one-based"):
        SCSConfig(selected_layers=(0, 4))


@pytest.mark.parametrize("width", [276, 204, 88])
def test_matched_budget_widths_run_read_write_and_aux_backward(width):
    config = SCSConfig.from_recipe({"layers": [24], "bottleneck_dim": width})
    model = SCSInjector(config)
    assert sum(p.numel() for p in model.parameters()) == config.parameter_count
    patches = torch.randn(1, 4, config.backbone_dim)
    updated, auxiliary = model(24, patches, return_aux=True)
    torch.testing.assert_close(updated, patches, atol=0, rtol=0)
    assert auxiliary.shape == (1, 4, config.num_classes)
    (updated.square().mean() + auxiliary.square().mean()).backward()
    assert model.read.in_proj_weight.grad.norm() > 0
    assert model.bridges["24"].up.weight.grad.norm() > 0


def test_scs_zero_output_then_task_gradient_and_padding():
    torch.manual_seed(12)
    model = SCSInjector(SCSConfig(16, 8, 3, 2, 2, (2, 4)))
    patches = torch.randn(2, 6, 16)
    valid = torch.tensor([[True] * 5 + [False]] * 2)
    first, _ = model(2, patches, patch_valid=valid)
    after, aux = model(4, first, patch_valid=valid, return_aux=True)
    torch.testing.assert_close(after, patches, rtol=0, atol=0)
    optimizer = torch.optim.AdamW(model.parameters())
    (after.square().mean() + aux.square().mean()).backward()
    assert all(bridge.up.weight.grad.norm() > 0 for bridge in model.bridges.values())
    assert model.query_bank.grad.norm() > 0
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    first, _ = model(2, patches, patch_valid=valid)
    after, _ = model(4, first, patch_valid=valid)
    after.square().mean().backward()
    assert model.bridges["2"].down.weight.grad.norm() > 0
    assert model.query_bank.grad.norm() > 0
    assert model.write.in_proj_weight.grad.norm() > 0
    torch.testing.assert_close(after[~valid], patches[~valid], rtol=0, atol=0)


def test_scs_auxiliary_ignore_and_resize():
    logits = torch.randn(1, 3, 2, 3, requires_grad=True)
    labels = torch.full((1, 4, 6), 255, dtype=torch.long)
    loss = scs_auxiliary_loss(logits, labels)
    assert loss.item() == 0
    loss.backward()
    assert logits.grad.count_nonzero() == 0
    labels[0, 0, 1] = 2
    expected = -torch.nn.functional.interpolate(
        logits, (4, 6), mode="bilinear", align_corners=False
    ).log_softmax(dim=1)[0, 2, 0, 1]
    torch.testing.assert_close(scs_auxiliary_loss(logits, labels), expected)


def test_a3_static_write_memories_and_effective_two_step_gradients():
    torch.manual_seed(8)
    dynamic = SCSInjector(SCSConfig(16, 8, 3, 2, 2, (2, 4)))
    torch.manual_seed(8)
    config = SCSConfig(16, 8, 3, 2, 2, (2, 4), read_enabled=False)
    static = SCSInjector(config)
    assert sum(p.numel() for p in static.parameters()) == config.parameter_count
    assert set(dynamic.state_dict()) - set(static.state_dict()) == {
        "query_norm.weight", "query_norm.bias", "read.in_proj_weight", "read.out_proj.weight",
    }
    for key, parameter in static.state_dict().items():
        torch.testing.assert_close(parameter, dynamic.state_dict()[key], rtol=0, atol=0)

    memories, responsibilities = [], []

    def observe(layer, memory, mass, _aux, _query):
        memories.append(memory)
        responsibilities.append(mass)

    patches = torch.randn(2, 6, 16)
    label = torch.randint(3, (2, 2, 3))
    first, _ = static(2, patches, observe=observe)
    after, aux = static(4, first, return_aux=True, observe=observe)
    torch.testing.assert_close(after, patches, atol=0, rtol=0)
    expected = static.memory_norm(static.query_bank.flatten(0, 1))
    for memory in memories:
        torch.testing.assert_close(memory, expected.unsqueeze(0).expand_as(memory), atol=0, rtol=0)
    assert not torch.equal(responsibilities[0][0], responsibilities[0][1])

    optimizer = torch.optim.AdamW(static.parameters(), lr=1e-4)
    (after.square().mean() + 0.1 * scs_auxiliary_loss(aux.transpose(1, 2).reshape(2, 3, 2, 3), label)).backward()
    assert set(static_write_gradients(static, 1)) == {"2.up", "4.up", "query_bank"}
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    first, _ = static(2, patches)
    after, _ = static(4, first)
    assert not torch.equal(after, patches)
    after.square().mean().backward()
    assert set(static_write_gradients(static, 2)) == {"2.down", "4.down", "query_bank", "write"}

    restored = SCSInjector(config)
    restored.load_state_dict(static.state_dict(), strict=True)
    restored_first, _ = restored(2, patches)
    restored_after, _ = restored(4, restored_first)
    torch.testing.assert_close(restored_after, after, atol=0, rtol=0)


def test_s2_read_write_are_initialized_like_s1_and_route_to_the_selected_layer():
    torch.manual_seed(19)
    shared = SCSInjector(SCSConfig(16, 8, 3, 2, 2, (2, 4), aux_mode="all_selected_mean"))
    torch.manual_seed(19)
    config = SCSConfig(16, 8, 3, 2, 2, (2, 4), aux_mode="all_selected_mean",
                       attention_sharing="independent")
    independent = SCSInjector(config)
    assert sum(p.numel() for p in independent.parameters()) == config.parameter_count
    for name, param in shared.state_dict().items():
        module, _, key = name.partition(".")
        if module in ("read", "write"):
            for layer in config.selected_layers:
                torch.testing.assert_close(independent.state_dict()[f"{module}.{layer}.{key}"], param)
        else:
            torch.testing.assert_close(independent.state_dict()[name], param)

    # Nonzero Up exposes the actual Read/Write path in the comparison.
    with torch.no_grad():
        for layer in map(str, config.selected_layers):
            shared.bridges[layer].up.weight.normal_(std=0.1)
            independent.bridges[layer].up.weight.copy_(shared.bridges[layer].up.weight)
    patches = torch.randn(1, 6, 16)
    expected, expected_aux = shared(2, patches, return_aux=True)
    observed = {}
    actual, aux = independent(2, patches, return_aux=True,
                              observe=lambda layer, _m, mass, _a, _q: observed.update({layer: mass}))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(aux, expected_aux)
    torch.testing.assert_close(observed[2].sum(dim=-1), torch.ones_like(observed[2][..., 0]))
    actual.square().mean().backward()
    for modules in (independent.read, independent.write):
        assert modules["2"].in_proj_weight.grad.norm() > 0
        assert all(p.grad is None for p in modules["4"].parameters())
    assert independent.query_bank.grad.norm() > 0

    restored = SCSInjector(config)
    restored.load_state_dict(independent.state_dict(), strict=True)
    torch.testing.assert_close(restored(2, patches)[0], actual)
