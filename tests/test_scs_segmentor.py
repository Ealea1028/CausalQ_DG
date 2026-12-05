import pytest
import torch
from torch import nn

from causalq.models.dinov2_wrapper import DINOv2Backbone, DinoVisionTransformer
from causalq.models.dinov3_wrapper import DINOv3Backbone
from causalq.models.scs import SCSConfig, scs_auxiliary_loss
from causalq.models.scs_segmentor import SCSBackbone, SCSMask2Former, rein_pyramid
from causalq.runtime.scs_training import (
    build_scs_optimizer, load_scs_trainable_state, paired_scs_backward, scs_trainable_state,
)


@pytest.mark.parametrize("read_enabled", [True, False])
def test_scs_dino2_preserves_native_features_and_keeps_frozen_suffix_differentiable(read_enabled):
    torch.manual_seed(0)
    native = DINOv2Backbone(DinoVisionTransformer(dim=16, depth=4, heads=2, img_size=64),
                            intermediate_indices=(0, 1, 2, 3))
    config = SCSConfig(16, 8, 3, 2, 2, (2, 4), read_enabled=read_enabled)
    model = SCSBackbone(native, config, taps=(1, 2, 3, 4)).train()
    images = torch.randn(1, 3, 64, 96)
    original = native(images)
    adapted, aux = model(images, return_aux=True)
    torch.testing.assert_close(adapted.cls_token, original.cls_token, atol=0, rtol=0)
    torch.testing.assert_close(adapted.patch_tokens, original.patch_tokens, atol=0, rtol=0)
    for left, right in zip(adapted.intermediate_maps, original.intermediate_maps):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    assert aux.shape == (1, 3, 4, 6)
    assert [x.shape[-2:] for x in rein_pyramid(adapted)] == [(16, 24), (8, 12), (4, 6), (2, 3)]
    adapted.intermediate_maps[-1].square().mean().backward()
    assert model.injector.bridges["2"].up.weight.grad.norm() > 0
    assert not native.training and all(p.grad is None for p in native.parameters())


def test_scs_dino3_agrees_with_native_forward():
    transformers = pytest.importorskip("transformers")
    config_class = getattr(transformers, "DINOv3ViTConfig", None)
    if config_class is None:
        pytest.skip("Native DINOv3 requires the SCS Transformers runtime")
    config = config_class(hidden_size=32, num_hidden_layers=4, num_attention_heads=4,
                          intermediate_size=64, num_register_tokens=2)
    native = DINOv3Backbone(transformers.DINOv3ViTModel(config), intermediate_indices=(1, 2, 3))
    images = torch.randn(1, 3, 64, 96)
    expected = native(images)
    model = SCSBackbone(native, SCSConfig(32, 8, 3, 2, 2, (2, 4)), taps=(1, 2, 3, 4))
    actual, aux = model(images, return_aux=True)
    for field in ("patch_map", "patch_tokens", "cls_token", "register_tokens"):
        torch.testing.assert_close(getattr(actual, field), getattr(expected, field), rtol=0, atol=0)
    # Transformers exposes its post-norm last hidden state. The preceding taps are raw.
    for adapted, original in zip(actual.intermediate_maps[:3], expected.intermediate_maps):
        torch.testing.assert_close(adapted, original, rtol=0, atol=0)
    assert aux.shape == (1, 3, 4, 6)


def test_shallow_positions_remain_differentiable_through_later_frozen_taps():
    torch.manual_seed(5)
    native = DINOv2Backbone(DinoVisionTransformer(dim=16, depth=8, heads=2), intermediate_indices=())
    config = SCSConfig(16, 8, 3, 2, 2, (1, 2, 3, 4))
    model = SCSBackbone(native, config, taps=(2, 4, 6, 8))
    images = torch.randn(1, 3, 64, 96)
    features, aux = model(images, return_aux=True)
    assert features.cls_token.shape == (1, 16)
    assert features.patch_tokens.shape == (1, 24, 16)
    assert aux.shape == (1, 3, 4, 6)
    assert model(images, return_aux=True, disabled_layers=(4,))[1] is None
    features.intermediate_maps[-1].square().mean().backward()
    assert all(bridge.up.weight.grad.norm() > 0 for bridge in model.injector.bridges.values())
    assert all(p.grad is None for p in native.parameters())


def test_optimizer_groups_and_compact_state():
    native = DINOv2Backbone(DinoVisionTransformer(dim=16, depth=4, heads=2), intermediate_indices=())
    backbone = SCSBackbone(native, SCSConfig(16, 8, 3, 2, 2, (2, 4)), taps=(1, 2, 3, 4))
    model = SCSMask2Former(backbone, nn.Sequential(nn.Linear(16, 16), nn.LayerNorm(16)))
    optimizer, scheduler = build_scs_optimizer(model)
    groups = {id(p): group["weight_decay"] for group in optimizer.param_groups for p in group["params"]}
    assert set(groups) == {id(p) for p in model.parameters() if p.requires_grad}
    assert groups[id(backbone.injector.query_bank)] == groups[id(model.query_embed.weight)] == 0
    assert groups[id(backbone.injector.read.in_proj_weight)] == 0.05
    optimizer.step()
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-4 * (1 - 1 / 40_000)**0.9)
    state = scs_trainable_state(model)
    assert set(state) == {"head", "query_embed", "injector"}
    load_scs_trainable_state(model, state)


def test_paired_backward_weights_the_two_views_equally():
    class Objective(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))

        def loss(self, images, labels, **kwargs):
            return {"loss": self.weight * images.mean()}

    model = Objective()
    loss = paired_scs_backward(model, torch.tensor([2.0]), torch.tensor([4.0]), torch.tensor([]), scale=0.5)
    assert loss == model.weight.grad == 1.5


def test_s0_and_s1_share_initialization_and_use_equal_per_layer_cross_entropy():
    native = DINOv2Backbone(DinoVisionTransformer(dim=16, depth=4, heads=2), intermediate_indices=())
    models = {}
    for sharing in ("shared", "independent"):
        torch.manual_seed(13)
        config = SCSConfig(16, 8, 3, 2, 2, (2, 4), query_sharing=sharing, aux_mode="all_selected_mean")
        models[sharing] = SCSBackbone(native, config, taps=(1, 2, 3, 4))
    shared, independent = models.values()
    shared_bank = shared.injector.query_bank
    independent_banks = independent.injector.query_bank
    torch.testing.assert_close(independent_banks, shared_bank.expand_as(independent_banks), atol=0, rtol=0)
    for key, value in shared.injector.state_dict().items():
        if key != "query_bank":
            torch.testing.assert_close(value, independent.injector.state_dict()[key], atol=0, rtol=0)
    assert sum(p.numel() for p in independent.injector.parameters()) == independent.injector.config.parameter_count

    images = torch.randn(1, 3, 64, 96)
    labels = torch.randint(3, (1, 8, 12))
    labels[:, 0] = 255
    shared_features, shared_aux = shared(images, return_aux=True)
    independent_features, independent_aux = independent(images, return_aux=True)
    assert len(shared_aux) == len(independent_aux) == 2
    torch.testing.assert_close(shared_features.patch_tokens, independent_features.patch_tokens, atol=0, rtol=0)
    torch.testing.assert_close(shared_features.cls_token, independent_features.cls_token, atol=0, rtol=0)
    torch.testing.assert_close(shared_aux, independent_aux, atol=0, rtol=0)
    assert independent(images)[1] is None

    first = scs_auxiliary_loss(independent_aux[0], labels)
    last = scs_auxiliary_loss(independent_aux[1], labels)
    objective = scs_auxiliary_loss(independent_aux, labels)
    torch.testing.assert_close(objective, (first + last) / 2)
    only_first, = torch.autograd.grad(first, independent_banks, retain_graph=True)
    assert only_first[0].norm() > 0 and only_first[1].count_nonzero() == 0
    objective.backward()
    scs_auxiliary_loss(shared_aux, labels).backward()
    assert all(bank.grad is None for bank in native.parameters())
    assert independent_banks.grad.flatten(1).norm(dim=1).gt(0).all()
    torch.testing.assert_close(independent_banks.grad.sum(0), shared_bank.grad)

    segmentor = SCSMask2Former(independent, nn.Linear(16, 16))
    optimizer, _ = build_scs_optimizer(segmentor)
    groups = [g["weight_decay"] for g in optimizer.param_groups
              for p in g["params"] if p is independent_banks]
    assert groups == [0.0]
    optimizer.step()
    assert not torch.equal(independent_banks[0], independent_banks[1])
