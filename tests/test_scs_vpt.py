import pytest
import torch
from torch import nn

from causalq.models.dinov2_wrapper import DINOv2Backbone, DinoVisionTransformer
from causalq.models.dinov3_wrapper import DINOv3Backbone
from causalq.models.scs_segmentor import SCSBackbone, SCSMask2Former, rein_pyramid
from causalq.models.scs_vpt import SelectedVPT
from causalq.runtime.scs_diagnostics import layer_statistics
from causalq.runtime.scs_training import build_scs_optimizer, load_scs_trainable_state, scs_trainable_state


@pytest.mark.parametrize(("width", "count"), [(128, 543_744), (280, 1_189_440)])
def test_selected_prompts_use_only_released_budget(width, count):
    vpt = SelectedVPT(1024, width, (12, 16, 20, 24))
    assert vpt.query_bank.shape == (4, 19, 2, width)
    assert sum(p.numel() for p in vpt.parameters()) == count
    if width == 280:
        assert abs(count / 1_194_240 - 1) < 0.005


@pytest.mark.parametrize("dino3", [False, True])
def test_selected_prompts_preserve_spatial_output_contract_and_train_only_adapters(dino3):
    torch.manual_seed(37)
    if dino3:
        transformers = pytest.importorskip("transformers")
        config_type = getattr(transformers, "DINOv3ViTConfig", None)
        if config_type is None:
            pytest.skip("Native DINOv3 requires the SCS Transformers runtime")
        config = config_type(hidden_size=32, num_hidden_layers=4, num_attention_heads=4,
                             intermediate_size=64, num_register_tokens=2)
        native = DINOv3Backbone(transformers.DINOv3ViTModel(config), intermediate_indices=(1, 2, 3))
        blocks = native.model.layer
    else:
        native = DINOv2Backbone(DinoVisionTransformer(dim=16, depth=4, heads=2, img_size=64),
                                intermediate_indices=(0, 1, 2, 3))
        blocks = native.model.blocks
    model = SCSBackbone(native, None, taps=(1, 2, 3, 4), prompt_width=8, prompt_layers=(2, 4)).train()
    images = torch.randn(1, 3, 64, 96)
    baseline, _ = model(images, inject=False)
    sequence_lengths, observed = [], {}
    hooks = [b.register_forward_pre_hook(lambda _, args: sequence_lengths.append(args[0].shape[1])) for b in blocks]
    features, aux = model(
        images, return_aux=True,
        observe=lambda layer, memory, mass, conditional, _: observed.update({layer: (memory, mass, conditional)}),
    )
    for hook in hooks:
        hook.remove()

    native_length = 24 + model.prefix_tokens
    assert sequence_lengths == [native_length, native_length + 38, native_length, native_length + 38]
    assert features.patch_tokens.shape == baseline.patch_tokens.shape == (1, 24, native.hidden_size)
    assert features.cls_token.shape == baseline.cls_token.shape == (1, native.hidden_size)
    assert features.register_tokens.shape == (1, 2 if dino3 else 0, native.hidden_size)
    torch.testing.assert_close(features.intermediate_maps[0], baseline.intermediate_maps[0], rtol=0, atol=0)
    assert [x.shape[-2:] for x in rein_pyramid(features)] == [(16, 24), (8, 12), (4, 6), (2, 3)]
    assert aux.shape == (1, 19, 4, 6) and observed.keys() == {2, 4}
    diag = layer_statistics(*observed[4], torch.zeros(64, 96, dtype=torch.int64))
    assert diag["slot_mass"].shape == (1, 19, 2)
    torch.testing.assert_close(diag["class_mass"].sum(-1), torch.ones(1, dtype=torch.float64))
    (features.intermediate_maps[-1].square().mean() + aux.square().mean()).backward()
    assert model.prompter.query_bank.grad.flatten(1).norm(dim=1).gt(0).all()
    assert all(p.grad is not None and p.grad.norm() > 0 for p in model.prompter.projections.parameters())
    assert not native.training and all(p.grad is None for p in native.parameters())

    segmentor = SCSMask2Former(model, nn.Linear(16, 16))
    optimizer, _ = build_scs_optimizer(segmentor)
    assert any(group["weight_decay"] == 0 and any(p is model.prompter.query_bank for p in group["params"])
               for group in optimizer.param_groups)
    state = scs_trainable_state(segmentor)
    assert set(state) == {"head", "query_embed", "prompter"}
    load_scs_trainable_state(segmentor, state)
