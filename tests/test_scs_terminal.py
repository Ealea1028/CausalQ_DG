import pytest
import torch
from torch import nn
from torch.nn import functional as F

from causalq.models.dinov2_wrapper import DINOv2Backbone, DinoVisionTransformer
from causalq.models.scs_segmentor import SCSBackbone, SCSMask2Former, fuse_terminal_scores, rein_pyramid
from causalq.models.scs_terminal import TerminalCausalQ, mask2former_semantic_scores
from causalq.runtime.scs_diagnostics import layer_statistics
from causalq.runtime.scs_training import (
    build_scs_optimizer, load_scs_trainable_state, scs_trainable_state,
)


@pytest.mark.parametrize(("width", "count"), [(128, 369_409), (256, 1_197_569)])
def test_terminal_arms_use_38_effective_slots_and_match_declared_budget(width, count):
    terminal = TerminalCausalQ(1024, width)
    assert terminal.query_bank(1).shape == (1, 19, 2, width)
    assert sum(p.numel() for p in terminal.parameters()) == count
    if width == 256:
        assert abs(count / 1_194_240 - 1) < 0.003


def test_terminal_readout_uses_valid_final_patches_and_reports_contextual_slots():
    torch.manual_seed(7)
    terminal = TerminalCausalQ(16, 8, num_classes=3, queries_per_class=2, num_heads=2)
    terminal.readout.alpha.data.fill_(0.2)
    patches = torch.randn(2, 4, 16)
    valid = torch.tensor([[True, True, False, False], [True, True, True, True]])
    changed = patches.clone()
    changed[0, 2:] += 10
    info = {}

    def observe(layer, memory, mass, conditional, _):
        info.update(layer=layer, memory=memory, mass=mass, conditional=conditional)

    first = terminal(patches, (2, 2), patch_valid=valid, observe=observe)
    second = terminal(changed, (2, 2), patch_valid=valid)
    torch.testing.assert_close(first, second)
    assert first[0, :, 1].count_nonzero() == 0
    assert info["layer"] == 24 and info["memory"].shape == (2, 6, 8)
    torch.testing.assert_close(info["mass"].sum(-1), torch.ones(2, 4))
    torch.testing.assert_close(info["conditional"].sum(-1), torch.ones(2, 4, 3))
    labels = torch.arange(32 * 32).reshape(32, 32) % 3
    stats = layer_statistics(info["memory"], info["mass"], info["conditional"], labels)
    assert stats["gt_slot_mass"].shape == (2, 3, 2)
    assert stats["memory_anchor"][0].sum() > 0


def test_terminal_scores_match_rein_initialization_and_use_original_head_objective():
    class TestHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(2, 4))
            self.calls = 0

        def forward(self, inputs, samples):
            pyramid, queries = inputs
            assert len(pyramid) == 4 and queries.shape == (100, 256)
            self.calls += 1
            mask = pyramid[-1][:, :2]
            return [self.weight.unsqueeze(0).expand(mask.shape[0], -1, -1)], [mask]

        def _seg_data_to_instance_data(self, samples):
            return samples, [{}] * len(samples)

        def loss_by_feat(self, classes, masks, instances, metas):
            return {"loss_cls": classes[0].square().mean()}

    torch.manual_seed(9)
    native = DINOv2Backbone(DinoVisionTransformer(dim=16, depth=4, heads=2, img_size=64),
                            intermediate_indices=(0, 1, 2, 3))
    backbone = SCSBackbone(native, None, taps=(1, 2, 3, 4))
    model = SCSMask2Former(backbone, TestHead())
    model.terminal = TerminalCausalQ(16, 8, num_classes=3, num_heads=2, last_layer=4)
    images = torch.randn(1, 3, 64, 64)
    labels = torch.randint(3, (1, 64, 64))
    features, aux = backbone(images, return_aux=True)
    assert aux is None and features.cls_token.shape == (1, 16)
    assert features.patch_tokens.shape == (1, 16, 16)
    torch.testing.assert_close(features.patch_tokens, native(images).patch_tokens)
    torch.testing.assert_close(features.cls_token, native(images).cls_token)
    inputs = (rein_pyramid(features), model.query_embed.weight)

    classes, masks = model.head(inputs, [None])
    reference = torch.einsum(
        "bqc,bqhw->bchw", classes[-1].softmax(-1)[..., :-1],
        F.interpolate(masks[-1], size=(64, 64), mode="bilinear", align_corners=False).sigmoid(),
    )
    base = mask2former_semantic_scores(classes[-1], masks[-1], (64, 64))
    torch.testing.assert_close(base, reference)
    torch.testing.assert_close(fuse_terminal_scores(model, base, features), base, atol=0, rtol=0)
    optimizer, _ = build_scs_optimizer(model)
    no_decay = {id(p) for group in optimizer.param_groups if not group["weight_decay"] for p in group["params"]}
    assert all(id(p) in no_decay for p in model.terminal.query_bank.parameters())
    for step in (1, 2):
        model.head.calls = 0
        optimizer.zero_grad()
        losses = model._terminal_losses(inputs, [None], features, labels, 0.1, None)
        assert model.head.calls == 1 and set(losses) == {"loss_cls", "loss_terminal"}
        assert torch.autograd.grad(losses["loss_terminal"], model.head.weight,
                                   retain_graph=True, allow_unused=True)[0] is None
        sum(losses.values()).backward()
        alpha = model.terminal.readout.alpha
        assert alpha.grad.isfinite().item() and alpha.grad.abs().item() > 0
        gradient = model.terminal.query_bank.class_anchors.grad
        if step == 1:
            assert gradient.count_nonzero() == 0
        else:
            assert gradient.norm() > 0
        optimizer.step()
    assert all(p.grad is None for p in native.parameters())
    assert not torch.equal(fuse_terminal_scores(model, base, features), base)
    state = scs_trainable_state(model)
    assert set(state) == {"head", "query_embed", "terminal"}
    load_scs_trainable_state(model, state)
    with pytest.raises(ValueError, match="experiment arm"):
        load_scs_trainable_state(SCSMask2Former(backbone, nn.Identity()), state)
