from types import SimpleNamespace

import pytest
import torch

from causalq.runtime.v1224_training import (check_history, compare_replay, paired_backward, restore,
                                            save_checkpoint, view_counts)


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(1, 1)
        self.query_embed = torch.nn.Embedding(1, 1)
        self.backbone = SimpleNamespace(injector=None, prompter=None)
        self.terminal = None

    def loss(self, images, labels, *, auxiliary_weight, patch_valid):
        assert auxiliary_weight == .1 and not labels.eq(255).any()
        return {"main": (images * labels * self.head.weight).mean()}


def test_two_targets_independent_and_masked():
    model = Tiny()
    labels = torch.tensor([[[2], [6]], [[2], [255]]])
    mask = torch.ones_like(labels, dtype=torch.bool)
    batch = dict(views=torch.ones_like(labels), labels=labels, label_valid=labels.ne(255),
                 patch_valid=mask, read_visible=mask)
    assert paired_backward(model, batch, "cpu")["skipped_views"] == 1
    assert model.head.weight.grad.item() == 4
    mask.zero_()
    with pytest.raises(ValueError, match="Empty"):
        paired_backward(model, batch, "cpu")


def history():
    return [dict(step=i+1, loss=1., lr=.01, input_sha256="x", skipped_views=0,
                 samples=[dict(cursor=j, requested="C", actual="P" if j < 4 else "C", common_pixels=1)
                          for j in range(i*4, i*4+4)]) for i in range(20)]


def test_cursor_and_replay():
    model, rows = Tiny(), history()
    params = dict(model.named_parameters())
    assert view_counts(rows)["fallback_rate"] == .05
    assert compare_replay(rows, history(), params, model)["max_loss_diff"] == 0
    rows[-1]["input_sha256"] = "changed"
    with pytest.raises(ValueError, match="inputs"):
        compare_replay(rows, history(), params, model)
    rows[3]["samples"][0]["cursor"] = 0
    with pytest.raises(ValueError, match="cursor"):
        check_history(rows, 20)


def test_checkpoint_rng_and_identity(tmp_path):
    model = Tiny()
    opt = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
    for _ in range(2):
        opt.zero_grad()
        model.head.weight.sum().backward()
        opt.step()
        scheduler.step()
    args = (tmp_path / "state.pt", {"arm": "I2"}, model, opt, scheduler)
    save_checkpoint(*args, history()[:2], None)
    expected = torch.rand(3)
    before = model.head.weight.detach().clone()
    model.head.weight.detach().zero_()
    restore(*args, allowed_steps={2})
    assert torch.equal(expected, torch.rand(3)) and torch.equal(before, model.head.weight)
    with pytest.raises(ValueError, match="identity"):
        restore(args[0], {"arm": "I3"}, *args[2:], allowed_steps={2})


def test_twenty_updates_match_ten_plus_ten(tmp_path):
    model = Tiny()
    opt = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 1 - i/40000)
    args = (tmp_path / "step10.pt", {"arm": "I5"}, model, opt, scheduler)

    def ten():
        losses = []
        for _ in range(10):
            opt.zero_grad()
            objective = model.head(torch.rand(4, 1)).square().mean()
            objective.backward()
            opt.step()
            scheduler.step()
            losses.append(objective.item())
        return losses

    ten()
    save_checkpoint(*args, history()[:10], None)
    expected = ten()
    reference = {k: v.detach().clone() for k, v in model.named_parameters()}
    restore(*args, allowed_steps={10})
    assert ten() == expected and scheduler.last_epoch == 20
    assert all(torch.equal(reference[k], v) for k, v in model.named_parameters())
