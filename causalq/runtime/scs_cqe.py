"""Reuse the registered Anchor CQE loss on sampled SCS Value interventions."""

import random

import torch
from torch.nn import functional as F

from causalq.losses.causal_query_effect import causal_query_effect_loss
from causalq.runtime.scs_diagnostics import remove_value_component, semantic_scores


def sample_anchor_class(labels, draw):
    """Sample a present class with an inverse-probability weight for the original loss."""
    valid = labels.ne(255)
    present = F.one_hot(labels.masked_fill(~valid, 0), num_classes=19).bool()
    present = (present & valid.unsqueeze(-1)).flatten(1, 2).any(1)
    classes = present.any(0).nonzero().flatten().tolist()
    if not classes:
        return None
    cls = random.Random(draw).choice(classes)
    active = present[:, cls]
    weight = (len(classes) * active.sum()) / present.sum()
    return cls, active, weight


def anchor_cqe_backward(model, original, styled, labels, *, weight, draw, patch_valid=None):
    sampled = sample_anchor_class(labels, draw)
    if sampled is None:
        return torch.zeros((), device=labels.device)
    cls, active, inverse_weight = sampled
    config = model.backbone.injector.config
    valid_patches = None if patch_valid is None else patch_valid[active]
    selected_labels = labels[active]
    # The single semantic channel still uses the same spatial validity mask.
    loss_labels = selected_labels.masked_fill(selected_labels.ne(255), 0)

    def without_anchor(memory):
        return remove_value_component(memory, cls, "anchor", queries_per_class=config.queries_per_class)

    def effect(images):
        full = semantic_scores(model, images, patch_valid=valid_patches)[:, cls:cls + 1]
        cut = semantic_scores(model, images, patch_valid=valid_patches,
                              value_transforms={config.selected_layers[-1]: without_anchor})[:, cls:cls + 1]
        return full.float() - cut.float()

    # Use the same deterministic semantic forward as the mechanism diagnostics.
    # Keep the primary Mask2Former training forward and its RNG stream independent.
    head_training = model.head.training
    devices = [labels.device] if labels.is_cuda else []
    model.head.eval()
    try:
        with torch.random.fork_rng(devices=devices):
            with torch.no_grad():
                reference = effect(original[active])
            styled_effect = effect(styled[active])
            loss = weight * inverse_weight * causal_query_effect_loss(styled_effect, reference, loss_labels)
            loss.backward()
    finally:
        model.head.train(head_training)
    return loss.detach()
