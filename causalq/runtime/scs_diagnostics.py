"""Paired memory, query and diagnostic Value-only measurements for SCS."""

import torch
from torch.nn import functional as F

from causalq.models.scs_segmentor import fuse_terminal_scores, rein_pyramid


def moments(values, dims):
    values = values.double()
    variance = values.var(dim=0, correction=0).mean(dim=dims)
    mean_square = values.square().mean(dim=0).mean(dim=dims)
    return torch.stack((variance, mean_square.sqrt(), variance / (mean_square + 1e-12)))


def memory_components(memory):
    anchor = memory.mean(dim=-2, keepdim=True)
    return anchor, memory - anchor


def remove_value_component(memory, cls, component, *, queries_per_class=2):
    values = memory.unflatten(1, (-1, queries_per_class)).clone()
    if component == "class":
        values[:, cls] = 0
    else:
        if component not in ("anchor", "residual"):
            raise ValueError(f"Unknown Value component: {component}")
        anchor, residual = memory_components(values[:, cls])
        values[:, cls] = residual if component == "anchor" else anchor
    return values.flatten(1, 2)


def layer_statistics(memory, mass, aux, label):
    """GT weighting uses valid class area per 16px patch, after the forward."""
    num_classes, queries_per_class = aux.shape[-2:]
    memory = memory.double().unflatten(1, (num_classes, queries_per_class))
    anchor, residual = memory_components(memory)
    mass = mass.double().unflatten(-1, (num_classes, queries_per_class))
    membership = label.eq(torch.arange(num_classes, device=label.device)[:, None, None])
    area = F.avg_pool2d(membership.float(), 16, 16).flatten(1).T.double()
    count = area.sum(dim=0)
    divisor = count.masked_fill(count == 0, torch.nan)
    slot_mass = mass.mean(dim=1)
    responsibility = mass / mass.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    gt_mass = torch.einsum("tncr,nc->tcr", mass, area) / divisor[None, :, None]
    gt_conditional = torch.einsum("tncr,nc->tcr", responsibility, area) / divisor[None, :, None]
    gt_auxiliary = torch.einsum("tncr,nc->tcr", aux.double(), area) / divisor[None, :, None]
    slots = mass.argmax(dim=-1)
    switched = torch.einsum("tnc,nc->tc", (slots[1:] != slots[:1]).double(), area) / divisor
    return dict(memory_anchor=moments(anchor, (1, 2)), memory_residual=moments(residual, (1, 2)),
                slot_mass=slot_mass, class_mass=slot_mass.sum(dim=-1),
                gt_class_mass=gt_mass.sum(dim=-1), gt_slot_mass=gt_mass,
                gt_conditional=gt_conditional, gt_auxiliary=gt_auxiliary, gt_slot_switch=switched,
                gt_patch_area=count)


def query_slot_cosine(bank):
    """Mean cosine similarity of distinct learned Query slots, per class."""
    slots = bank.shape[-2]
    if slots == 1:
        return None
    left, right = torch.triu_indices(slots, slots, offset=1, device=bank.device)
    bank = bank.detach().float()
    return F.cosine_similarity(bank[..., left, :], bank[..., right, :], dim=-1).mean(dim=-1)


def semantic_scores(model, views, *, observe=None, patch_valid=None, backbone_amp=True, **intervention):
    with torch.autocast(views.device.type, dtype=torch.bfloat16, enabled=views.is_cuda and backbone_amp):
        feature, _ = model.backbone(views, observe=observe, patch_valid=patch_valid, **intervention)
    size = tuple(views.shape[-2:])
    meta = [{"img_shape": size, "pad_shape": size} for _ in views]
    scores = model.head.predict((rein_pyramid(feature), model.query_embed.weight), meta, {})
    return fuse_terminal_scores(model, scores, feature, observe=observe, patch_valid=patch_valid)


def intervention_statistics(model, views, label, full, layers, classes, *, include_class=False):
    queries_per_class = model.backbone.injector.config.queries_per_class
    batch_labels = label.expand(len(views), -1, -1)
    full_loss = F.cross_entropy(full, batch_labels, ignore_index=255, reduction="mean")
    valid = label.ne(255)

    def ce_by_view(scores):
        loss = F.cross_entropy(scores, batch_labels, ignore_index=255, reduction="none")
        return loss.flatten(1).sum(1) / valid.sum()

    full_by_view = ce_by_view(full) if include_class else None
    removal = {}
    removal_by_view = {}
    for layer in layers:
        dropped = semantic_scores(model, views, disabled_layers=(layer,))
        loss = F.cross_entropy(dropped, batch_labels, ignore_index=255, reduction="mean")
        removal[str(layer)] = float(loss - full_loss)
        if include_class:
            removal_by_view[str(layer)] = (ce_by_view(dropped) - full_by_view).tolist()
    effects = {}
    class_utility = {}
    components = ("anchor", "residual", "class") if include_class else ("anchor", "residual")
    for cls in classes:
        effects[str(cls)] = {}
        for kind in components:
            def remove(memory):
                return remove_value_component(memory, cls, kind, queries_per_class=queries_per_class)

            dropped = semantic_scores(model, views, value_transforms={layers[-1]: remove})
            effect = (full[:, cls] - dropped[:, cls])[:, valid]
            effects[str(cls)][kind] = dict(
                zip(("variance", "rms", "normalized_variance"), moments(effect, 0).tolist(), strict=True)
            )
            if kind == "class":
                other = torch.arange(full.shape[1], device=full.device).ne(cls)
                other_delta = (full[:, other] - dropped[:, other])[:, :, valid]
                class_utility[str(cls)] = dict(
                    ce_delta_by_view=(ce_by_view(dropped) - full_by_view).tolist(),
                    own_channel_abs_mean=float(effect.abs().mean()),
                    other_channel_abs_mean=float(other_delta.abs().mean()),
                )
    result = dict(layer_removal_utility=removal, last_layer_value_effect=effects)
    if include_class:
        result.update(layer_removal_utility_by_view=removal_by_view, last_layer_class_value_utility=class_utility)
    return result
