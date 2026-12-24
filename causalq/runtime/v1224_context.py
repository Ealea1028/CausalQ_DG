"""T2 source-only Read context interventions on a fixed, unpadded reference crop."""

import torch
from torch.nn import functional as F

from causalq.runtime.input_stream import input_seed
from causalq.runtime.scs_diagnostics import semantic_scores


def context_masks(label, cls, sample_id, patch=16):
    valid = label != 255
    if not (label == cls).any():
        return {}, "missing_class"

    def pool(mask):
        return F.avg_pool2d(mask[None, None].float(), patch, patch)

    fraction = pool(valid)
    foreground = (fraction > 0) & (2 * pool(label == cls) >= fraction)
    if not foreground.any():
        return {}, "small_region"
    local = F.max_pool2d(foreground.float(), 3, stride=1, padding=1).bool()
    masks = {"local": local.flatten(), "remove_fg": ~foreground.flatten(),
             "remove_bg": foreground.flatten()}
    for name, mask in list(masks.items()):
        generator = torch.Generator().manual_seed(input_seed(0, 0, sample_id, "T2/" + str(cls) + "/" + name))
        order = torch.randperm(mask.numel(), generator=generator)
        masks["random_" + name] = (order < int(mask.sum())).to(mask.device)
    return masks, None


def read_context(model, image, label, sample_id, prefixes, full):
    """Measure each intervention on exactly the same class pixels as the full prediction."""
    results = {}
    skips = dict(missing_class=0, small_region=0, empty_mask=0)
    for cls in range(19):
        masks, reason = context_masks(label, cls, sample_id)
        if reason:
            skips[reason] += 1
            continue
        pixels = (label == cls).to(image.device)

        def class_ce(scores):
            return float(-scores.float().log_softmax(1)[0, cls][pixels].mean())

        row = dict(pixels=int(pixels.sum()), global_ce=class_ce(full), layers={})
        for layer in (20, 24):
            values = {}
            for name, visible in masks.items():
                if not visible.any():
                    skips["empty_mask"] += 1
                    continue
                scores = semantic_scores(model, image, resume_prefix=prefixes[layer],
                                         read_visible={layer: visible[None].to(image.device)})
                values[name] = dict(visible=int(visible.sum()), ce=class_ce(scores))
            row["layers"][layer] = values
        results[cls] = row
    return dict(classes=results, skipped=skips)
