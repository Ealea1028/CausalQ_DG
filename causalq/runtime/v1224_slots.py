"""T3 single-class Value replacement at fixed query, Key and attention denominator."""

import torch

from causalq.runtime.scs_diagnostics import semantic_scores


def replace_slots(memory, cls, donor, donor_cls):
    target = slice(2 * cls, 2 * cls + 2)
    values = memory.clone()
    if donor is None:
        values[:, target] = 0
    else:
        values[:, target] = donor[:, 2 * donor_cls:2 * donor_cls + 2]
    return values


def capture_memory(model, image, **kwargs):
    memories = {}

    def retain(layer):
        def capture(memory):
            memories[layer] = memory
            return memory
        return capture

    scores = semantic_scores(model, image, value_transforms={k: retain(k) for k in (20, 24)}, **kwargs)
    return scores, memories


def slot_effects(model, image, label, views, prefixes, full, reference):
    donors = {"self": reference}
    for name in ("P", "F"):
        _, donors[name] = capture_memory(model, views[name][0].to(image.device))
    label = label.to(image.device)
    present = sorted(int(k) for k in label.unique() if k != 255)
    correct = full[0].argmax(0) == label
    results = {}
    for i, cls in enumerate(present):
        other = present[(i + 1) % len(present)] if len(present) > 1 else (cls + 1) % 19
        area = label == cls
        masks = {"correct": area & correct, "wrong": area & ~correct}
        row = dict(pixels=int(area.sum()), other_class=other, layers={})
        for layer in (20, 24):
            effects = {}
            for name in ("self", "P", "F", "other", "zero"):
                donor = None if name == "zero" else donors.get(name, reference)[layer]
                source_cls = other if name == "other" else cls

                def exchange(memory):
                    return replace_slots(memory, cls, donor, source_cls)

                scores = semantic_scores(model, image, resume_prefix=prefixes[layer],
                                         value_transforms={layer: exchange})
                if name == "self":
                    torch.testing.assert_close(scores, full, atol=1e-6, rtol=1e-5)
                diff = scores[0].float() - full[0].float()
                own = diff[cls]
                rest = (diff.abs().sum(0) - own.abs()) / 18
                effects[name] = {group: dict(pixels=int(mask.sum()), own_mean=float(own[mask].mean()),
                                             own_abs=float(own[mask].abs().mean()), other_abs=float(rest[mask].mean()))
                                 for group, mask in masks.items() if mask.any()}
            row["layers"][layer] = effects
        results[cls] = row
    return results
