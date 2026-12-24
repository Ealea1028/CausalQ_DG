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
    present = sorted(k for k in label.unique().tolist() if k != 255)
    # A distinct Value tensor selects separate K/V projections in MultiheadAttention.
    # Use the same kernels for controls and interventions, including self exchange.
    controls = {}
    drift = {}
    for layer in (20, 24):
        control = semantic_scores(model, image, resume_prefix=prefixes[layer],
                                  value_transforms={layer: torch.clone})
        drift[layer] = dict(max_abs=float((control - full).abs().max()),
                            agreement=float((control.argmax(1) == full.argmax(1)).float().mean()))
        controls[layer] = control
    results = {}
    for i, cls in enumerate(present):
        other = present[(i + 1) % len(present)] if len(present) > 1 else (cls + 1) % 19
        area = label == cls
        row = dict(pixels=int(area.sum()), other_class=other, layers={})
        for layer in (20, 24):
            control = controls[layer]
            correct = control[0].argmax(0) == label
            masks = {"correct": area & correct, "wrong": area & ~correct}
            effects = {}
            for name in ("self", "P", "F", "other", "zero"):
                donor = None if name == "zero" else donors.get(name, reference)[layer]
                source_cls = other if name == "other" else cls

                def exchange(memory):
                    return replace_slots(memory, cls, donor, source_cls)

                scores = semantic_scores(model, image, resume_prefix=prefixes[layer],
                                         value_transforms={layer: exchange})
                if name == "self":
                    torch.testing.assert_close(scores, control, atol=0, rtol=0)
                diff = scores[0].float() - control[0].float()
                own = diff[cls]
                rest = (diff.abs().sum(0) - own.abs()) / 18
                effects[name] = {group: dict(pixels=int(mask.sum()), own_mean=float(own[mask].mean()),
                                             own_abs=float(own[mask].abs().mean()), other_abs=float(rest[mask].mean()))
                                 for group, mask in masks.items() if mask.any()}
            row["layers"][layer] = effects
        results[cls] = row
    return dict(classes=results, control_vs_full=drift)
