"""Per-view A4 supervision and compact, cursor-bound smoke checkpoints."""

from collections import Counter
import math
import os
import random

import numpy as np
import torch

from .identity import tree_digest
from .scs_training import load_scs_trainable_state, scs_trainable_state


def paired_backward(model, batch, device):
    valid = batch["label_valid"].flatten(2).any(2)
    visible = batch["read_visible"] & batch["patch_valid"]
    if not torch.equal(visible, batch["patch_valid"]):
        raise ValueError("P02 does not intervene on Read")
    valid &= visible.any(2)
    if not valid.any():
        raise ValueError("Empty supervision for entire batch")
    logs, total = {}, 0.
    for view in (0, 1):
        keep = valid[:, view]
        if not keep.any():
            continue
        def select(data):
            value = data[:, view]
            return (value if keep.all() else value[keep]).to(device, non_blocking=True)
        images, labels = select(batch["views"]), select(batch["labels"])
        mask = None if visible[:, view].all() else select(visible)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            terms = model.loss(images, labels, auxiliary_weight=.1, patch_valid=mask)
            objective = sum(terms.values()) * .5
        if not torch.isfinite(objective):
            raise FloatingPointError("Nonfinite pair loss")
        objective.backward()
        total += objective.item()
        logs.update({f"v{view}/{k}": v.detach().reshape(()) for k, v in terms.items()})
    return dict(loss=total, losses=dict(zip(logs, torch.stack(list(logs.values())).tolist())),
                skipped_views=int((~valid).sum()), decoder_calls=int(valid.any(0).sum()))


def view_counts(rows):
    traces = [t for row in rows for t in row["samples"]]
    requested = Counter(t["requested"] for t in traces)
    actual = Counter(t["actual"] for t in traces)
    failures = sum(t["requested"] == "C" and t["actual"] == "P" for t in traces)
    return dict(requested=dict(requested), actual=dict(actual), fallback_c=failures,
                fallback_rate=failures / max(1, requested["C"]),
                empty_overlap=sum(t["common_pixels"] == 0 for t in traces),
                skipped_views=sum(r["skipped_views"] for r in rows))


def check_history(rows, step, *, offset=0):
    if not 0 <= offset <= step or len(rows) != step-offset or any(
            row["step"] != i+1 or not math.isfinite(row["loss"]) for i, row in enumerate(rows, offset)):
        raise ValueError("Missing or invalid P02 updates")
    cursors = [t["cursor"] for row in rows for t in row["samples"]]
    if any(len(r["samples"]) != 4 for r in rows) or cursors != list(range(4*offset, 4*step)):
        raise ValueError("Source cursor discontinuity")


def save_checkpoint(path, identity, model, optimizer, scheduler, rows, replay, *, offset=0):
    step = offset + len(rows)
    check_history(rows, step, offset=offset)
    if scheduler.last_epoch != step:
        raise ValueError("Scheduler cursor mismatch")
    kind, keys, pos, gauss, cached = np.random.get_state()
    payload = dict(identity=identity, step=step, cursor=4*step, rows=rows, replay=replay,
                   model=scs_trainable_state(model), optimizer=optimizer.state_dict(),
                   scheduler=scheduler.state_dict(), python=random.getstate(),
                   numpy=(kind, keys.tolist(), pos, gauss, cached), cpu=torch.get_rng_state(),
                   cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)
    tmp = path.with_suffix(".partial")
    torch.save(payload, tmp)
    loaded = torch.load(tmp, map_location="cpu", weights_only=True)
    if loaded["identity"] != identity or tree_digest(loaded) != tree_digest(payload):
        raise ValueError("Checkpoint did not round trip")
    os.replace(tmp, path)


def restore(path, identity, model, optimizer, scheduler, *, allowed_steps, window_size=None):
    state = torch.load(path, weights_only=True, map_location="cpu")
    step = state["step"]
    if (state["identity"] != identity or step not in allowed_steps
            or state["scheduler"]["last_epoch"] != step or state["cursor"] != 4*step):
        raise ValueError("Wrong checkpoint identity or position")
    check_history(state["rows"], step, offset=0 if window_size is None else step-window_size)
    load_scs_trainable_state(model, state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["python"])
    kind, keys, *tail = state["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), *tail))
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    return state["rows"], state["replay"]


def compare_replay(continuous, resumed, reference, model):
    for rows in (continuous, resumed):
        check_history(rows, 20)
    for a, b in zip(continuous[10:], resumed[10:]):
        if (a["samples"], a["input_sha256"], a["lr"]) != (b["samples"], b["input_sha256"], b["lr"]):
            raise ValueError("Resumed inputs, actions or learning rate changed")
    delta = max(float((p.detach().cpu() - reference[n]).abs().max())
                for n, p in model.named_parameters() if p.requires_grad)
    if not math.isfinite(delta):
        raise FloatingPointError("Nonfinite resumed parameters")
    return dict(inputs_equal=True, max_parameter_diff=delta,
                max_loss_diff=max(abs(a["loss"] - b["loss"]) for a, b in zip(continuous[10:], resumed[10:])))
