"""Fixed-action selection from the independent GTA5 training subset for P01 T4."""

from hashlib import sha256
import json
import math
from statistics import mean
import time

import torch
from torch.nn import functional as F

from causalq.runtime.identity import file_sha, write_json
from causalq.runtime.scs_diagnostics import semantic_scores


ACTIONS = ("off", "00", "11")


def calibration_ids(train_ids, holdout, config):
    ordered = sorted(train_ids, key=lambda sid: sha256(("v1224-probe/" + sid).encode()).digest())
    ids = ordered[2048:2560]
    fingerprint = sha256(("\n".join(ids) + "\n").encode("ascii")).hexdigest()
    if (len(set(ids)) != 512 or set(train_ids).intersection(holdout)
            or config["ordered_train_slice"] != [2048, 2560] or config["ids_sha256"] != fingerprint
            or config["layer"] != 20 or tuple(config["actions"]) != ACTIONS or config["crop"] != 512):
        raise ValueError("Invalid or overlapping T4 calibration membership")
    return ids


def center_crop(sample):
    h, w = sample["label"].shape
    if min(h, w) < 512:
        raise ValueError(f"Undersized training image {sample['id']}")
    y, x = (h - 512) // 2, (w - 512) // 2
    box = [y, x, y + 512, x + 512]
    image = sample["image"][None, :, y:y + 512, x:x + 512]
    label = sample["label"][y:y + 512, x:x + 512]
    return image, label, box


def action_losses(model, image, label):
    valid = label != 255
    if not valid.any():
        return None
    prefixes = {}
    full = semantic_scores(model, image, capture_prefix=lambda p: prefixes.update({p.layer: p}))

    def ce(scores):
        return float(F.cross_entropy(scores[0, :, valid].T.float(), label[valid]))

    losses = {"11": ce(full)}
    for action in ("off", "00"):
        scores = semantic_scores(model, image, resume_prefix=prefixes[20], actions={20: action})
        losses[action] = ce(scores)
    return losses


def fixed_policy(rows):
    valid = [row["ce"] for row in rows if row["valid_pixels"] > 0]
    if not valid or any(set(losses) != set(ACTIONS) or not all(math.isfinite(v) for v in losses.values())
                        for losses in valid):
        raise ValueError("Missing or nonfinite fixed-policy losses")
    averages = {key: mean(values[key] for values in valid) for key in ACTIONS}
    return dict(action=min(ACTIONS, key=averages.get), mean_ce=averages,
                used=len(valid), empty=len(rows) - len(valid))


def calibrate(model, train, indices, ids, output, identity):
    """Persist batches of 16 records. Recheck input bytes before reusing any batch."""
    rows = []
    for offset in range(0, len(ids), 16):
        batch = ids[offset:offset + 16]
        path = output / f"calibration_{offset:03d}.json"
        checksum = path.with_suffix(".sha256")
        sources = {}
        for sid in batch:
            pair = train.pairs[indices[sid]]
            sources[sid] = dict(image=file_sha(pair.image), label=file_sha(pair.label))
        if path.exists() and checksum.exists():
            saved = json.loads(path.read_bytes())
            if (file_sha(path) != checksum.read_text().strip() or saved["identity"] != identity
                    or saved["sources"] != sources or [row["id"] for row in saved["rows"]] != batch):
                raise ValueError(f"Calibration resume mismatch at {path}")
        else:
            start = time.perf_counter()
            data = []
            for sid in batch:
                sample = train[indices[sid]]
                image, label, box = center_crop(sample)
                losses = action_losses(model, image.cuda(), label.cuda())
                data.append(dict(id=sid, box=box, valid_pixels=int(label.ne(255).sum()), ce=losses))
            saved = dict(identity=identity, rows=data, sources=sources, seconds=time.perf_counter() - start)
            write_json(path, saved)
            temporary = path.with_suffix(".partial")
            temporary.write_text(file_sha(path) + "\n")
            temporary.replace(checksum)
        rows.extend(saved["rows"])
        if len(rows) % 128 == 0:
            print(f"{identity['job']} T4 {len(rows)}/{len(ids)}", flush=True)
    return fixed_policy(rows)
