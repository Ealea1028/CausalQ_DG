"""SCS single-scale sliding-window evaluation and source checkpoint selection."""

import math

import torch
from torch.nn import functional as F

from causalq.metrics.miou import MeanIoU
from causalq.models.scs_segmentor import fuse_terminal_scores, rein_pyramid


CROP = 512
STRIDE = 341
TILE_BATCH = 4


def slide_offsets(length: int, crop: int = CROP, stride: int = STRIDE) -> list[int]:
    if min(length, crop, stride) <= 0 or stride > crop:
        raise ValueError("Invalid sliding-window dimensions")
    last = max(length - crop, 0)
    return [min(index * stride, last) for index in range((last + stride - 1) // stride + 1)]


def accumulate_tiles(canvas, tiles, offsets):
    for tile, (top, left) in zip(tiles, offsets, strict=True):
        height, width = tile.shape[-2:]
        canvas[..., top:top + height, left:left + width].add_(tile)


@torch.inference_mode()
def slide_predictions(models, image, *, tile_batch: int = TILE_BATCH, amp: bool = True):
    """Reuse a shared frozen A0 backbone for every head in a tile batch."""
    height, width = image.shape[-2:]
    offsets = [(y, x) for y in slide_offsets(height) for x in slide_offsets(width)]
    tile_h, tile_w = min(height, CROP), min(width, CROP)
    pad_h, pad_w = CROP - tile_h, CROP - tile_w
    groups = {}
    for index, model in enumerate(models):
        groups.setdefault(model.backbone, []).append((index, model))
    scores = [image.new_zeros((19, height, width)) for _ in models]
    if pad_h or pad_w:
        grid = torch.arange(0, CROP, 16, device=image.device)
        valid = ((grid[:, None] < tile_h) & (grid[None, :] < tile_w)).flatten()
    else:
        valid = None
    for start in range(0, len(offsets), tile_batch):
        batch_offsets = offsets[start:start + tile_batch]
        tiles = torch.stack([image[:, y:y + tile_h, x:x + tile_w] for y, x in batch_offsets])
        if valid is not None:
            tiles = F.pad(tiles, (0, pad_w, 0, pad_h))
        batch_valid = None if valid is None else valid.expand(len(tiles), -1)
        meta = [{"img_shape": (CROP, CROP), "pad_shape": (CROP, CROP)} for _ in tiles]
        for backbone, heads in groups.items():
            with torch.autocast(image.device.type, dtype=torch.bfloat16, enabled=amp):
                features, _ = backbone(tiles, patch_valid=batch_valid)
            pyramid = rein_pyramid(features)
            for index, model in heads:
                prediction = model.head.predict((pyramid, model.query_embed.weight), meta, {})
                prediction = fuse_terminal_scores(model, prediction, features, patch_valid=batch_valid)
                accumulate_tiles(scores[index], prediction[:, :, :tile_h, :tile_w], batch_offsets)
    # For argmax at original geometry, each class has the same positive overlap count.
    if not all(torch.stack(torch.aminmax(score)).isfinite().all().item() for score in scores):
        raise RuntimeError("Nonfinite semantic scores during sliding inference")
    return [score.argmax(dim=0) for score in scores]


def confusion_on_device(predictions, label):
    valid = label != 255
    encoded = label[valid].long() * 19
    return torch.stack([
        torch.bincount(encoded + prediction[valid], minlength=19 * 19).reshape(19, 19)
        for prediction in predictions
    ])


def source_metrics(matrix):
    metric = MeanIoU()
    metric.confusion = matrix.to("cpu", dtype=torch.int64)
    scores = metric.compute()
    if not math.isfinite(scores["miou"]):
        raise ValueError("Holdout mIoU cannot be computed from an empty matrix")
    return dict(scores, confusion_matrix=metric.confusion.tolist(),
                valid_pixels=int(metric.confusion.sum()))


def select_source_checkpoint(rows):
    """Use unrounded holdout mIoU with earlier optimizer step as tie-break."""
    return max(rows, key=lambda row: (row["miou"], -row["step"]))
