"""P02 paired GTA inputs. A cursor identifies one source, independent of batching."""

from copy import deepcopy

import numpy as np
import torch

from causalq.datasets.segmentation import IMAGENET_MEAN, IMAGENET_STD
from .input_stream import input_seed
from .scs_source import ReinPairedSource, format_crop
from .v1224_fourier import fourier_view
from .v1224_overlap import common_valid, overlap_regions, second_origin


# Equiprobable slots. The random draw is shared across recipes.
SLOTS = {"I0": "P", "I1": "F", "I2": "C", "I3": "PPF", "I4": "PPC", "I5": "PPFC"}
REIN_SCALES = (256, 307, 358, 409, 460, 512, 563, 614, 665, 716, 768, 819, 870, 921, 972, 1024)
# Keep the 16-way draw and all 13 usable slot indices unchanged. Remap
# the three narrowest canvases before the first crop, independent of arm.
GTA_SCALES = (409, 460, 512) + REIN_SCALES[3:]


def paired_pipeline(upstream):
    pipeline = deepcopy(upstream)
    if (tuple(pipeline[0]["scales"]) != REIN_SCALES or pipeline[0]["resize_type"] != "ResizeShortestEdge"
            or pipeline[0]["max_size"] != 2048 or tuple(pipeline[1]["crop_size"]) != (512, 512)):
        raise ValueError("Unexpected REIN resize/crop recipe")
    pipeline[0]["scales"] = list(GTA_SCALES)
    return pipeline


def requested_view(arm, seed, cursor, sid):
    draw = input_seed(seed, cursor, sid, "view_type")
    slots = SLOTS[arm]
    return slots[draw * len(slots) // (2**63 - 1)]


def reference_geometry(transforms, raw):
    resize, crop, flip = transforms
    resized = resize(raw)
    canvas, gt = resized["img"], resized["gt_seg_map"]
    h, w = gt.shape
    # Pass coordinates through the same RandomCrop, including its class-ratio retries.
    resized["seg_fields"].append("coordinates")
    resized["coordinates"] = np.arange(h*w, dtype=np.int32).reshape(h, w)
    result = crop(resized)
    origin = divmod(int(result.pop("coordinates")[0, 0]), w)
    result["seg_fields"].remove("coordinates")
    result = flip(result)
    flipped = bool(result["flip"])
    if flipped and result["flip_direction"] != "horizontal":
        raise ValueError("Unexpected REIN flip direction")
    return canvas, gt, origin, flipped, result["img"], result["gt_seg_map"]


class ViewSource(ReinPairedSource):
    def __init__(self, pairs, pipeline, *, arm, seed, start, stop):
        super().__init__(pairs, pipeline, seed=seed, start=start, stop=stop)
        if arm not in SLOTS or not 0 <= start < stop:
            raise ValueError("Unsupported P02 recipe or interval")
        self.arm = arm

    def __getitem__(self, index):
        cursor, position, raw = self._raw_sample(index)
        sid = self.pairs[position].sample_id
        requested = actual = requested_view(self.arm, self.seed, cursor, sid)
        trace = dict(cursor=cursor, sample_id=sid, requested=requested)
        state = np.random.get_state()
        try:
            np.random.seed(input_seed(self.seed, cursor, sid, "rein_geometry") % 2**32)
            canvas, gt, origin, flip, ref, label = reference_geometry(self.geometry.transforms, raw)
            h, w = label.shape
            other, target, second = ref, label, origin
            if requested == "C":
                rng = np.random.default_rng(input_seed(self.seed, cursor, sid, "context"))
                proposal = second_origin(gt.shape, origin, (h, w), rng)
                if proposal is None:
                    actual, trace["reason"] = "P", "no_feasible_box"
                else:
                    second = y, x = proposal
                    other, target = canvas[y:y+h, x:x+w], gt[y:y+h, x:x+w]
                    if flip:
                        other, target = other[:, ::-1], target[:, ::-1]
            if actual == "P":
                trace["photo_seed"] = input_seed(self.seed, cursor, sid, "rein_photometric") % 2**32
                np.random.seed(trace["photo_seed"])
                other = self.photo({"img": ref.copy()})["img"]
        finally:
            np.random.set_state(state)
        formatted = format_crop(ref, other, label)
        views = formatted["views"]
        if actual == "F":
            mixed, details = fourier_view(ref, self.pairs, position, self.seed, cursor)
            trace.update(details)
            views[1, :, :h, :w] = ((mixed - mixed.new_tensor(IMAGENET_MEAN)[:, None, None])
                                    / mixed.new_tensor(IMAGENET_STD)[:, None, None])
        labels = formatted["label"].repeat(2, 1, 1)
        labels[1, :h, :w] = torch.from_numpy(target.copy())
        patches = formatted["patch_valid"].repeat(2, 1)
        regions = overlap_regions(origin, second, (h, w), flip)
        i, j, k, l = regions[0]
        fraction = (k-i)*(l-j)/(h*w)
        if actual == "C" and not .5 <= fraction <= .8:
            raise ValueError("Invalid overlap")
        trace.update(actual=actual, canvas_hw=list(gt.shape), origins=[list(origin), list(second)],
                     valid_hw=[h, w], flip=flip, regions=regions, overlap=fraction,
                     common_pixels=int(common_valid(labels, regions).sum()),
                     supervised_pixels=labels.ne(255).sum((1, 2)).tolist())
        return dict(views=views, labels=labels, patch_valid=patches, read_visible=patches.clone(),
                    label_valid=labels.ne(255), trace=trace)


def collate_views(samples):
    return dict(trace=[item["trace"] for item in samples],
                **{key: torch.stack([item[key] for item in samples])
                   for key in ("views", "labels", "patch_valid", "read_visible", "label_valid")})
