from types import SimpleNamespace

import numpy as np
import pytest
import torch

from causalq.runtime.scs_source import ReinPairedSource
from causalq.runtime.v1224_views import SLOTS, ViewSource, collate_views, requested_view


class Geometry:
    def __init__(self):
        self.transforms = (lambda x: x, self.crop, self.flip)

    def __call__(self, raw):
        for transform in self.transforms:
            raw = transform(raw)
        return raw

    def crop(self, raw):
        start = np.random.randint(0, 6)
        for key in ["img", *raw["seg_fields"]]:
            raw[key] = raw[key][:, start:start+512]
        return raw

    def flip(self, raw):
        raw.update(flip=True, flip_direction="horizontal")
        for key in ["img", *raw["seg_fields"]]:
            raw[key] = raw[key][:, ::-1]
        return raw


@pytest.mark.parametrize("width", [512, 860])
def test_rein_reference_and_fallback(monkeypatch, width):
    def raw(self, index):
        mask = (np.indices((70, width)).sum(0) % 19).astype(np.uint8)
        mask[1] = 255
        return self.start + index, 0, dict(img=np.repeat(mask[:, :, None], 3, 2),
                                            gt_seg_map=mask, seg_fields=["gt_seg_map"])
    monkeypatch.setattr(ReinPairedSource, "_raw_sample", raw)
    kwargs = dict(pairs=[SimpleNamespace(sample_id="source")], pipeline=[], seed=1, start=9, stop=10)
    old, new = ReinPairedSource(**kwargs), ViewSource(arm="I0", **kwargs)
    for ds in (old, new):
        ds.geometry = Geometry()
        ds.photo = lambda r: {"img": r["img"] + np.random.randint(1, 5)}
    historical, p = old[0], new[0]
    assert torch.equal(historical["views"], p["views"])
    new.arm = "I2"
    c = new[0]
    assert torch.equal(historical["label"], c["labels"][0])
    assert torch.equal(historical["views"][0], c["views"][0])
    assert not c["label_valid"][:, 70:].any() and not c["read_visible"][:, 5*32:].any()
    assert c["trace"]["actual"] == ("C" if width > 512 else "P")
    if width == 512:
        assert torch.equal(p["views"], c["views"]) and c["trace"]["reason"]
    assert collate_views([p, c])["labels"].shape == (2, 2, 512, 512)


def test_absolute_stream_and_ratios():
    def segment(start, stop):
        return [requested_view("I5", 0, i, str(i % 13)) for i in range(start, stop)]
    values = segment(0, 12000)
    assert values == segment(0, 43) + segment(43, 12000)
    for kind in "PFC":
        assert abs(values.count(kind)/len(values) - SLOTS["I5"].count(kind)/4) < .02
    assert set(values[:16]) == set("PFC")
