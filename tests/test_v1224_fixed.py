import json

import pytest
import torch

from causalq.runtime.v1224_fixed import action_losses, calibration_ids, center_crop, fixed_policy
from tools.accept_v1224_p01 import PROJECT
from tools.accept_v1224_extension import check_pilot


def test_calibration_excludes_probe_fit_and_holdout():
    config = json.loads((PROJECT / "configs/v1224/p01_final.json").read_bytes())["t4"]
    train = (PROJECT / "manifests/gta5_source_train.txt").read_text().splitlines()
    val = (PROJECT / "manifests/gta5_source_val.txt").read_text().splitlines()
    ids = calibration_ids(train, val, config)
    assert len(ids) == 512 and ids[:3] == ["19638", "08681", "02937"]
    assert ids == calibration_ids(train[::-1], val, config)
    with pytest.raises(ValueError):
        calibration_ids(train, val + ids[:1], config)


def test_policy_is_image_weighted_ignores_empty_and_keeps_tie_order():
    rows = [dict(valid_pixels=4, ce={"off": 2, "00": 1, "11": 3}),
            dict(valid_pixels=1, ce={"off": 1, "00": 2, "11": 3}),
            dict(valid_pixels=0, ce=None)]
    policy = fixed_policy(rows)
    assert policy["action"] == "off" and policy["used"] == 2
    assert policy["mean_ce"] == {"off": 1.5, "00": 1.5, "11": 3}
    with pytest.raises(ValueError):
        fixed_policy(rows[2:])


def test_t4_center_and_empty_mask():
    sample = dict(image=torch.randn(3, 514, 520), label=torch.full((514, 520), 255))
    image, label, box = center_crop(sample)
    assert box == [1, 4, 513, 516] and image.shape == (1, 3, 512, 512)
    assert action_losses(None, image, label) is None


def test_pilot_rejects_mismatched_random_support():
    from collections import defaultdict
    masks = {"local": {"visible": 16}, "random_local": {"visible": 15}}
    item = dict(pixels=4, global_ce=1, layers={"20": masks, "24": masks})
    context = dict(classes={"0": item}, skipped=dict(missing_class=18, small_region=0, empty_mask=0))
    cost = dict(seconds=1, peak_bytes=1, reserved_bytes=2)
    row = dict(t2=dict(cost, result=context), t3=dict(cost, result=dict(classes={"0": {}})))
    with pytest.raises(ValueError, match="mask mismatch"):
        check_pilot(row, [4] + [0]*18, defaultdict(list))
