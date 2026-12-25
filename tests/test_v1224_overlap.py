import numpy as np
import pytest
import torch

from causalq.runtime.v1224_overlap import common_valid, overlap_regions, second_origin


@pytest.mark.parametrize("flip", [False, True])
def test_shifted_crop_and_ignore(flip):
    canvas = (torch.arange(61)[:, None] + torch.arange(110)[None, :]) % 19
    canvas[8, 37] = 255
    origins = [(0, 0), (5, 22)]
    size = (50, 80)
    boxes = overlap_regions(*origins, size, flip)
    labels = torch.stack([canvas[y:y+50, x:x+80] for y, x in origins])
    if flip:
        labels = labels.flip(-1)
    assert common_valid(labels, boxes).sum() == 45 * 58 - 1
    labels[1] = (labels[1] + 1) % 19
    with pytest.raises(ValueError, match="Conflicting"):
        common_valid(labels, boxes)


def test_grid_boundaries_and_exhaustion():
    rng = np.random.default_rng(17)
    for origin in [(0, 0), (0, 388), (0, 155)]:
        y, x = second_origin((400, 900), origin, (400, 512), rng)
        d = abs(origin[1] - x)
        assert y == 0 and 0 <= x <= 388 and d % 16 == 0 and 103 <= d <= 256
    assert second_origin((512, 512), (0, 0), (512, 512), rng) is None
    assert second_origin((512, 615), (0, 0), (512, 512), rng) == (0, 103)
    y, x = second_origin((572, 572), (0, 0), (512, 512), rng)
    assert .5 <= (512-y)*(512-x)/512**2 <= .8
