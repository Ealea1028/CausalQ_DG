from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from causalq.runtime.v1224_fourier import fourier_view, mix_rgb


def test_reconstruct_and_zero_phase():
    x = torch.rand(3, 13, 14)
    torch.testing.assert_close(mix_rgb(x, 1-x, 0)[0], x)
    assert not mix_rgb(torch.zeros_like(x), x, .25)[0].any()
    torch.testing.assert_close(mix_rgb(x, x * .5, .2)[0], .9 * x)


def test_independent_train_donor(tmp_path):
    source = SimpleNamespace(sample_id="a")
    donor = SimpleNamespace(sample_id="b", image=tmp_path / "b.png")
    Image.new("RGB", (12, 7), "white").save(donor.image)
    x = np.full((6, 5, 3), 50, np.uint8)
    a, trace = fourier_view(x, [source, donor], 0, 0, 7)
    b, repeat = fourier_view(x, [donor, source], 1, 0, 7)
    assert torch.equal(a, b) and trace == repeat
    assert trace["donor"] == "b" and .1 <= trace["strength"] <= .35
    assert trace["resize_wh"] == [5, 6] and trace["mean_abs_change"] > 0
    with pytest.raises(ValueError):
        fourier_view(x, [source], 0, 0, 7)
