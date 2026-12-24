import pytest
import torch

from causalq.models.scs import SCSConfig, SCSInjector
from causalq.runtime.v1224_context import context_masks


def test_read_visibility_is_independent_of_write_support():
    torch.manual_seed(10)
    model = SCSInjector(SCSConfig(8, 4, 3, 2, 2, (1,)))
    torch.nn.init.normal_(model.bridges["1"].up.weight)
    patches = torch.randn(1, 4, 8)
    valid = torch.tensor([[True, True, True, False]])
    visible = torch.tensor([[True, False, False, True]])
    result, _ = model(1, patches, patch_valid=valid, read_visible=visible)
    expected, _ = model(1, patches, patch_valid=valid, read_visible=visible & valid)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(result[:, 3], patches[:, 3])
    assert not torch.equal(result[:, 1], patches[:, 1])
    with pytest.raises(ValueError, match="visible"):
        model(1, patches, patch_valid=valid, read_visible=~valid)


def test_context_threshold_and_matched_masks():
    label = torch.zeros(8, 8, dtype=torch.long)
    label[0, :2] = 1
    label[2, 2] = 2
    label[4:, 4:] = 255
    masks, reason = context_masks(label, 1, "image", patch=2)
    assert reason is None and int(masks["remove_bg"].sum()) == 1
    assert int(masks["local"].sum()) == 4
    for key in ("local", "remove_fg", "remove_bg"):
        assert masks[key].sum() == masks["random_" + key].sum()
    assert context_masks(label, 2, "image", patch=2)[1] == "small_region"
    assert context_masks(label, 3, "image", patch=2)[1] == "missing_class"
