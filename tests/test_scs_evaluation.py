from types import SimpleNamespace

import torch

from causalq.runtime import scs_evaluation as evaluation


def test_rein_sliding_grid_clamps_last_tile_and_leaves_no_gap():
    assert evaluation.slide_offsets(1024) == [0, 341, 512]
    assert evaluation.slide_offsets(2048) == [0, 341, 682, 1023, 1364, 1536]
    assert evaluation.slide_offsets(300) == [0]
    canvas = torch.zeros(1, 1024)
    starts = evaluation.slide_offsets(1024)
    evaluation.accumulate_tiles(canvas, torch.ones(len(starts), 1, 512), [(0, x) for x in starts])
    assert canvas.min() == 1 and canvas.max() == 2


def test_patch_crops_share_a0_features_and_predict_original_geometry(monkeypatch):
    monkeypatch.setattr(evaluation, "CROP", 32)
    monkeypatch.setattr(evaluation, "STRIDE", 21)
    monkeypatch.setattr(evaluation, "slide_offsets",
                        lambda n, impl=evaluation.slide_offsets: impl(n, 32, 21))
    monkeypatch.setattr(evaluation, "rein_pyramid", lambda x: x)
    calls = []

    def backbone(tiles, *, patch_valid):
        assert tiles.shape[-2:] == (32, 32)
        assert patch_valid.all()
        calls.append(len(tiles))
        return tiles, None

    class Head:
        def predict(self, inputs, meta, _):
            tiles, weight = inputs
            out = torch.zeros(len(tiles), 19, 32, 32)
            out[:, int(weight)] = 1
            return out

    models = [SimpleNamespace(backbone=backbone, head=Head(), query_embed=SimpleNamespace(weight=i))
              for i in (1, 2)]
    out = evaluation.slide_predictions(models, torch.ones(3, 25, 46), tile_batch=4, amp=False)
    assert calls == [2]
    assert all(item.shape == (25, 46) for item in out)
    assert (out[0] == 1).all() and (out[1] == 2).all()


def test_source_selection_uses_pooled_counts_and_earlier_step_for_ties():
    label = torch.tensor([[0, 1, 255]])
    predictions = [torch.tensor([[0, 1, 2]]), torch.tensor([[0, 0, 2]])]
    good, bad = [evaluation.source_metrics(x)
                 for x in evaluation.confusion_on_device(predictions, label)]
    assert good["miou"] == 1.0 and good["valid_pixels"] == bad["valid_pixels"] == 2
    assert bad["miou"] == 0.25
    selected = evaluation.select_source_checkpoint([
        {"step": 30000, **good}, {"step": 10000, **bad}, {"step": 20000, **good},
    ])
    assert selected["step"] == 20000
