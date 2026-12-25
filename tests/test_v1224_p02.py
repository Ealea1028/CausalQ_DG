import pytest

from tools import run_v1224_p02 as runner
from tools.run_v1224_p02 import CONFIG, PROJECT_ROOT, read_json, summarize, validate


def test_smoke_release_is_bounded():
    config = read_json(CONFIG)
    accepted = read_json(PROJECT_ROOT / "docs/causalq_v1224/p01_final_acceptance.json")
    validate(config, accepted)
    assert "I0" in config["jobs"]["dinov3_vitl16"]
    with pytest.raises(ValueError):
        validate(dict(config, geometry={}), accepted)
    for field, changed in [("formal_updates", 40000), ("smoke_updates", 40000),
                           ("target_data_accessed", True), ("jobs", {"other": ["I0"]})]:
        with pytest.raises(ValueError):
            validate({**config, field: changed}, accepted)
    with pytest.raises(ValueError):
        validate(config, dict(accepted, accepted=False))


def test_summary_excludes_replay_from_trajectory():
    rows = [dict(step=i+1, loss=.5, seconds=1., peak_allocated=1, peak_reserved=2,
                 skipped_views=0, decoder_calls=2,
                 samples=[dict(cursor=j, common_pixels=3, requested="C", actual="C")
                          for j in range(4*i, 4*i+4)]) for i in range(500)]
    replay = dict(inputs_equal=True, reloaded_two=True)
    report = summarize(rows, replay)
    assert report["views_per_s"] == 8 and report["decoder_calls"] == 1000
    assert report["counts"]["actual"] == {"C": 2000}
    for row in rows[:26]:
        for sample in row["samples"]:
            sample["actual"] = "P"
    with pytest.raises(ValueError, match="fallback 104/2000"):
        summarize(rows, replay)
    rows[25]["samples"] = [dict(s, actual="C") for s in rows[25]["samples"]]
    assert summarize(rows, replay)["counts"]["fallback_rate"] == .05
    with pytest.raises(ValueError, match="reload"):
        summarize(rows, dict(replay, inputs_equal=False))


def test_preflight_persists_counts_before_stopping(monkeypatch, tmp_path):
    def fake_views(*args, **kwargs):
        assert kwargs["arm"] == "I2"
        return [dict(trace=dict(requested="C", actual="P", cursor=i, sample_id=str(i), common_pixels=1))
                for i in range(kwargs["stop"])]
    monkeypatch.setattr(runner, "ViewSource", fake_views)
    with pytest.raises(ValueError, match="I2 C fallback 128/128"):
        runner.context_preflight([], [], tmp_path)
    counts = read_json(tmp_path / "context_preflight.json")["counts"]
    for arm in ("I4", "I5"):
        assert 0 < counts[arm]["fallback_c"] < 128
