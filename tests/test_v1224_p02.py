import pytest

from tools.run_v1224_p02 import CONFIG, PROJECT_ROOT, read_json, summarize, validate


def test_smoke_release_is_bounded():
    config = read_json(CONFIG)
    accepted = read_json(PROJECT_ROOT / "docs/causalq_v1224/p01_final_acceptance.json")
    validate(config, accepted)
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
    with pytest.raises(ValueError, match="fallback"):
        summarize(rows, replay)
