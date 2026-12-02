from pathlib import Path

import pytest

from tools.run_scs_confirmation import choose_parallel, job_folder, jobs_for, validate_summaries


def test_confirmation_expands_only_two_new_paired_seeds():
    config = {"seeds": [1, 2], "arms": ["A0", "A4"], "backbones": ["d2", "d3"]}
    pairs = jobs_for(config)
    assert [(seed, arm) for seed, arm, _ in pairs] == [(1, "A0"), (1, "A4"), (2, "A0"), (2, "A4")]
    assert len({job_folder(Path("."), model, arm, seed)
                for seed, arm, models in pairs for model in models}) == 8


def test_schedule_requires_throughput_gain_and_memory_reserve():
    assert choose_parallel(120, 90, 16, 48)
    assert not choose_parallel(120, 116, 16, 48)
    assert not choose_parallel(120, 90, 44, 48)


def test_confirmation_summaries_keep_paired_initialization_and_provenance():
    config = {"seeds": [1, 2], "arms": ["A0", "A4"], "backbones": ["d2", "d3"],
              "training_config_sha256": "recipe"}
    p3 = {"models": [{"backbone": name, "weight_files": {name: name}} for name in config["backbones"]]}
    reports = {}
    for seed, arm, models in jobs_for(config):
        for model in models:
            name = job_folder(Path("."), model, arm, seed).name
            reports[name] = dict(identity=dict(
                git_sha="release", seed=seed, arm=arm, backbone=model, weight_files={model: model},
                config_sha256="recipe",
            ), completed_updates=40000, target_data_accessed=False, decoder_initial_sha256=f"init_{seed}")
    validate_summaries(reports, config, p3, "release")
    validate_summaries(reports, config, p3, "release", decoder_initial_by_seed={1: "init_1", 2: "init_2"})
    with pytest.raises(ValueError, match="paired A4 reference at seed 2"):
        validate_summaries(reports, config, p3, "release", decoder_initial_by_seed={1: "init_1", 2: "init_1"})
    reports["d3_A4_s1"]["decoder_initial_sha256"] = "wrong"
    with pytest.raises(ValueError, match="initialization"):
        validate_summaries(reports, config, p3, "release")
