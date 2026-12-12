from argparse import Namespace

import pytest

from causalq.models.scs import SCSConfig
from causalq.runtime.identity import file_sha, write_json
from tools import run_scs_ablation
from tools.run_scs_confirmation import jobs_for
from tools.train_scs_p4 import PROJECT_ROOT, read_json, released_recipe


def test_ablation_releases_only_the_four_paired_seed_zero_jobs(tmp_path):
    source = PROJECT_ROOT / "configs/scs"
    for name in ("p4_seed0.json", "confirmation.json", "ablation_a2_a5.json", "ablation_a3.json",
                 "ablation_a3_confirmation.json", "ablation_s0_s1.json", "ablation_s2.json"):
        # Use the Git LF bytes pinned by the AutoDL release on every local OS.
        (tmp_path / name).write_bytes((source / name).read_bytes().replace(b"\r\n", b"\n"))
    base_path = tmp_path / "p4_seed0.json"
    base = read_json(base_path)
    release = read_json(tmp_path / "ablation_a2_a5.json")
    assert len(release["backbones"]) == 2
    assert [(seed, arm) for seed, arm, _ in jobs_for(release)] == [(0, "A2"), (0, "A5")]
    a3_confirmation = read_json(tmp_path / "ablation_a3_confirmation.json")
    assert [(seed, arm, models) for seed, arm, models in jobs_for(a3_confirmation)] == [
        (1, "A3", tuple(release["backbones"])), (2, "A3", tuple(release["backbones"])),
    ]

    a4 = base["arms"]["A4"]
    for backbone in release["backbones"]:
        a2 = released_recipe(base_path, base, "A2", backbone, 0)
        a5 = released_recipe(base_path, base, "A5", backbone, 0)
        assert a2 == dict(a4, layers=[a4["layers"][-1]])
        assert a5 == dict(a4, aux_weight=0.0)
        assert released_recipe(base_path, base, "A4", backbone, 0) == a4
        assert released_recipe(base_path, base, "A4", backbone, 1) == a4
        a3 = released_recipe(base_path, base, "A3", backbone, 0)
        assert a3 == dict(a4, read_enabled=False)
        assert SCSConfig.from_recipe(a3).parameter_count == 1_128_448
        for seed in (1, 2):
            assert released_recipe(base_path, base, "A3", backbone, seed) == a3
        s0 = released_recipe(base_path, base, "S0", backbone, 0)
        s1 = released_recipe(base_path, base, "S1", backbone, 0)
        assert s1 == dict(a4, query_sharing="shared", aux_mode="all_selected_mean")
        assert s0 == dict(s1, query_sharing="independent")
        s2 = released_recipe(base_path, base, "S2", backbone, 0)
        assert s2 == dict(s1, attention_sharing="independent")
        assert SCSConfig.from_recipe(s0).parameter_count == 1_208_832
        assert SCSConfig.from_recipe(s1).parameter_count == 1_194_240
        assert SCSConfig.from_recipe(s2).parameter_count == 1_587_456
        for arm, seed in (("A2", 1), ("A5", 2), ("A3", 3), ("S0", 1), ("S1", 2), ("S2", 1)):
            with pytest.raises(ValueError, match="not released"):
                released_recipe(base_path, base, arm, backbone, seed)

    assert SCSConfig(selected_layers=(24,)).parameter_count == 400896
    assert SCSConfig().parameter_count == 1194240
    base_path.write_bytes(base_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="not released"):
        released_recipe(base_path, base, "A5", release["backbones"][0], 0)
    recipe_path = tmp_path / "ablation_a3.json"
    recipe_path.write_bytes(recipe_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="differs from the confirmation pin"):
        released_recipe(base_path, base, "A3", release["backbones"][0], 1)


def test_position_release_changes_only_the_layers_and_reuses_a4(tmp_path):
    source = PROJECT_ROOT / "configs/scs"
    for name in ("p4_seed0.json", "ablation_positions.json"):
        (tmp_path / name).write_bytes((source / name).read_bytes().replace(b"\r\n", b"\n"))
    base_path = tmp_path / "p4_seed0.json"
    base = read_json(base_path)
    reference = base["arms"]["A4"]
    reference_config = SCSConfig.from_recipe(reference)
    release = read_json(tmp_path / "ablation_positions.json")
    expected = {"L_shallow": [3, 6, 9, 12], "L_uniform": [6, 12, 18, 24], "L_late": [18, 20, 22, 24]}
    assert release["arms"] == list(expected)
    assert sum(len(backbones) for _, _, backbones in jobs_for(release)) == 6
    assert reference_config.selected_layers == (12, 16, 20, 24)
    for seed, arm, backbones in jobs_for(release):
        assert seed == 0
        for backbone in backbones:
            recipe = released_recipe(base_path, base, arm, backbone, seed)
            assert recipe == dict(reference, layers=expected[arm])
            model = SCSConfig.from_recipe(recipe)
            assert model.aux_mode == "last_selected"
            assert model.parameter_count == reference_config.parameter_count == 1_194_240
            with pytest.raises(ValueError, match="not released"):
                released_recipe(base_path, base, arm, backbone, 1)


def test_fixed_width_layer_counts_reuse_a2_and_a4(tmp_path):
    source = PROJECT_ROOT / "configs/scs"
    for name in ("p4_seed0.json", "ablation_layer_counts.json"):
        (tmp_path / name).write_bytes((source / name).read_bytes().replace(b"\r\n", b"\n"))
    base_path = tmp_path / "p4_seed0.json"
    base = read_json(base_path)
    release = read_json(tmp_path / "ablation_layer_counts.json")
    expected = {
        "L_j2": ([12, 24], 665_344),
        "L_j6": ([4, 8, 12, 16, 20, 24], 1_723_136),
        "L_j24": (list(range(1, 25)), 6_483_200),
    }
    assert release["arms"] == list(expected)
    assert sum(len(backbones) for _, _, backbones in jobs_for(release)) == 6
    assert base["arms"]["A2"]["layers"] == [24]
    assert base["arms"]["A4"]["layers"] == [12, 16, 20, 24]
    for seed, arm, backbones in jobs_for(release):
        assert seed == 0
        layers, parameters = expected[arm]
        for backbone in backbones:
            recipe = released_recipe(base_path, base, arm, backbone, seed)
            assert recipe == dict(base["arms"]["A4"], layers=layers)
            config = SCSConfig.from_recipe(recipe)
            assert config.bottleneck_dim == 128 and config.parameter_count == parameters
            with pytest.raises(ValueError, match="not released"):
                released_recipe(base_path, base, arm, backbone, 1)


def test_matched_budget_release_keeps_fixed_width_layer_sets(tmp_path):
    source = PROJECT_ROOT / "configs/scs"
    for name in ("p4_seed0.json", "ablation_layer_counts.json", "ablation_matched_budget.json"):
        (tmp_path / name).write_bytes((source / name).read_bytes().replace(b"\r\n", b"\n"))
    base_path = tmp_path / "p4_seed0.json"
    base = read_json(base_path)
    fixed = read_json(tmp_path / "ablation_layer_counts.json")["recipes"]
    release = read_json(tmp_path / "ablation_matched_budget.json")
    expected = {
        "L_b1": (base["arms"]["A2"], 276, 1_188_848),
        "L_b2": (fixed["L_j2"], 204, 1_181_992),
        "L_b6": (fixed["L_j6"], 88, 1_160_336),
    }
    reference = SCSConfig.from_recipe(base["arms"]["A4"])
    assert reference.parameter_count == 1_194_240
    assert release["arms"] == list(expected)
    assert sum(len(backbones) for _, _, backbones in jobs_for(release)) == 6
    for seed, arm, backbones in jobs_for(release):
        assert seed == 0
        original, width, parameters = expected[arm]
        for backbone in backbones:
            recipe = released_recipe(base_path, base, arm, backbone, seed)
            assert recipe == dict(original, bottleneck_dim=width)
            config = SCSConfig.from_recipe(recipe)
            assert config.bottleneck_dim == width and config.num_heads == reference.num_heads == 4
            assert config.parameter_count == parameters
            with pytest.raises(ValueError, match="not released"):
                released_recipe(base_path, base, arm, backbone, 1)


def test_capacity_release_changes_one_setting_at_a_time(tmp_path):
    source = PROJECT_ROOT / "configs/scs"
    for name in ("p4_seed0.json", "ablation_capacity.json"):
        (tmp_path / name).write_bytes((source / name).read_bytes().replace(b"\r\n", b"\n"))
    base_path = tmp_path / "p4_seed0.json"
    base = read_json(base_path)
    release = read_json(tmp_path / "ablation_capacity.json")
    expected = {
        "P_d64": ("bottleneck_dim", 64, 568_448),
        "P_d96": ("bottleneck_dim", 96, 873_152),
        "P_r1": ("queries_per_class", 1, 1_191_808),
        "P_r4": ("queries_per_class", 4, 1_199_104),
    }
    assert release["arms"] == list(expected)
    assert sum(len(backbones) for _, _, backbones in jobs_for(release)) == 8
    for seed, arm, backbones in jobs_for(release):
        assert seed == 0
        key, value, parameters = expected[arm]
        for backbone in backbones:
            recipe = released_recipe(base_path, base, arm, backbone, seed)
            assert recipe == dict(base["arms"]["A4"], **{key: value})
            config = SCSConfig.from_recipe(recipe)
            assert getattr(config, key) == value and config.parameter_count == parameters
            with pytest.raises(ValueError, match="not released"):
                released_recipe(base_path, base, arm, backbone, 1)


@pytest.mark.parametrize("corrupt_checkpoint", [False, True])
@pytest.mark.parametrize(("release", "arms", "seeds"), [
    ("ablation_a2_a5", ["A2", "A5"], [0]), ("ablation_a3", ["A3"], [0]),
    ("ablation_a3_confirmation", ["A3"], [1, 2]), ("ablation_s0_s1", ["S0", "S1"], [0]),
    ("ablation_s2", ["S2"], [0]),
    ("ablation_positions", ["L_shallow", "L_uniform", "L_late"], [0]),
    ("ablation_layer_counts", ["L_j2", "L_j6", "L_j24"], [0]),
    ("ablation_matched_budget", ["L_b1", "L_b2", "L_b6"], [0]),
    ("ablation_capacity", ["P_d64", "P_d96", "P_r1", "P_r4"], [0]),
    ("ablation_terminal", ["A1", "A1_budget"], [0]),
])
def test_ablation_opens_target_after_persisting_source_selection(
    tmp_path, monkeypatch, corrupt_checkpoint, release, arms, seeds,
):
    args = Namespace(expected_sha=run_scs_ablation.REIN_SHA, rein_root=tmp_path / "rein",
                     gta_root=tmp_path / "gta", city_root=tmp_path / "city", output=tmp_path / "run")
    ids = tmp_path / "source_ids.txt"
    ids.write_bytes(run_scs_ablation.SOURCE_IDS.read_bytes().replace(b"\r\n", b"\n"))
    monkeypatch.setattr(run_scs_ablation, "SOURCE_IDS", ids)
    monkeypatch.setattr(run_scs_ablation, "git", lambda _, command, *_flags:
                        args.expected_sha if command == "rev-parse" else "")
    monkeypatch.setattr(run_scs_ablation.torch.cuda, "get_device_name", lambda: "test GPU")
    job = f"dinov2_vitl14_hpi_p16_{arms[0]}_s{seeds[0]}"
    identity = dict(seed=seeds[0], arm=arms[0])
    calls = []

    def train(run_args, config, parallel, *, decoder_initial_by_seed):
        assert run_args is args and config["arms"] == arms and config["seeds"] == seeds
        assert parallel and set(decoder_initial_by_seed) == set(seeds)
        assert len(set(decoder_initial_by_seed.values())) == len(seeds)
        assert all(len(digest) == 64 for digest in decoder_initial_by_seed.values())
        calls.append("train")
        return {job: {"identity": identity}}

    selection_path = args.output / "source/selection.json"

    def select(run_args, training):
        assert run_args is args and training[job]["identity"] == identity
        calls.append("select")
        checkpoint = args.output / "source_candidate_40000.pt"
        checkpoint.write_bytes(b"state")
        selected = dict(checkpoint=str(checkpoint), sha256=file_sha(checkpoint), step=40000)
        report = dict(jobs={job: {"selected": selected}},
                      protocol=dict(git_sha=args.expected_sha, runtime={"torch": "test"}))
        write_json(selection_path, report)
        if corrupt_checkpoint:
            checkpoint.write_bytes(b"changed")
        return report

    def evaluate(eval_args, pins, protocol, *, gradient_probe):
        assert eval_args.output == args.output / "eval" and eval_args.city_root == args.city_root
        assert pins[job]["identity"] == identity
        assert protocol["selection_sha256"] == file_sha(selection_path)
        assert gradient_probe == (release in ("ablation_s0_s1", "ablation_s2", "ablation_positions",
                                              "ablation_layer_counts", "ablation_matched_budget", "ablation_capacity"))
        calls.append("target")

    monkeypatch.setattr(run_scs_ablation, "run_training", train)
    monkeypatch.setattr(run_scs_ablation, "select_on_gta5", select)
    monkeypatch.setattr(run_scs_ablation, "evaluate_locked", evaluate)
    if corrupt_checkpoint:
        with pytest.raises(ValueError, match="Selected checkpoint SHA mismatch"):
            run_scs_ablation.run(args, release=release)
        assert calls == ["train", "select"]
    else:
        run_scs_ablation.run(args, release=release)
        assert calls == ["train", "select", "target"]
