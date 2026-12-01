import hashlib

import pytest

from tools.evaluate_scs_confirmation import city_input_sha256, validate_pins


def test_confirmation_pins_require_exact_job_coverage_and_payload(tmp_path):
    config = {"seeds": [1, 2], "arms": ["A0", "A4"], "backbones": ["d2", "d3"]}
    protocol = dict(git_sha="producer", runtime={"torch": "reference"}, target_data_accessed=False)
    jobs = {}
    for seed in config["seeds"]:
        for arm in config["arms"]:
            for backbone in config["backbones"]:
                name = f"{backbone}_{arm}_s{seed}"
                checkpoint = tmp_path / name / "source_candidate_40000.pt"
                checkpoint.parent.mkdir()
                checkpoint.write_bytes(name.encode())
                jobs[name] = dict(identity=dict(seed=seed, arm=arm, backbone=backbone, git_sha="producer",
                                                runtime=protocol["runtime"]),
                                  selected=dict(step=40000, checkpoint=str(checkpoint),
                                                sha256=hashlib.sha256(name.encode()).hexdigest()))
    acceptance = dict(accepted=True, source_protocol=protocol, formal_updates=320000, jobs=jobs)
    assert validate_pins(acceptance, config, tmp_path) == jobs
    changed = tmp_path / "d2_A0_s1" / "source_candidate_40000.pt"
    changed.write_bytes(b"wrong payload")
    with pytest.raises(ValueError, match="Selected checkpoint identity differs"):
        validate_pins(acceptance, config, tmp_path)


def test_city_input_digest_binds_image_label_hashes_and_order():
    files = [["im1", "pixels1", "labels1"], ["im2", "pixels2", "labels2"]]
    assert city_input_sha256(files) != city_input_sha256(files[::-1])
    assert city_input_sha256(files) != city_input_sha256([files[0], ["im2", "pixels2", "changed"]])
