"""Run a released paired SCS ablation on one AutoDL vGPU."""

import argparse
from pathlib import Path
import sys

import torch

from causalq.runtime.identity import file_sha, write_json
from causalq.runtime.scs_evaluation import CROP, STRIDE, TILE_BATCH
from tools.evaluate_scs_confirmation import evaluate_locked
from tools.evaluate_scs_selected import CITY_SHA, SOURCE_IDS
from tools.probe_scs_rein_runtime import PROJECT_ROOT, REIN_SHA, git
from tools.run_scs_confirmation import run_training, select_on_gta5
from tools.train_scs_p4 import read_json


def paired_a4_initializations(config, seed0_jobs, confirmation_jobs):
    initial = {}
    for seed in config["seeds"]:
        digests = set()
        for name in config["backbones"]:
            job = f"{name}_A4_s{seed}"
            reference = seed0_jobs[job]["summary"] if seed == 0 else confirmation_jobs[job]
            digests.add(reference["decoder_initial_sha256"])
        if len(digests) != 1:
            raise ValueError(f"A4 decoder initialization differs between backbones at seed {seed}")
        initial[seed], = digests
    return initial


def run(args, *, release="ablation_a2_a5"):
    for root, sha in ((PROJECT_ROOT, args.expected_sha), (args.rein_root, REIN_SHA)):
        if git(root, "rev-parse", "HEAD") != sha or git(root, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError(f"Git identity differs at {root}")
    config_path = PROJECT_ROOT / "configs/scs" / f"{release}.json"
    config = read_json(config_path)
    references = PROJECT_ROOT / "docs/causalq_scs"
    training_reference = read_json(references / "p4_acceptance.json")
    confirmation = read_json(references / "confirmation_acceptance.json")
    target_reference_path = references / "confirmation_eval_acceptance.json"
    target_reference = read_json(target_reference_path)
    target_protocol = target_reference["protocol"]
    if (not confirmation["accepted"] or not target_reference["accepted"]
            or file_sha(SOURCE_IDS) != target_protocol["diagnostic_manifest_sha256"]):
        raise ValueError("Expected the accepted confirmation diagnostic manifest")
    initial = paired_a4_initializations(config, training_reference["jobs"], confirmation["jobs"])
    schedule_reference = confirmation["schedule"]
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "schedule.json"
    if not path.is_file():
        write_json(path, dict(git_sha=args.expected_sha, release=release, parallel=schedule_reference["parallel"],
                              confirmation_schedule=schedule_reference))
    schedule = read_json(path)
    if schedule["git_sha"] != args.expected_sha or schedule.get("release", "ablation_a2_a5") != release:
        raise ValueError("Existing schedule has a different release identity")
    training = run_training(args, config, schedule["parallel"], decoder_initial_by_seed=initial)
    selection = select_on_gta5(args, training)

    # Target data enters the pipeline only after the GTA5 selection is written.
    pins = {}
    for job, record in selection["jobs"].items():
        selected = record["selected"]
        if file_sha(selected["checkpoint"]) != selected["sha256"]:
            raise ValueError(f"Selected checkpoint SHA mismatch: {job}")
        pins[job] = dict(identity=training[job]["identity"], selected=selected)
    protocol = dict(git_sha=args.expected_sha, rein_sha=REIN_SHA, seeds=config["seeds"], arms=config["arms"],
                    ablation_config_sha256=file_sha(config_path),
                    confirmation_eval_acceptance_sha256=file_sha(target_reference_path),
                    training_git_sha=selection["protocol"]["git_sha"],
                    selection_sha256=file_sha(args.output / "source/selection.json"), target="Cityscapes val500",
                    city_manifest_sha256=CITY_SHA, city_input_sha256=target_protocol["city_input_sha256"],
                    runtime=selection["protocol"]["runtime"], python=sys.version, gpu=torch.cuda.get_device_name(),
                    crop=CROP, stride=STRIDE, tile_batch=TILE_BATCH, formal_optimizer_updates=0)
    eval_args = argparse.Namespace(**vars(args))
    eval_args.output = args.output / "eval"
    evaluate_locked(eval_args, pins, protocol, gradient_probe=config.get("diagnostic_gradient_probe", False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha", required=True)
    parser.add_argument("--release", default="ablation_a2_a5",
                        choices=("ablation_a2_a5", "ablation_a3", "ablation_a3_confirmation",
                                 "ablation_s0_s1", "ablation_s2", "ablation_positions", "ablation_layer_counts",
                                 "ablation_matched_budget", "ablation_capacity", "ablation_terminal"))
    for name in ("rein-root", "gta-root", "city-root", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    run(args, release=args.release)


if __name__ == "__main__":
    main()
