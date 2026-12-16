"""Run a released paired SCS ablation on one AutoDL vGPU."""

import argparse
from pathlib import Path
import sys

import torch

from causalq.runtime.identity import file_sha, write_json
from causalq.runtime.scs_evaluation import CROP, STRIDE, TILE_BATCH, select_source_checkpoint, source_metrics
from tools.evaluate_scs_confirmation import city_input_sha256, evaluate_locked, evaluate_source_diagnostics
from tools.evaluate_scs_selected import CITY_IDS, CITY_SHA, SOURCE_IDS
from tools.probe_scs_rein_runtime import PROJECT_ROOT, REIN_SHA, git
from tools.run_scs_confirmation import run_training, select_on_gta5, validate_summaries
from tools.train_scs_p4 import read_json


TERMINAL_PRODUCER = "dadcd6ae373819deb212385c0699eb62f7d5d140"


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


def recover_terminal_source(output, config, p3, initial):
    training_path = output / "training.json"
    training = read_json(training_path)
    schedule = read_json(output / "schedule.json")
    selection = read_json(output / "source/selection.json")
    source = selection["protocol"]
    expected = {f"{b}_{a}_s{s}" for b in config["backbones"] for a in config["arms"] for s in config["seeds"]}
    jobs = training["jobs"]
    if (not selection["ok"] or selection["formal_optimizer_updates"] != 0
            or source["target_data_accessed"] is not False or source["rein_sha"] != REIN_SHA
            or source["git_sha"] != TERMINAL_PRODUCER or training["git_sha"] != TERMINAL_PRODUCER
            or training["schedule"] != schedule or schedule["git_sha"] != TERMINAL_PRODUCER
            or schedule["release"] != "ablation_terminal" or source["training_sha256"] != file_sha(training_path)
            or jobs.keys() != expected or selection["jobs"].keys() != expected):
        raise ValueError("Original terminal training or GTA5 selection identity differs")
    validate_summaries(jobs, config, p3, TERMINAL_PRODUCER, decoder_initial_by_seed=initial)
    for name, record in selection["jobs"].items():
        summary = jobs[name]
        identity = summary["identity"]
        candidates = record["candidates"]
        if (identity["recipe"] != config["recipes"][identity["arm"]]
                or identity["runtime"] != source["runtime"] or identity["rein_sha"] != REIN_SHA
                or record["images"] != 2497 or [c["step"] for c in candidates] != [10000, 20000, 30000, 40000]
                or {f"source_candidate_{c['step']:05d}.pt": c["sha256"] for c in candidates}
                != summary["candidate_sha256"]):
            raise ValueError(f"Original GTA5 candidate coverage differs: {name}")
        selected = record["selected"]
        if (selected != select_source_checkpoint(candidates)
                or Path(selected["checkpoint"]) != output / name / f"source_candidate_{selected['step']:05d}.pt"):
            raise ValueError(f"Original GTA5 checkpoint lock differs: {name}")
    return jobs, selection


def recover_terminal_city(output, pins, protocol):
    path = output / "cityscapes.json"
    city = read_json(path)
    original = dict(protocol, git_sha=TERMINAL_PRODUCER)
    if (not city["ok"] or city["protocol"] != original or city["jobs"].keys() != pins.keys()
            or file_sha(CITY_IDS) != CITY_SHA):
        raise ValueError("Original Cityscapes evaluation identity differs")
    ids = CITY_IDS.read_text(encoding="ascii").splitlines()
    for name, row in city["jobs"].items():
        selected = pins[name]["selected"]
        progress = read_json(output / name / "city_progress.json")
        files = progress["files"]
        matrix = torch.tensor(progress["confusion"])
        if (progress["identity"] != dict(protocol=original, checkpoint_sha256=selected["sha256"])
                or progress["images"] != len(ids) or [entry[0] for entry in files] != ids
                or city_input_sha256(files) != original["city_input_sha256"]
                or matrix.shape != (19, 19) or matrix.dtype != torch.int64 or (matrix < 0).any()
                or row != dict(seed=pins[name]["identity"]["seed"], checkpoint_sha256=selected["sha256"],
                               step=selected["step"], source_miou=selected["miou"],
                               cityscapes=dict(images=len(ids), **source_metrics(matrix)))):
            raise ValueError(f"Original Cityscapes result or progress differs: {name}")
    return city["jobs"], dict(protocol, cityscapes_git_sha=TERMINAL_PRODUCER, cityscapes_report_sha256=file_sha(path))


def run(args, *, release="ablation_a2_a5", recover_terminal_diagnostics=False):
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
    if recover_terminal_diagnostics:
        if release != "ablation_terminal":
            raise ValueError("Recovery is only released for the terminal diagnostic failure")
        training, selection = recover_terminal_source(
            args.output, config, read_json(references / "p3_acceptance.json"), initial,
        )
    else:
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
    gradient_probe = config.get("diagnostic_gradient_probe", False)
    if recover_terminal_diagnostics:
        jobs, protocol = recover_terminal_city(eval_args.output, pins, protocol)
        print("Reusing completed GTA5 selection and Cityscapes results; running source diagnostics only", flush=True)
        evaluate_source_diagnostics(eval_args, pins, protocol, jobs, gradient_probe=gradient_probe)
    else:
        options = {"gradient_probe": gradient_probe}
        if "diagnostic_intervention_images" in config:
            options["intervention_images"] = config["diagnostic_intervention_images"]
        evaluate_locked(eval_args, pins, protocol, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha", required=True)
    parser.add_argument("--recover-terminal-diagnostics", action="store_true")
    parser.add_argument("--release", default="ablation_a2_a5",
                        choices=("ablation_a2_a5", "ablation_a3", "ablation_a3_confirmation",
                                 "ablation_s0_s1", "ablation_s2", "ablation_positions", "ablation_layer_counts",
                                 "ablation_matched_budget", "ablation_capacity", "ablation_terminal",
                                 "ablation_vpt", "ablation_vpt_confirmation",
                                 "ablation_cqe", "ablation_cqe_confirmation"))
    for name in ("rein-root", "gta-root", "city-root", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    run(args, release=args.release, recover_terminal_diagnostics=args.recover_terminal_diagnostics)


if __name__ == "__main__":
    main()
