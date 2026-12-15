"""Evaluate the eight GTA5-locked confirmation checkpoints without training."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys

import torch

from causalq.datasets.strict_source import build_source_datasets
from causalq.runtime.hpi_target import NativeTargetDataset
from causalq.runtime.identity import file_sha, write_json
from causalq.runtime.scs_evaluation import CROP, STRIDE, TILE_BATCH
from tools.evaluate_scs_selected import CITY_IDS, CITY_SHA, SOURCE_IDS, diagnostics, target_job
from tools.evaluate_scs_source import make_models
from tools.probe_scs_rein_runtime import PROJECT_ROOT, REIN_SHA, git
from tools.train_scs_p4 import read_json


def city_input_sha256(files):
    return hashlib.sha256(json.dumps(files, separators=(",", ":")).encode("utf-8")).hexdigest()


def validate_pins(acceptance, config, training_root):
    source = acceptance["source_protocol"]
    expected = {f"{b}_{a}_s{s}": (b, a, s) for b in config["backbones"]
                for a in config["arms"] for s in config["seeds"]}
    if (not acceptance["accepted"] or source["target_data_accessed"] is not False
            or set(acceptance["jobs"]) != expected.keys()
            or acceptance["formal_updates"] != 40000 * len(expected)):
        raise ValueError("Incomplete source-only confirmation acceptance")
    for job, record in acceptance["jobs"].items():
        identity = record["identity"]
        selected = record["selected"]
        checkpoint = Path(selected["checkpoint"])
        pinned_path = training_root / job / f"source_candidate_{selected['step']:05d}.pt"
        if ((identity["backbone"], identity["arm"], identity["seed"]) != expected[job]
                or identity["git_sha"] != source["git_sha"]
                or identity["runtime"] != source["runtime"]
                or checkpoint != pinned_path or file_sha(checkpoint) != selected["sha256"]):
            raise ValueError(f"Selected checkpoint identity differs for {job}")
    return acceptance["jobs"]


def evaluation_runtime():
    runtime = dict(torch=str(torch.__version__), cuda=torch.version.cuda)
    for name in ("transformers", "mmcv", "mmengine", "mmdet", "mmseg"):
        runtime[name] = importlib.import_module(name).__version__
    return runtime


def evaluate_locked(args, pins, protocol, *, gradient_probe=False, intervention_images=0):
    if evaluation_runtime() != protocol["runtime"] or file_sha(CITY_IDS) != CITY_SHA:
        raise ValueError("Runtime or Cityscapes membership differs from the frozen protocol")
    args.output.mkdir(parents=True, exist_ok=True)
    city = NativeTargetDataset(args.city_root, CITY_IDS.read_text(encoding="ascii").splitlines())
    jobs = {}
    for job, record in pins.items():
        out = args.output / job
        out.mkdir(exist_ok=True)
        selected = record["selected"]
        model, = make_models(record["identity"], [(selected["step"], Path(selected["checkpoint"]))], args.rein_root)
        identity = dict(protocol=protocol, checkpoint_sha256=selected["sha256"])
        target = target_job(model, city, out, identity)
        if city_input_sha256(target.pop("files")) != protocol["city_input_sha256"]:
            raise ValueError(f"Cityscapes image/label payload differs from seed 0: {job}")
        jobs[job] = dict(seed=record["identity"]["seed"], checkpoint_sha256=selected["sha256"],
                         step=selected["step"], source_miou=selected["miou"], cityscapes=target)
        del model
        torch.cuda.empty_cache()
    write_json(args.output / "cityscapes.json", dict(ok=True, protocol=protocol, jobs=jobs))
    evaluate_source_diagnostics(args, pins, protocol, jobs,
                                gradient_probe=gradient_probe, intervention_images=intervention_images)


def evaluate_source_diagnostics(args, pins, protocol, jobs, *, gradient_probe=False, intervention_images=0):
    if evaluation_runtime() != protocol["runtime"]:
        raise ValueError("Runtime differs from the locked evaluation")
    holdout = build_source_datasets(args.gta_root, None, None)[1]
    ids = SOURCE_IDS.read_text(encoding="ascii").splitlines()
    if len(ids) != 128 or len(set(ids)) != 128 or set(ids) - {p.sample_id for p in holdout.pairs}:
        raise ValueError("Expected the same 128 diagnostic holdout images as seed 0")
    diagnostic_protocol = dict(protocol, diagnostic_manifest_sha256=file_sha(SOURCE_IDS),
                               diagnostic_intervention_images=intervention_images, diagnostic_gradient_probe=gradient_probe)
    if intervention_images:
        diagnostic_protocol["diagnostic_class_value_removal"] = True
    for job, record in pins.items():
        if record["identity"]["arm"] == "A0":
            jobs[job]["source_diagnostics"] = {"applicable": False, "reason": "No SCS query memory"}
            continue
        selected = record["selected"]
        model, = make_models(record["identity"], [(selected["step"], Path(selected["checkpoint"]))], args.rein_root)
        identity = dict(protocol=diagnostic_protocol, checkpoint_sha256=selected["sha256"])
        jobs[job]["source_diagnostics"] = diagnostics(model, holdout, ids, args.output / job, identity,
                                                      intervention_images=intervention_images, preview_images=0,
                                                      gradient_probe=gradient_probe,
                                                      include_class_removal=bool(intervention_images))
        del model
        torch.cuda.empty_cache()
    write_json(args.output / "report.json", dict(ok=True, protocol=diagnostic_protocol, jobs=jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha", required=True)
    for name in ("rein-root", "gta-root", "city-root", "training-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    for root, sha in ((PROJECT_ROOT, args.expected_sha), (args.rein_root, REIN_SHA)):
        if git(root, "rev-parse", "HEAD") != sha or git(root, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError(f"Git identity differs at {root}")
    acceptance_path = PROJECT_ROOT / "docs/causalq_scs/confirmation_acceptance.json"
    acceptance = read_json(acceptance_path)
    config = read_json(PROJECT_ROOT / "configs/scs/confirmation.json")
    pins = validate_pins(acceptance, config, args.training_root)
    protocol = dict(git_sha=args.expected_sha, rein_sha=REIN_SHA, seeds=config["seeds"],
                    confirmation_acceptance_sha256=file_sha(acceptance_path),
                    training_git_sha=acceptance["source_protocol"]["git_sha"],
                    selection_sha256=acceptance["selection_sha256"], target="Cityscapes val500",
                    city_manifest_sha256=CITY_SHA, city_input_sha256=acceptance["cityscapes_seed0_input_sha256"],
                    runtime=acceptance["source_protocol"]["runtime"], python=sys.version,
                    gpu=torch.cuda.get_device_name(), crop=CROP, stride=STRIDE,
                    tile_batch=TILE_BATCH, formal_optimizer_updates=0)
    evaluate_locked(args, pins, protocol)


if __name__ == "__main__":
    main()
