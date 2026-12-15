"""Run paired source-only interventions on the six locked A4 checkpoints."""

import argparse
from pathlib import Path
import sys

import torch

from causalq.datasets.strict_source import build_source_datasets
from causalq.runtime.identity import file_sha, write_json
from tools.evaluate_scs_confirmation import evaluation_runtime
from tools.evaluate_scs_selected import INTERVENTION_IMAGES, SOURCE_IDS, SOURCE_SELECTION_SHA, diagnostics
from tools.evaluate_scs_source import make_models
from tools.probe_scs_rein_runtime import PROJECT_ROOT, REIN_SHA, git
from tools.train_scs_p4 import read_json


EVIDENCE = ("p4_acceptance", "p5_source_selection", "p5_selected_acceptance",
            "confirmation_acceptance", "confirmation_eval_acceptance")


def locked_a4_pins(evidence, backbones, runtime):
    p4, source, selected_eval, confirmation, confirmation_eval = (evidence[k] for k in EVIDENCE)
    if (not source["ok"] or source["protocol"]["target_data_accessed"] is not False
            or confirmation["source_protocol"]["target_data_accessed"] is not False
            or not all(d["accepted"] for d in (p4, selected_eval, confirmation, confirmation_eval))):
        raise ValueError("Expected accepted GTA5-only selections and evaluations")

    pins = {}
    for backbone in backbones:
        for seed in (0, 1, 2):
            job = f"{backbone}_A4_s{seed}"
            if seed == 0:
                selected = source["jobs"][job]["selected"]
                training = p4["jobs"][job]["summary"]
                target = selected_eval["jobs"][job]
                expected_sha = target["sha256"]
                producer = source["training_sha"]
                if training["candidate_sha256"][Path(selected["checkpoint"]).name] != selected["sha256"]:
                    raise ValueError(f"Seed-0 candidate digest differs: {job}")
            else:
                training = confirmation["jobs"][job]
                selected = training["selected"]
                target = confirmation_eval["jobs"][job]
                expected_sha = target["checkpoint_sha256"]
                producer = confirmation["source_protocol"]["git_sha"]
            identity = training["identity"]
            checkpoint = Path(selected["checkpoint"])
            if ((identity["backbone"], identity["arm"], identity["seed"]) != (backbone, "A4", seed)
                    or identity["runtime"] != runtime or identity["git_sha"] != producer
                    or identity["rein_sha"] != REIN_SHA or identity["source"]["target_data_accessed"] is not False
                    or checkpoint.parent.name != job or checkpoint.name != f"source_candidate_{selected['step']:05d}.pt"
                    or selected["step"] != target["step"] or selected["miou"] != target["source_miou"]
                    or selected["sha256"] != expected_sha or file_sha(checkpoint) != expected_sha):
                raise ValueError(f"Locked A4 identity differs: {job}")
            pins[job] = dict(identity=identity, selected=selected)
    return pins


def run(args):
    for root, sha in ((PROJECT_ROOT, args.expected_sha), (args.rein_root, REIN_SHA)):
        if git(root, "rev-parse", "HEAD") != sha or git(root, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError(f"Git identity differs at {root}")
    references = PROJECT_ROOT / "docs/causalq_scs"
    paths = {key: references / f"{key}.json" for key in EVIDENCE}
    hashes = {key: file_sha(path) for key, path in paths.items()}
    if hashes["p5_source_selection"] != SOURCE_SELECTION_SHA:
        raise ValueError("Seed-0 source selection digest differs")
    evidence = {key: read_json(path) for key, path in paths.items()}
    config = read_json(PROJECT_ROOT / "configs/scs/confirmation.json")
    runtime = evaluation_runtime()
    pins = locked_a4_pins(evidence, config["backbones"], runtime)

    manifest_hash = file_sha(SOURCE_IDS)
    seed0 = evidence["p5_selected_acceptance"]
    ids = SOURCE_IDS.read_text(encoding="ascii").splitlines()
    if manifest_hash != seed0["protocol"]["diagnostic_manifest_sha256"] or len(ids) != 128 or len(set(ids)) != 128:
        raise ValueError("Diagnostic manifest differs from the accepted GTA5 subset")
    ids = ids[:INTERVENTION_IMAGES]
    holdout = build_source_datasets(args.gta_root, None, None)[1]
    if set(ids) - {pair.sample_id for pair in holdout.pairs}:
        raise ValueError("Missing GTA5 intervention images")
    protocol = dict(git_sha=args.expected_sha, rein_sha=REIN_SHA, runtime=runtime, python=sys.version,
                    gpu=torch.cuda.get_device_name(), evidence_sha256=hashes, sample_ids=ids,
                    diagnostic_manifest_sha256=manifest_hash, crop=512,
                    views=["original", "photo1", "photo2", "photo3", "photo4"],
                    score="REIN semantic scores", utility="intervened minus full deterministic pixel CE",
                    formal_optimizer_updates=0, target_data_accessed=False)
    jobs = {}
    for name, pin in pins.items():
        selected = pin["selected"]
        identity = dict(protocol=protocol, checkpoint_sha256=selected["sha256"])
        out = args.output / name
        out.mkdir(parents=True, exist_ok=True)
        model, = make_models(pin["identity"], [(selected["step"], Path(selected["checkpoint"]))], args.rein_root)
        summary = diagnostics(model, holdout, ids, out, identity, intervention_images=len(ids),
                              preview_images=3, gradient_probe=True, include_class_removal=True)
        if summary["intervention_images"] != len(ids) or summary["query_gradient"] is None:
            raise ValueError(f"Incomplete interventions or gradient probe: {name}")
        jobs[name] = dict(checkpoint=selected, producer=pin["identity"]["git_sha"], diagnostics=summary)
        del model
        torch.cuda.empty_cache()
    write_json(args.output / "report.json", dict(ok=True, protocol=protocol, jobs=jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha", required=True)
    for name in ("rein-root", "gta-root", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
