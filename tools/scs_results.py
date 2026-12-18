"""Join the accepted SCS training, source selection, and locked evaluation metadata."""

import json
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1] / "docs/causalq_scs"
RUNS = PurePosixPath("/root/autodl-tmp/outputs/CausalQ_DG")
STEPS = (10000, 20000, 30000, 40000)


def accepted_runs():
    def load(name):
        data = json.loads((ROOT / (name + ".json")).read_bytes())
        if not data.get("accepted", data.get("ok", False)):
            raise ValueError(f"Unaccepted evidence: {name}")
        return data

    runs = {}

    def add(name, train, selection, evaluation, diagnostics, performance, evidence):
        identity = train["identity"]
        locked = selection["selected"]
        candidates = selection.get("candidates", selection.get("candidate_scores"))
        best = max(candidates, key=lambda row: (row["miou"], -row["step"]))
        path = PurePosixPath(locked["checkpoint"])
        if (name in runs or name != f"{identity['backbone']}_{identity['arm']}_s{identity['seed']}"
                or identity["source"]["target_data_accessed"] is not False
                or path.parent.parent.parent != RUNS or path.parent.name != name
                or not path.parent.parent.name.startswith("scs_")
                or not path.parent.parent.name.endswith("_" + identity["git_sha"][:7])
                or path.name != f"source_candidate_{locked['step']:05d}.pt"
                or sorted(row["step"] for row in candidates) != list(STEPS)
                or any(best[key] != locked[key] for key in ("step", "sha256", "miou"))
                or evaluation.get("checkpoint_sha256", evaluation.get("sha256", locked["sha256"])) != locked["sha256"]
                or evaluation["cityscapes"]["images"] != 500):
            raise ValueError(f"Invalid GTA5 checkpoint pin: {name}")
        runs[name] = dict(identity=identity, selected=locked, cityscapes=evaluation["cityscapes"],
                          diagnostics=diagnostics, performance=performance, evidence=evidence)

    source = load("p5_source_selection")
    targets = load("p5_selected_acceptance")["jobs"]
    for name, row in load("p4_acceptance")["jobs"].items():
        target = targets[name]
        add(name, row["summary"], source["jobs"][name], target, target["diagnostics"],
            dict(median_source_images_per_s=row["median_source_images_per_s"],
                 peak_reserved_bytes=int(row["max_reserved_gib"] * 2**30)), "p5_selected_acceptance")
    targets = load("confirmation_eval_acceptance")["jobs"]
    for name, row in load("confirmation_acceptance")["jobs"].items():
        target = targets[name]
        add(name, row, row, target, target["source_diagnostics"], {}, "confirmation_eval_acceptance")
    for path in sorted(ROOT.glob("ablation_*_acceptance.json")):
        data = load(path.stem)
        if data["source_protocol"]["target_data_accessed"] is not False:
            raise ValueError(f"Expected source-only selection in {path}")
        for name, row in data["jobs"].items():
            add(name, row, row, row, row["source_diagnostics"], row["performance"], path.stem)
    return dict(sorted(runs.items()))
