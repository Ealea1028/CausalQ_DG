"""Recompute P02 smoke coverage and record the source-only release gate."""
import argparse
import json
import math
from pathlib import Path

from causalq.datasets.strict_source import load_membership, source_manifest_metadata
from causalq.runtime.identity import write_json
from causalq.runtime.input_stream import epoch_order
from causalq.runtime.v1224_views import requested_view
from tools.accept_v1224_p01 import PROJECT, digest, read_archive, require
from tools.run_v1224_p02 import CONFIG, JOBS, REIN_SHA, read_json, summarize, validate

SMOKE_SHA = "e2ca6f82d9e502c04970bd885507254c23764c07"
ACCEPTANCE = PROJECT / "docs/causalq_v1224/p02_smoke_acceptance.json"


def check_trace(t, sid, arm, train):
    expected = requested_view(arm, 0, t["cursor"], sid)
    require(t["sample_id"] == sid and expected == t["requested"], "Wrong input or draw")
    actual = t["actual"]
    require(actual == expected or (expected == "C" and actual == "P" and t["reason"] == "no_feasible_box"),
            "Unexpected substitution")
    if actual == "C":
        require(.5 <= t["overlap"] <= .8 and t["origins"][0] != t["origins"][1], "Invalid overlap")
    if actual == "F":
        require(t["donor"] in train and t["donor"] != sid and .1 <= t["strength"] <= .35, "Invalid donor")


def accept(folder):
    jobs = {f"{b}_{a}_s0": (b, a) for b, arms in JOBS.items() for a in arms}
    expected = {"SHA256SUMS", "report.json", "status.json", "run.log", "environment.txt",
                "context_preflight.json", "i0.json", "recipe.json"}
    expected.update(f"{j}/{n}" for j in jobs for n in ("identity.json", "summary.json", "train.jsonl"))
    files, checksum = read_archive(folder, expected, stem="p02_return")
    cfg = read_json(CONFIG)
    validate(cfg, read_json(ACCEPTANCE.parent / "p01_final_acceptance.json"))
    report = json.loads(files["report.json"])
    i0 = json.loads(files["i0.json"])
    require(json.loads(files["status.json"]) == dict(git_sha=SMOKE_SHA, exit_code=0)
            and report["git_sha"] == SMOKE_SHA and report["jobs"].keys() == jobs.keys()
            and report["target_data_accessed"] is False and report["formal_updates"] == 0
            and files["recipe.json"] == CONFIG.read_bytes().replace(b"\r\n", b"\n")
            and i0["matched_inputs_equal"] and len(i0["samples"]) == 8
            and i0["pipeline"][0]["scales"] == cfg["geometry"]["resize_slots"], "Wrong release")
    pre = json.loads(files["context_preflight.json"])
    require(len(pre["samples"]) == 128 and all(pre["counts"][a]["fallback_rate"] <= .05
                                               for a in ("I2", "I4", "I5")), "Preflight failed")
    ids, _ = load_membership()
    train = set(ids)
    order = epoch_order(len(ids), 0, 0)
    anchors = read_json(PROJECT / "docs/causalq_scs/p4_acceptance.json")["jobs"]
    accepted, geometry = {}, {}
    for job, (backbone, arm) in jobs.items():
        result = report["jobs"][job]
        ident = result["identity"]
        anchor = anchors[backbone + "_A4_s0"]["summary"]
        require(result == json.loads(files[job+"/summary.json"])
                and ident == json.loads(files[job+"/identity.json"])["identity"]
                and ident["job"] == job and ident["git_sha"] == SMOKE_SHA and ident["clean"]
                and ident["backbone"] == backbone and ident["arm"] == arm and ident["seed"] == 0
                and ident["recipe"] == cfg and ident["config_sha256"] == digest(files["recipe.json"])
                and ident["source"] == source_manifest_metadata() and ident["rein_sha"] == REIN_SHA
                and result["decoder_initial_sha256"] == anchor["decoder_initial_sha256"]
                and all(ident[k] == anchor["identity"][k] for k in ("runtime", "weight_files"))
                and all(result["files"][n] == digest(files[job+"/"+n]) for n in ("identity.json", "train.jsonl")),
                "Job provenance mismatch: "+job)
        rows = [json.loads(line) for line in files[job+"/train.jsonl"].splitlines()]
        replay = result["replay"]
        recomputed = summarize(rows, replay)
        require(all(result[k] == v for k, v in recomputed.items()) and replay["replay_steps"] == 10
                and all(math.isfinite(replay[k]) for k in ("max_parameter_diff", "max_loss_diff"))
                and result["peak_reserved_bytes"] < .9 * ident["gpu_bytes"], "Smoke gate: "+job)
        for row in rows:
            require(0 < row["grad_norm"] < math.inf and all(map(math.isfinite, row["losses"].values())),
                    "Invalid gradients or loss")
            for t in row["samples"]:
                cursor = t["cursor"]
                check_trace(t, ids[order[cursor]], arm, train)
                ref = (t["canvas_hw"], t["origins"][0], t["valid_hw"], t["flip"])
                require(geometry.setdefault(cursor, ref) == ref, "Reference geometry changed across arms")
        accepted[job] = dict(**recomputed, first_loss=rows[0]["loss"], last_loss=rows[-1]["loss"],
                             train_sha256=result["files"]["train.jsonl"])
    return dict(accepted=True, git_sha=SMOKE_SHA, archive_sha256=checksum, jobs=accepted,
                config_sha256=digest(files["recipe.json"]), pipeline=i0["pipeline"],
                environment={k: ident[k] for k in ("runtime", "gpu", "gpu_bytes", "python", "rein_sha")},
                source=source_manifest_metadata(), formal_updates=0, target_data_accessed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    write_json(ACCEPTANCE, accept(parser.parse_args().folder))
