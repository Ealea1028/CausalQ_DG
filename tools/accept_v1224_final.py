"""Verify the last P01 return and pair the three intervention archives."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

from causalq.datasets.strict_source import load_membership
from causalq.runtime.v1224_fixed import ACTIONS, calibration_ids, fixed_policy
from tools.accept_v1224_extension import DOCS, check_pilot, merged_rows
from tools.accept_v1224_p01 import MANIFEST, PROJECT, digest, read_archive, require

SHA = "5cbd20f018ef1e51e9097cff98c9e584846278c7"


def compare(views, action, view):
    region = "overlap" if view == "C" else "full"

    def losses(name):
        records = views[name]["layers"]["20"]["actions"]
        return {key: records[key][region]["ce"] for key in ACTIONS}

    ref, dest = losses("reference"), losses(view)
    chosen = min(ref, key=ref.get)
    oracle = min(dest, key=dest.get)
    return dict(fixed=dest[action], oracle=dest[oracle], transfer=dest[chosen],
                oracle_gain=dest[action] - dest[oracle], transfer_gain=dest[action] - dest[chosen],
                switched=chosen != oracle)


def accept(folder):
    config = (PROJECT / "configs/v1224/p01_final.json").read_bytes().replace(b"\r\n", b"\n")
    recipe = json.loads(config)
    train, val = load_membership()
    calibration = calibration_ids(train, val, recipe["t4"])
    jobs = json.loads((DOCS / "p01_16_acceptance.json").read_bytes())["weights"]
    ids = MANIFEST.read_text().splitlines()[16:]
    paths = {f"{job}/{sid}.json" for job in jobs for sid in ids}
    blocks = {f"{job}/t4/calibration_{i:03d}.json" for job in jobs for i in range(0, 512, 16)}
    common = {"SHA256SUMS", "status.json", "protocol.json", "recipe.json", "report.json",
              "environment.txt", "run.log"} | {f"{job}/weights.json" for job in jobs}
    files, checksum = read_archive(folder / "final", common | paths | blocks)
    protocol = json.loads(files["protocol.json"])
    report = json.loads(files["report.json"])
    require(json.loads(files["status.json"]) == dict(git_sha=SHA, exit_code=0)
            and files["recipe.json"] == config and protocol["config_sha256"] == digest(config)
            and protocol["git_sha"] == SHA and protocol["sample_ids"] == ids
            and protocol["extension_archive"] == recipe["extension_archive_sha256"]
            and protocol["calibration_ids_sha256"] == recipe["t4"]["ids_sha256"]
            and protocol["manifest_sha256"] == digest(MANIFEST.read_bytes())
            and protocol["formal_optimizer_updates"] == 0 and protocol["target_data_accessed"] is False
            and report["ok"] and report["protocol"] == protocol
            and report["counts"] == dict(t2=672, t3=672, t4=3072)
            and report["records"] == {key: digest(files[key]) for key in paths | blocks}, "Invalid return")
    sources, policies = {}, {}
    for job, weight in jobs.items():
        state = json.loads(files[f"{job}/weights.json"])
        require(state["before"] == state["after"] == weight["model_sha256"], "Weights changed")
        rows = []
        for offset in range(0, 512, 16):
            block = json.loads(files[f"{job}/t4/calibration_{offset:03d}.json"])
            expected = calibration[offset:offset + 16]
            require(block["identity"] == dict(job=job, weights=state["before"], git_sha=SHA,
                    checkpoint=weight["checkpoint_sha256"], config_sha256=digest(config))
                    and [r["id"] for r in block["rows"]] == expected
                    and set(block["sources"]) == set(expected), "Calibration identity mismatch")
            for r in block["rows"]:
                source = (block["sources"][r["id"]], r["box"], r["valid_pixels"])
                require(sources.setdefault(r["id"], source) == source and 0 < r["valid_pixels"] <= 512**2,
                        "Calibration input differs")
            rows.extend(block["rows"])
        policies[job] = fixed_policy(rows)
    require(policies == report["fixed_policies"], "Fixed action selection differs")
    paired = defaultdict(list)
    checks = defaultdict(list)
    effects = defaultdict(list)
    for job, sid, pos, diag, old, prior, _, archive in merged_rows(folder):
        require(archive == protocol["extension_archive"] and protocol["runtime"] == prior["runtime"]
                and protocol["rein_sha"] == prior["rein_sha"], "Previous run mismatch")
        row = old if pos < 16 else json.loads(files[f"{job}/{sid}.json"])
        if pos >= 16:
            require(row["identity"] == dict(old["identity"], protocol=protocol) and row["trace"] == old["trace"],
                    f"Unpaired source data {job}/{sid}")
        areas = diag["t1"]["reference"]["layers"]["20"]["actions"]["11"]["full"]["confusion"]
        check_pilot(row, list(map(sum, areas)), checks)
        backbone = job.split("_A4_")[0]
        group = "first16" if pos < 16 else "remaining112"
        for view in ("reference", "P", "F", "C"):
            result = compare(diag["t1"], policies[job]["action"], view)
            paired[backbone, group, view].append(dict(id=sid, seed=job[-1], **result))
        for item in row["t3"]["result"]["classes"].values():
            for layer, actions in item["layers"].items():
                for action, strata in actions.items():
                    if action == "self":
                        continue
                    for subset, values in strata.items():
                        effects[f"{backbone}/{layer}/{action}/{subset}"].append(values)
    summaries = {}
    for (backbone, group, view), rows in paired.items():
        stats = {}
        for key in ("fixed", "oracle", "transfer", "oracle_gain", "transfer_gain"):
            values = [r[key] for r in rows]
            stats[key] = dict(mean=mean(values), median=median(values))
        stats["switches"] = sum(r["switched"] for r in rows)
        stats["largest_transfer_regret"] = sorted(rows, key=lambda r: r["transfer"]-r["oracle"], reverse=True)[:3]
        summaries.setdefault(backbone, {}).setdefault(group, {})[view] = stats
    return dict(accepted=True, archive_sha256=checksum, protocol=protocol, counts=report["counts"],
                seconds=report["seconds"], fixed=policies, t4=summaries,
                t2_minus_random={k: mean(v) for k, v in checks.items() if k.endswith(("_20", "_24"))},
                skips={k: sum(checks[k]) for k in ("missing_class", "small_region", "empty_mask")},
                self_checks=len(checks["self_checks"]), control_min=min(checks["control_agreement"]),
                t3_class_equal={k: {metric: mean(r[metric] for r in rows) for metric in ("own_abs", "other_abs")}
                                for k, rows in effects.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(accept(parser.parse_args().folder), indent=2, allow_nan=False))
