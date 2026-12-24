"""Join the two GTA5 T0/T1 batches and audit the T2/T3 pilot before expansion."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

from tools.accept_v1224_p01 import MANIFEST, PROJECT, audit_row, digest, read_archive, require
from tools.scs_results import accepted_runs

EXTENSION = "69cfbdd15afc13f4eb19f3fcd7ccac04bb135877"
DOCS = PROJECT / "docs/causalq_v1224"


def check_pilot(row, areas, totals):
    for kind in ("t2", "t3"):
        cost = row[kind]
        require(0 < cost["seconds"] < math.inf and 0 < cost["peak_bytes"] <= cost["reserved_bytes"],
                "Invalid intervention cost")
        totals[kind + "_seconds"].append(cost["seconds"])
        totals[kind + "_peak"].append(cost["peak_bytes"])
    context = row["t2"]["result"]
    slots = row["t3"]["result"]
    present = {str(i): n for i, n in enumerate(areas) if n}
    require(slots["classes"].keys() == present.keys() and context["classes"].keys() <= present.keys(),
            "Unexpected T2/T3 classes")
    skips = context["skipped"]
    require(skips["missing_class"] == 19 - len(present)
            and skips["small_region"] == len(present) - len(context["classes"]), "Invalid region accounting")
    empty = 0
    for cls, item in context["classes"].items():
        require(item["pixels"] == present[cls] and math.isfinite(item["global_ce"])
                and item["layers"].keys() == {"20", "24"}, "Invalid Read population")
        for layer, masks in item["layers"].items():
            for key in ("local", "remove_fg", "remove_bg"):
                control = "random_" + key
                if key == "remove_fg" and key not in masks and control not in masks:
                    require(masks["remove_bg"]["visible"] == 1024, "Unexpected empty mask")
                    empty += 2
                    continue
                require(0 < masks[key]["visible"] == masks[control]["visible"] <= 1024, "Read mask mismatch")
                delta = masks[key]["ce"] - masks[control]["ce"]
                require(math.isfinite(delta), "Nonfinite Read loss")
                totals[f"{key}_{layer}"].append(delta)
    require(empty == skips["empty_mask"], "Invalid empty Read mask count")
    for key, value in skips.items():
        totals[key].append(value)
    for layer in ("20", "24"):
        drift = slots["control_vs_full"][layer]
        require(0 <= drift["agreement"] <= 1 and 0 <= drift["max_abs"] < math.inf, "Invalid projection control")
        totals["control_agreement"].append(drift["agreement"])
    for cls, item in slots["classes"].items():
        require(item["pixels"] == present[cls] and item["other_class"] != int(cls)
                and item["layers"].keys() == {"20", "24"}, "Invalid slot population")
        for layer, actions in item["layers"].items():
            require(actions.keys() == {"self", "P", "F", "zero", "other"}, "Missing slot exchange")
            counts = {k: v["pixels"] for k, v in actions["self"].items()}
            require(counts.keys() <= {"correct", "wrong"} and sum(counts.values()) == present[cls],
                    "Incorrect slot strata")
            for action, groups in actions.items():
                require({k: v["pixels"] for k, v in groups.items()} == counts, "Unmatched pixel groups")
                for group in groups.values():
                    require(group["pixels"] > 0 and all(math.isfinite(x) for x in group.values()),
                            "Invalid slot statistics")
                    if action == "self":
                        require(group["own_mean"] == group["own_abs"] == group["other_abs"] == 0,
                                "Self exchange changed scores")
            totals["self_checks"].append(1)


def summarize(values):
    result = {}
    for layer in ("12", "16", "20", "24"):
        read = values["read_" + layer]
        result[layer] = dict(mean_read=mean(read), median_read=median(read),
                             negative=sum(x < -1e-5 for x in read), positive=sum(x > 1e-5 for x in read),
                             near_zero=sum(abs(x) <= 1e-5 for x in read),
                             mean_off_minus_full=mean(values["off_" + layer]),
                             off_better=sum(x < 0 for x in values["off_" + layer]))
    return dict(records=len(read), utility_checks=len(values["read"]), layers=result,
                agreement=mean(values["argmax_agreement"]), peak_bytes=max(values["peak_bytes"]))


def merged_rows(folder):
    previous = json.loads((DOCS / "p01_16_acceptance.json").read_bytes())
    ids = MANIFEST.read_text().splitlines()
    runs = accepted_runs()
    jobs = previous["weights"]
    config = (PROJECT / "configs/v1224/p01_128.json").read_bytes().replace(b"\r\n", b"\n")
    extension = json.loads(config)
    require(previous["accepted"] and previous["archive_sha256"] == extension["replication_archive_sha256"]
            and previous["protocol"]["sample_ids"] == ids[:16] and len(set(ids)) == len(ids) == 128,
            "Unexpected replication or manifest")
    common = {"SHA256SUMS", "status.json", "protocol.json", "recipe.json", "report.json",
              "environment.txt", "run.log"} | {f"{job}/weights.json" for job in jobs}
    first, first_sha = read_archive(folder / "replication16", common | set(previous["records"]))
    require(first_sha == previous["archive_sha256"], "Replication archive changed")
    paths = {f"{job}/{sid}.json" for job in jobs for sid in ids}
    files, checksum = read_archive(folder / "extension128", paths | common)
    report = json.loads(files["report.json"])
    protocol = json.loads(files["protocol.json"])
    require(json.loads(files["status.json"]) == dict(git_sha=EXTENSION, exit_code=0)
            and files["recipe.json"] == config and protocol["config_sha256"] == digest(config)
            and protocol["git_sha"] == EXTENSION and protocol["sample_ids"] == ids
            and protocol["manifest_sha256"] == digest(MANIFEST.read_bytes()) == extension["manifest_sha256"]
            and protocol["target_data_accessed"] is False and protocol["formal_optimizer_updates"] == 0
            and report["protocol"] == protocol and report["ok"] and not report["missing_context"]
            and report["counts"] == {"t0_t1": 672, "t2": 96, "t3": 96}
            and report["records"] == {key: digest(files[key]) for key in paths}, "Invalid extension identity")
    sources = {}
    train = set((PROJECT / "manifests/gta5_source_train.txt").read_text().splitlines())
    for job, weights in jobs.items():
        state = json.loads(files[f"{job}/weights.json"])
        pin = runs[job]["identity"]
        require(state["before"] == state["after"] == weights["model_sha256"]
                and protocol["runtime"] == pin["runtime"] and protocol["rein_sha"] == pin["rein_sha"],
                "Model or environment mismatch")
        for position, sid in enumerate(ids):
            name = f"{job}/{sid}.json"
            row = json.loads(files[name])
            ident = row["identity"]
            require(ident["protocol"] == protocol and ident["job"] == job and ident["id"] == sid
                    and ident["weights"] == state["before"] and ident["checkpoint"] == weights["checkpoint_sha256"]
                    and ident["backbone_files"] == pin["weight_files"] and ident["producer"] == weights["producer"],
                    f"Invalid identity {name}")
            source = (ident["source_files"], ident["views_digest"], row["trace"])
            require(sources.setdefault(sid, source) == source and sid not in train
                    and row["trace"]["donor"] in train, f"Invalid input {sid}")
            diagnostic = row
            if position < 16:
                diagnostic = json.loads(first[name])
                require(digest(first[name]) == previous["records"][name]
                        and diagnostic["identity"]["views_digest"] == ident["views_digest"]
                        and diagnostic["identity"]["source_files"] == ident["source_files"]
                        and diagnostic["trace"] == row["trace"], "Pilot views changed")
            yield job, sid, position, diagnostic, row, protocol, report, checksum


def accept(folder):
    recipe = json.loads((PROJECT / "configs/v1224/p01_16.json").read_bytes())
    groups = defaultdict(lambda: defaultdict(list))
    pilot = defaultdict(list)
    elapsed = Counter()
    for job, sid, position, diagnostic, row, protocol, report, checksum in merged_rows(folder):
        backbone = job.split("_A4_")[0]
        group = "first16" if position < 16 else "remaining112"
        history = recipe["jobs"][job]["historical_off_minus_full"].get(sid)
        audit_row(diagnostic, history, False, groups[backbone, group])
        if position < 16:
            stats = diagnostic["t1"]["reference"]["layers"]["20"]["actions"]["11"]["full"]
            check_pilot(row, list(map(sum, stats["confusion"])), pilot)
            for task in ("t2", "t3"):
                elapsed[task] += row[task]["seconds"]
        else:
            elapsed["t0_t1"] += row["seconds"]
    require(all(math.isclose(elapsed[k], report["seconds"][k]) for k in elapsed), "Timing mismatch")
    summary = {}
    for (backbone, group), values in groups.items():
        result = summarize(values)
        if group == "remaining112":
            require(result["agreement"] == report["agreement"][backbone] and result["agreement"] >= 0.99,
                    "Precision agreement differs")
        summary.setdefault(backbone, {})[group] = result
    return dict(accepted=True, archive_sha256=checksum, protocol=protocol, counts=report["counts"],
                seconds=elapsed, summary=summary, t1_predictions=len(report["records"]) * 68,
                pilot=dict(self_checks=len(pilot["self_checks"]), min_control_agreement=min(pilot["control_agreement"]),
                           peak_bytes=max(pilot["t2_peak"] + pilot["t3_peak"]),
                           skips={name: sum(pilot[name]) for name in ("missing_class", "small_region", "empty_mask")},
                           read_minus_random={k: mean(v) for k, v in pilot.items() if k.endswith(("_20", "_24"))}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(accept(parser.parse_args().folder), indent=2, allow_nan=False))
