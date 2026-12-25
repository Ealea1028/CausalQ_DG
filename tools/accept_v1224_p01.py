"""Verify the P01 archive and recompute the source-only K/V diagnostics on CPU."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import tarfile

from tools.scs_results import ROOT, accepted_runs


PROJECT = ROOT.parents[1]
MANIFEST = PROJECT / "experiments/LORA_CAUSALQ_1114/phase45_source128.txt"
SMOKE_SHA = "456ac7a59ff3d5a8ed86843863bc2986ce1fcf1b"
REGIONS = {"reference": {"full", "overlap"}, "P": {"full"}, "F": {"full"}, "C": {"overlap"}}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def read_archive(folder, expected, *, stem="p01_return"):
    archive = folder / (stem + ".tar.gz")
    checksum = digest(archive.read_bytes())
    require((folder / (archive.name + ".sha256")).read_text().split() == [checksum, archive.name],
            "External archive checksum mismatch")
    files = {}
    with tarfile.open(archive, "r:gz") as tar:
        for item in tar:
            name = item.name.removeprefix("./")
            require(name in expected and name not in files and item.isfile()
                    and 0 < item.size < 8 * 1024**2, f"Unexpected archive entry {name}")
            data = tar.extractfile(item).read()
            local = folder / stem / name
            require(len(data) == item.size and (not local.exists() or local.read_bytes() == data),
                    f"Unpacked file differs at {name}")
            files[name] = data
    require(files.keys() == expected, "Incomplete archive")
    lines = files.pop("SHA256SUMS").decode().splitlines()
    require(sorted(lines) == sorted(f"{digest(data)}  ./{key}" for key, data in files.items()),
            "Member digest mismatch")
    return files, checksum


def class_counts(stats, region):
    matrix = stats["confusion"]
    require(len(matrix) == 19 and all(len(row) == 19 for row in matrix)
            and all(type(x) is int and x >= 0 for row in matrix for x in row), "Invalid confusion matrix")
    counts = tuple(map(sum, matrix))
    limit = 512 * (384 if region == "overlap" else 512)
    require(0 < sum(counts) == stats["valid_pixels"] <= limit and math.isfinite(stats["margin"])
            and math.isfinite(stats["ce"]) and stats["ce"] >= 0, "Invalid pixel statistics")
    return counts


def check_utility(actions, region, measured):
    loss = {key: values[region]["ce"] for key, values in actions.items()}
    static, read = loss["off"] - loss["00"], loss["00"] - loss["11"]
    key, value = loss["00"] - loss["10"], loss["00"] - loss["01"]
    expected = dict(static=static, read=read, key=key, value=value, interaction=read - key - value)
    require(measured.keys() == expected.keys() and all(abs(measured[k] - v) <= 1e-10
            for k, v in expected.items()), "K/V decomposition differs")
    return expected


def audit_row(row, historical, smoke, totals):
    layers = {"12", "16", "20", "24"}
    actions = {"off", "00", "10", "01", "11"}
    require(row["t0"].keys() == layers and row["t1"].keys() == REGIONS.keys()
            and len(row["t0_full_ce"]) == 5 and all(math.isfinite(x) for x in row["t0_full_ce"]),
            "Missing T0/T1 coverage")
    for layer, result in row["t0"].items():
        delta = result["off_minus_full"]
        require(len(delta) == 5 and all(math.isfinite(x) for x in delta), "Invalid T0 delta")
        totals[f"off_{layer}"].append(mean(delta))
        if historical is None:
            require(set(result) == {"off_minus_full"}, "Unregistered T0 reference")
            continue
        require(result["historical"] == historical[layer], "Wrong T0 reference")
        errors = [abs(x - y) for x, y in zip(delta, historical[layer], strict=True)]
        require(max(errors) == result["max_historical_error"] and all(e <= 1e-6 for e in errors),
                "Historical replay outside tolerance")
        totals["t0_errors"].extend(errors)
    areas = {}
    for name, view in row["t1"].items():
        require(view["layers"].keys() == layers, "Missing T1 layer")
        precision = view["fp32_reference"]
        require(0 <= precision["argmax_agreement"] <= 1 and all(math.isfinite(x) and x >= 0
                for x in precision.values()), "Invalid precision comparison")
        for key, value in precision.items():
            totals[key].append(value)
        base = view["layers"]["12"]["actions"]["11"]
        for layer, result in view["layers"].items():
            stats = result["actions"]
            require(stats.keys() == actions and stats["11"] == base
                    and all(values.keys() == REGIONS[name] for values in stats.values()), "T1 actions differ")
            if smoke:
                require(result["replay"].keys() == (actions if name == "reference" else {"11"}),
                        "Incomplete prefix checks")
                for diff in result["replay"].values():
                    require(diff["max_abs"] == diff["max_relative"] == 0 and diff["argmax_agreement"] == 1,
                            "Prefix replay differs")
                    totals["replay"].append(diff["max_abs"])
            for region in REGIONS[name]:
                for action in stats.values():
                    counts = class_counts(action[region], region)
                    require(areas.setdefault(region, counts) == counts, "Inconsistent ground-truth area")
                effects = check_utility(stats, region, result["utility"][region])
                totals["read"].append(effects["read"])
                if name == "reference" and region == "full":
                    totals[f"read_{layer}"].append(effects["read"])
    require(all(a <= b for a, b in zip(areas["overlap"], areas["full"])), "Invalid overlap")
    require(0 < row["seconds"] < math.inf and row["peak_bytes"] > 0, "Invalid cost")
    totals["seconds"].append(row["seconds"])
    totals["peak_bytes"].append(row["peak_bytes"])


def accept(folder, expected_sha):
    smoke = expected_sha == SMOKE_SHA
    count = 2 if smoke else 16
    recipe_path = PROJECT / "configs/v1224" / ("p01.json" if smoke else "p01_16.json")
    recipe_bytes = recipe_path.read_bytes().replace(b"\r\n", b"\n")
    recipe = json.loads(recipe_bytes)
    ids = MANIFEST.read_text().splitlines()[:count]
    runs = accepted_runs()
    jobs = recipe["jobs"]
    require(len(jobs) == 6 and ids == recipe["sample_ids"] and len(set(ids)) == count, "Wrong P01 recipe")
    rows = {f"{job}/{sid}.json" for job in jobs for sid in ids}
    expected = rows | {f"{job}/weights.json" for job in jobs} | {
        "SHA256SUMS", "status.json", "protocol.json", "recipe.json", "report.json", "run.log", "environment.txt"}
    files, checksum = read_archive(folder, expected)
    protocol = json.loads(files["protocol.json"])
    report = json.loads(files["report.json"])
    require(json.loads(files["status.json"]) == dict(git_sha=expected_sha, exit_code=0)
            and protocol["git_sha"] == expected_sha and protocol["sample_ids"] == ids
            and protocol["target_data_accessed"] is False and protocol["formal_optimizer_updates"] == 0
            and protocol["config_sha256"] == digest(recipe_bytes) and files["recipe.json"] == recipe_bytes
            and protocol["manifest_sha256"] == digest(MANIFEST.read_bytes()) == recipe["manifest_sha256"]
            and report["protocol"] == protocol and report["ok"] is True
            and report["records"] == {path: digest(files[path]) for path in rows}, "Invalid run identity")
    by_backbone = defaultdict(lambda: defaultdict(list))
    sources, weights = {}, {}
    train_ids = set((PROJECT / "manifests/gta5_source_train.txt").read_text().splitlines())
    for job, pin in jobs.items():
        training = runs[job]["identity"]
        state = json.loads(files[f"{job}/weights.json"])
        require(state["before"] == state["after"] and len(state["before"]) == 64
                and protocol["runtime"] == training["runtime"] and protocol["rein_sha"] == training["rein_sha"]
                and runs[job]["selected"]["sha256"] == pin["checkpoint"], f"Invalid model {job}")
        weights[job] = dict(model_sha256=state["before"], checkpoint_sha256=pin["checkpoint"],
                            producer=training["git_sha"])
        for sid in ids:
            row = json.loads(files[f"{job}/{sid}.json"])
            identity = row["identity"]
            require(identity["job"] == job and identity["id"] == sid and identity["protocol"] == protocol
                    and identity["checkpoint"] == pin["checkpoint"] and identity["weights"] == state["before"]
                    and identity["producer"] == training["git_sha"] and identity["backbone_files"] == training["weight_files"],
                    f"Invalid record {job}/{sid}")
            origin = (identity["source_files"], identity["views_digest"], row["trace"])
            require(sources.setdefault(sid, origin) == origin and row["trace"]["donor"] in train_ids
                    and sid not in train_ids, "Source views differ or donor outside training split")
            audit_row(row, pin["historical_off_minus_full"][sid], smoke, by_backbone[training["backbone"]])
    summary = {}
    for name, values in by_backbone.items():
        summary[name] = dict(records=len(values["seconds"]), seconds=sum(values["seconds"]),
                             max_allocated_bytes=max(values["peak_bytes"]), historical_values=len(values["t0_errors"]),
                             historical_max_abs=max(values["t0_errors"]), utility_checks=len(values["read"]),
                             layer_off_mean_ce={k[4:]: mean(v) for k, v in values.items() if k.startswith("off_")},
                             reference_read_mean_ce={k[5:]: mean(v) for k, v in values.items() if k.startswith("read_")})
        summary[name].update(bf16_max_abs=max(values["max_abs"]), bf16_max_relative=max(values["max_relative"]),
                             agreement_min=min(values["argmax_agreement"]), agreement_mean=mean(values["argmax_agreement"]))
        if smoke:
            summary[name].update(replay_checks=len(values["replay"]), replay_max_abs=max(values["replay"]))
        else:
            require(summary[name]["agreement_mean"] >= recipe["bf16_mean_agreement_min"]
                    and summary[name]["agreement_mean"] == report["agreement"][name], "BF16 agreement differs")
    return dict(accepted=True, archive_sha256=checksum, archive_members=len(expected), protocol=protocol,
                weights=weights, summary=summary, records=report["records"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--expected-sha", required=True)
    args = parser.parse_args()
    print(json.dumps(accept(args.folder, args.expected_sha), indent=2, allow_nan=False))
