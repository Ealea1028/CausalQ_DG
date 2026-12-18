"""Join the AutoDL P6 return with the accepted 72-run SCS results, locally."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import tarfile

from tools.scs_results import ROOT, accepted_runs


PROFILE_SHA = "ee240c295ffbd2dec9729a6fada0a1a507f15f74"
MANIFEST = ROOT.parents[1] / "experiments/LORA_CAUSALQ_1114/phase45_source128.txt"


def read_return(folder):
    archive = folder / "p6_return.tar.gz"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if (folder / "p6_return.tar.gz.sha256").read_text().split() != [digest, archive.name]:
        raise ValueError("P6 archive checksum mismatch")
    with tarfile.open(archive, "r:gz") as tar:
        if sorted(tar.getnames()) != ["gpu.txt", "profile.log", "report.json"]:
            raise ValueError("Unexpected P6 archive contents")
        files = {}
        for member in tar:
            if not member.isfile():
                raise ValueError("Expected regular P6 files")
            files[member.name] = tar.extractfile(member).read()
            unpacked = folder / "p6_return" / member.name
            if unpacked.exists() and unpacked.read_bytes() != files[member.name]:
                raise ValueError(f"Unpacked P6 file differs: {member.name}")
    report = json.loads(files["report.json"])
    report.update(archive=archive.name, archive_sha256=digest,
                  gpu_inventory=files["gpu.txt"].decode().splitlines())
    return report


def merge(report, rows, runs):
    p = report["protocol"]
    if (not report["ok"] or report["missing"] or p["git_sha"] != PROFILE_SHA
            or p["target_data_accessed"] is not False or p["formal_optimizer_updates"] != 0
            or p["manifest_sha256"] != hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
            or p["ids"] != MANIFEST.read_text().splitlines()[:16]
            or p["sizes"] != [[1052, 1914]] * 16
            or (p["warmups"], p["batch_images"], p["crop"], p["stride"], p["tile_batch"]) != (5, 1, 512, 341, 4)
            or len(rows) != len(runs) or set(runs) != {row["run"] for row in rows}
            or report["jobs"].keys() != runs.keys()):
        raise ValueError("Incomplete P6 coverage or wrong protocol")
    results = []
    for row in rows:
        name = row["run"]
        job, run = report["jobs"][name], runs[name]
        pin = run["selected"]
        if (any(p[k] != run["identity"][k] for k in ("rein_sha", "runtime", "precision"))
                or job["checkpoint_sha256"] != pin["sha256"] or job["step"] != pin["step"]
                or job["peft"] + job["decoder"] != job["trainable"]
                or any(str(job[k]) != row[k] for k in ("checkpoint_sha256", "step", "peft", "decoder", "trainable"))):
            raise ValueError(f"Checkpoint or model mismatch: {name}")
        merged = dict(row)
        for mode in ("crop512", "native"):
            cost = job[mode]
            samples = cost["samples_ms"]
            if (len(samples) != len(p["ids"]) or not all(math.isfinite(t) and t > 0 for t in samples)
                    or median(samples) != cost["median_ms"]
                    or not 0 < cost["peak_allocated_bytes"] <= cost["peak_reserved_bytes"] <= p["gpu_total_bytes"]):
                raise ValueError(f"Invalid {mode} measurement: {name}")
            merged[f"{mode}_median_ms"] = cost["median_ms"]
            for kind in ("allocated", "reserved"):
                merged[f"{mode}_peak_{kind}_GiB"] = cost[f"peak_{kind}_bytes"] / 2**30
        results.append(merged)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report = read_return(args.folder)
    table = ROOT / "p6_runs.csv"
    with table.open(encoding="utf-8-sig", newline="") as src:
        rows = merge(report, list(csv.DictReader(src)), accepted_runs())
    report["accepted"] = True
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (ROOT / "p6_acceptance.json").write_text(payload, encoding="utf-8", newline="\n")
    with table.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Accepted {len(rows)} locked runs, {len(report['protocol']['ids'])} images per mode")


if __name__ == "__main__":
    main()
