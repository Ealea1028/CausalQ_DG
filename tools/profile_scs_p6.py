"""Profile the locked SCS runs on fixed GTA5 inputs without training or target access."""

import argparse
import gc
import math
from pathlib import Path
from statistics import median
import sys
import time

import torch

from causalq.datasets.strict_source import build_source_datasets
from causalq.runtime.identity import file_sha, write_json
from causalq.runtime.scs_evaluation import CROP, STRIDE, TILE_BATCH, slide_predictions
from tools.evaluate_scs_confirmation import evaluation_runtime
from tools.evaluate_scs_selected import SOURCE_IDS
from tools.evaluate_scs_source import make_models
from tools.probe_scs_rein_runtime import PROJECT_ROOT, REIN_SHA, git
from tools.scs_results import ROOT, STEPS, accepted_runs
from tools.train_scs_p4 import read_json


def unused_files(selected):
    """Emit only redundant files from the same verified, completed job."""
    keep = Path(selected["checkpoint"])
    if (not keep.is_file() or keep.resolve() != keep.absolute() or file_sha(keep) != selected["sha256"]
            or keep.name != f"source_candidate_{selected['step']:05d}.pt"):
        print(f"Skipping cleanup, cannot verify {keep}", file=sys.stderr)
        return
    names = ["latest.pt"] + [f"source_candidate_{s:05d}.pt" for s in STEPS if s != selected["step"]]
    for name in names:
        path = keep.parent / name
        if path.is_file() and not path.is_symlink() and not path.samefile(keep):
            yield path


def center(image):
    h, w = image.shape[-2:]
    if min(h, w) < CROP:
        raise ValueError("Expected GTA5 image at least 512px on both axes")
    top, left = (h - CROP) // 2, (w - CROP) // 2
    return image[:, top:top + CROP, left:left + CROP].contiguous()


def measure(model, images, warmups):
    for _ in range(warmups):
        slide_predictions([model], images[0])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    elapsed = []
    for image in images:
        start = time.perf_counter()
        slide_predictions([model], image)
        torch.cuda.synchronize()
        elapsed.append((time.perf_counter() - start) * 1000)
    if not all(math.isfinite(ms) and ms > 0 for ms in elapsed):
        raise RuntimeError("Invalid timing sample")
    return dict(samples_ms=elapsed, median_ms=median(elapsed),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def profile(args, runs):
    manifest = file_sha(SOURCE_IDS)
    if manifest != read_json(ROOT / "p5_selected_acceptance.json")["protocol"]["diagnostic_manifest_sha256"]:
        raise ValueError("Unexpected GTA5 diagnostic manifest")
    ids = SOURCE_IDS.read_text(encoding="ascii").splitlines()[:16]
    data = build_source_datasets(args.gta_root, None, None)[1]
    index = {pair.sample_id: i for i, pair in enumerate(data.pairs)}
    images = [data[index[key]]["image"].cuda() for key in ids]
    crops = [center(image) for image in images]
    protocol = dict(git_sha=args.expected_sha, rein_sha=REIN_SHA, python=sys.version,
                    runtime=evaluation_runtime(), gpu=torch.cuda.get_device_name(),
                    gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
                    manifest_sha256=manifest, ids=ids, sizes=[list(i.shape[-2:]) for i in images],
                    crop=CROP, stride=STRIDE, tile_batch=TILE_BATCH, warmups=5, batch_images=1,
                    precision="bf16_backbone_fp32_head", formal_optimizer_updates=0,
                    target_data_accessed=False, timing="synchronized wall ms, GPU-resident inputs to argmax")
    report = args.output / "report.json"
    jobs = {}
    if report.exists():
        previous = read_json(report)
        if previous["protocol"] != protocol or not previous["jobs"].keys() <= runs.keys():
            raise ValueError("Incompatible timing report")
        jobs = previous["jobs"]
    missing = []
    for name, run in runs.items():
        selected, identity = run["selected"], run["identity"]
        path = Path(selected["checkpoint"])
        if identity["runtime"] != protocol["runtime"] or identity["rein_sha"] != REIN_SHA:
            raise ValueError(f"Incompatible runtime: {name}")
        if name in jobs:
            if jobs[name]["checkpoint_sha256"] != selected["sha256"]:
                raise ValueError(f"Stale timing entry: {name}")
            continue
        if not path.is_file():
            missing.append(name)
            print(f"Missing locked weight: {path}", flush=True)
            continue
        if file_sha(path) != selected["sha256"]:
            raise ValueError(f"Locked checkpoint digest mismatch: {name}")
        model, = make_models(identity, [(selected["step"], path)], args.rein_root)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        decoder = sum(p.numel() for part in (model.head, model.query_embed)
                      for p in part.parameters() if p.requires_grad)
        jobs[name] = dict(checkpoint_sha256=selected["sha256"], step=selected["step"],
                          trainable=params, decoder=decoder, peft=params-decoder,
                          crop512=measure(model, crops, protocol["warmups"]),
                          native=measure(model, images, protocol["warmups"]))
        print(f"{len(jobs)}/{len(runs)} {name} native {jobs[name]['native']['median_ms']:.2f} ms", flush=True)
        write_json(report, dict(ok=False, protocol=protocol, jobs=jobs))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    write_json(report, dict(ok=not missing, protocol=protocol, jobs=jobs, missing=missing))
    print(f"Profiled {len(jobs)} jobs, missing {len(missing)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha", required=True)
    parser.add_argument("--list-unused", action="store_true")
    for name in ("rein-root", "gta-root", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    for root, sha in ((PROJECT_ROOT, args.expected_sha), (args.rein_root, REIN_SHA)):
        if git(root, "rev-parse", "HEAD") != sha or git(root, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError(f"Git identity differs at {root}")
    runs = accepted_runs()
    if args.list_unused:
        paths = [str(path) for run in runs.values() for path in unused_files(run["selected"])]
        (args.output / "unused.txt").write_text("".join(path + "\n" for path in paths), encoding="utf-8")
    else:
        profile(args, runs)


if __name__ == "__main__":
    main()
