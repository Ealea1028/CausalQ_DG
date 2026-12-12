"""Score all P4 checkpoint candidates on the frozen GTA5 holdout only."""

import argparse
import importlib
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader, Subset

from causalq.datasets.strict_source import build_source_datasets
from causalq.models.backbone_factory import build_backbone
from causalq.models.scs import SCSConfig
from causalq.models.scs_segmentor import SCSBackbone, build_scs_segmentor
from causalq.runtime.identity import file_sha, write_json
from causalq.runtime.input_stream import worker_init
from causalq.runtime.scs_evaluation import (
    CROP, STRIDE, TILE_BATCH, confusion_on_device, select_source_checkpoint, slide_predictions, source_metrics,
)
from causalq.runtime.scs_training import load_scs_trainable_state
from tools.probe_scs_rein_runtime import PROJECT_ROOT, REIN_SHA, git
from tools.train_scs_p4 import loader_workers, read_json


def make_models(identity, checkpoints, rein_root):
    weight_paths = identity["weight_files"]
    for path, digest in weight_paths.items():
        if file_sha(path) != digest:
            raise RuntimeError(f"Pretrained weight differs from P4: {path}")
    first = Path(next(iter(weight_paths)))
    name = identity["backbone"]
    native = build_backbone(name, weights=first if name.startswith("dinov2") else first.parent).cuda()
    config = SCSConfig.from_recipe(identity["recipe"])
    shared = SCSBackbone(native, None) if config is None else None
    models = []
    for step, path in checkpoints:
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["step"] != step or state["identity"] != identity:
            raise ValueError(f"Checkpoint identity differs from P4: {path}")
        backbone = shared if shared is not None else SCSBackbone(native, config)
        model = build_scs_segmentor(backbone, rein_root, recipe=identity["recipe"]).cuda().eval()
        load_scs_trainable_state(model, state["model"])
        models.append(model)
    return models


def evaluate_job(job, summary, dataset, args, protocol):
    identity = summary["identity"]
    root = args.p4_root / job
    if read_json(root / "summary.json") != summary:
        raise RuntimeError(f"AutoDL training summary differs from accepted evidence: {job}")
    digests = summary["candidate_sha256"]
    checkpoints = []
    for step in (10000, 20000, 30000, 40000):
        path = root / f"source_candidate_{step:05d}.pt"
        if file_sha(path) != digests[path.name]:
            raise RuntimeError(f"Candidate SHA mismatch: {path}")
        checkpoints.append((step, path))
    bound = dict(protocol=protocol, producer=identity, candidate_sha256=digests)
    path = args.output / f"{job}_progress.json"
    done = 0
    matrices = torch.zeros(len(checkpoints), 19, 19, device="cuda", dtype=torch.int64)
    if path.is_file():
        progress = read_json(path)
        done = progress["images"]
        cached = torch.tensor(progress["confusion"])
        if (progress["identity"] != bound or not 0 <= done <= len(dataset) or
                cached.shape != matrices.shape or cached.dtype != torch.int64 or (cached < 0).any()):
            raise ValueError(f"Invalid or incompatible source progress: {path}")
        matrices.copy_(cached)
    if done < len(dataset):
        models = make_models(identity, checkpoints, args.rein_root)
        workers = min(4, loader_workers(8))
        options = {"num_workers": workers, "batch_size": None, "pin_memory": True}
        if workers:
            options.update(prefetch_factor=1, worker_init_fn=worker_init, multiprocessing_context="spawn")
        loader = DataLoader(Subset(dataset, range(done, len(dataset))), **options)
        for done, sample in enumerate(loader, start=done + 1):
            image = sample["image"].cuda(non_blocking=True)
            label = sample["label"].cuda(non_blocking=True)
            matrices += confusion_on_device(slide_predictions(models, image), label)
            if done % 32 == 0 or done == len(dataset):
                write_json(path, dict(identity=bound, images=done, confusion=matrices.cpu().tolist()))
                print(f"{job} {done}/{len(dataset)} GTA5 images", flush=True)
    physical_counts = matrices.sum(dim=(1, 2))
    if not physical_counts.eq(physical_counts[0]).all().item():
        raise RuntimeError(f"Candidate valid-pixel totals differ: {job}")
    rows = [dict(step=step, checkpoint=str(checkpoint), sha256=digests[checkpoint.name],
                 **source_metrics(matrix))
            for (step, checkpoint), matrix in zip(checkpoints, matrices, strict=True)]
    return {"images": done, "candidates": rows, "selected": select_source_checkpoint(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha", required=True)
    for name in ("rein-root", "gta-root", "p4-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    for root, sha in ((PROJECT_ROOT, args.expected_sha), (args.rein_root, REIN_SHA)):
        if git(root, "rev-parse", "HEAD") != sha or git(root, "status", "--porcelain", "--untracked-files=no"):
            raise RuntimeError(f"Git identity differs at {root}")
    accepted = read_json(PROJECT_ROOT / "docs/causalq_scs/p4_acceptance.json")
    if not accepted["accepted"] or file_sha(args.p4_root / accepted["archive"]) != accepted["archive_sha256"]:
        raise RuntimeError("AutoDL return archive differs from the accepted P4 archive")
    jobs = accepted["jobs"]
    runtime = {"torch": str(torch.__version__), "cuda": torch.version.cuda}
    for name in ("transformers", "mmcv", "mmengine", "mmdet", "mmseg"):
        runtime[name] = importlib.import_module(name).__version__
    if any(job["summary"]["identity"]["runtime"] != runtime for job in jobs.values()):
        raise RuntimeError("Evaluation packages differ from P4")
    dataset = build_source_datasets(args.gta_root, None, None)[1]
    if len(dataset) != 2497:
        raise RuntimeError("Evaluation requires the complete 2497-image GTA5 holdout")
    protocol = dict(git_sha=args.expected_sha, rein_sha=REIN_SHA, runtime=runtime,
                    crop=CROP, stride=STRIDE, tile_batch=TILE_BATCH, geometry="native_gta5",
                    amp="bf16_backbone_fp32_head", target_data_accessed=False)
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(protocol=protocol, python=sys.version, gpu=torch.cuda.get_device_name(0),
                  training_sha=next(iter(jobs.values()))["summary"]["identity"]["git_sha"],
                  training_archive_sha256=accepted["archive_sha256"],
                  formal_optimizer_updates=0, jobs={})
    for job, entry in jobs.items():
        report["jobs"][job] = evaluate_job(job, entry["summary"], dataset, args, protocol)
        torch.cuda.empty_cache()
    if len({job["selected"]["valid_pixels"] for job in report["jobs"].values()}) != 1:
        raise RuntimeError("Source membership or valid-pixel totals differ across jobs")
    report["ok"] = True
    target = args.output / "selection.json"
    if target.is_file():
        previous = read_json(target)
        if previous != report:
            raise RuntimeError("Existing source selection differs from the current evaluation")
    else:
        write_json(target, report)
    print(f"Source selection: {target}", flush=True)


if __name__ == "__main__":
    main()
