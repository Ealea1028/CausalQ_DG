"""Run the revised P02 smoke matrix, including a geometry-matched I0."""

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from causalq.datasets.strict_source import build_source_datasets, source_manifest_metadata
from causalq.models.backbone_factory import build_backbone
from causalq.models.scs_segmentor import SCSBackbone, build_scs_segmentor
from causalq.runtime.identity import file_sha, tree_digest, write_json
from causalq.runtime.input_stream import worker_init
from causalq.runtime.scs_source import REIN_TRAIN_CONFIG, ReinPairedSource
from causalq.runtime.scs_training import TOTAL_UPDATES, build_scs_optimizer
from causalq.runtime.v1224_views import GTA_SCALES, SLOTS, ViewSource, collate_views, paired_pipeline, requested_view
from causalq.runtime.v1224_training import (
    check_history, compare_replay, paired_backward, restore, save_checkpoint, view_counts,
)
from tools.evaluate_scs_confirmation import evaluation_runtime
from tools.probe_scs_rein_runtime import PROJECT_ROOT, REIN_SHA, git
from tools.train_scs_p4 import loader_workers, read_json, static_write_gradients


CONFIG = PROJECT_ROOT / "configs/v1224/p02.json"
JOBS = {"dinov3_vitl16": ["I5", "I2", "I4", "I0", "I1", "I3"], "dinov2_vitl14_hpi_p16": ["I5"]}
GEOMETRY = dict(version="shared_gta_slots_v2", resize_slots=list(GTA_SCALES),
                preflight_sources=128, reuse_historical_i0=False)
FALLBACK_LIMIT = .05
SAVES = {20, *range(50, 501, 50)}


def validate(cfg, acceptance):
    if (not acceptance["accepted"] or acceptance["archive_sha256"] != cfg["p01_archive_sha256"]
            or cfg["jobs"] != JOBS or cfg["slots"] != SLOTS or cfg["stage"] != "P02-smoke"
            or cfg["source_batch"] != 4 or cfg["seed"] != 0 or cfg["schedule_updates"] != TOTAL_UPDATES
            or cfg["resume_steps"] != [2, 10, 20] or cfg["smoke_updates"] != 500
            or cfg["formal_updates"] or cfg["target_data_accessed"] or cfg["max_c_fallback_rate"] != FALLBACK_LIMIT
            or cfg.get("geometry") != GEOMETRY
            or cfg["model"] != {"layers": [12, 16, 20, 24], "aux_weight": .1}):
        raise ValueError("Unreleased P02 protocol or missing P01 acceptance")


def preflight(pairs, pipeline):
    options = dict(seed=0, start=0, stop=8)
    old = ReinPairedSource(pairs, pipeline, **options)
    new = ViewSource(pairs, pipeline, arm="I0", **options)
    results = []
    for i in range(8):
        a, b = old[i], new[i]
        if not (torch.equal(a["views"], b["views"]) and
                all(torch.equal(a["label"], y) for y in b["labels"]) and
                all(torch.equal(a["patch_valid"], x) for x in b["patch_valid"])):
            raise ValueError("I0 differs from REIN with matched resize slots")
        results.append(b["trace"])
    return results


def check_fallback(counts, arm):
    if counts["fallback_rate"] > FALLBACK_LIMIT:
        raise ValueError(f"{arm} C fallback {counts['fallback_c']}/{counts['requested']['C']} "
                         f"({counts['fallback_rate']:.2%}) exceeds {FALLBACK_LIMIT:.0%}")


def context_preflight(pairs, pipeline, out):
    # One pass covers all arms. The C draw and geometry are shared at each cursor.
    stream = ViewSource(pairs, pipeline, arm="I2", seed=0, start=0, stop=GEOMETRY["preflight_sources"])
    traces = [stream[i]["trace"] for i in range(len(stream))]
    counts = {}
    for arm in ("I2", "I4", "I5"):
        selected = [t for t in traces if requested_view(arm, 0, t["cursor"], t["sample_id"]) == "C"]
        counts[arm] = view_counts([dict(samples=selected, skipped_views=0)])
    write_json(out / "context_preflight.json", dict(counts=counts, samples=traces))
    print("GTA5 context preflight", counts)
    for arm, record in counts.items():
        if not record["requested"].get("C"):
            raise ValueError(f"{arm} has no preflight C coverage")
        check_fallback(record, arm)


def train_step(model, opt, schedule, step, batch):
    lr = schedule.get_last_lr()[0]
    opt.zero_grad(set_to_none=True)
    row = paired_backward(model, batch, "cuda")
    norm = torch.nn.utils.get_total_norm(
        [p.grad for p in model.parameters() if p.grad is not None], error_if_nonfinite=True)
    if norm.item() <= 0:
        raise RuntimeError("No gradient")
    if step <= 2:
        row["bridge_gradients"] = static_write_gradients(model.backbone.injector, step)
    opt.step()
    schedule.step()
    if 10 < step <= 20:
        row["input_sha256"] = tree_digest(batch)
    row.update(step=step, lr=lr, grad_norm=norm.item(), samples=batch["trace"])
    return row


def flush_rows(out, rows):
    tmp = out / "train.partial"
    with tmp.open("w", encoding="utf8") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)
    os.replace(tmp, out / "train.jsonl")


def replay_gate(out, state_args, rows, stream):
    identity, model, opt, schedule = state_args
    reference = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    restore(out / "two.pt", *state_args, allowed_steps={2})
    resumed, _ = restore(out / "ten.pt", *state_args, allowed_steps={10})
    # No workers, four individual reads per update, same optimizer batch as the main loader.
    for step in range(11, 21):
        batch = collate_views([stream[i] for i in range(4*(step-1), 4*step)])
        resumed.append(train_step(model, opt, schedule, step, batch))
    return dict(reloaded_two=True, replay_steps=10, **compare_replay(rows, resumed, reference, model))


def summarize(rows, replay):
    check_history(rows, 500)
    counts = view_counts(rows)
    check_fallback(counts, "500-step smoke")
    if not replay["inputs_equal"] or not replay["reloaded_two"]:
        raise ValueError(f"P02 reload gate failed: {replay}")
    seconds = sum(r["seconds"] for r in rows[50:])
    return dict(completed_updates=500, counts=counts, replay=replay,
                training_hours=sum(r["seconds"] for r in rows)/3600,
                steady_updates_per_s=450/seconds, sources_per_s=1800/seconds, views_per_s=3600/seconds,
                steady_seconds_per_update=seconds/450, decoder_calls=sum(r["decoder_calls"] for r in rows),
                peak_allocated_bytes=max(r["peak_allocated"] for r in rows),
                peak_reserved_bytes=max(r["peak_reserved"] for r in rows),
                target_data_accessed=False, formal_updates=0)


def smoke(args, pairs, pipeline, identity, expected_decoder):
    backbone, arm = identity["backbone"], identity["arm"]
    out = args.output / identity["job"]
    out.mkdir(parents=True, exist_ok=True)
    summary = out / "summary.json"
    if summary.exists():
        prior = read_json(summary)
        if (prior["identity"] != identity or prior["completed_updates"] != 500
                or any(file_sha(out/name) != sha for name, sha in prior["files"].items())):
            raise ValueError("Different or incomplete finished job")
        print("Verified completed", out)
        return prior
    identity_path = out / "identity.json"
    if identity_path.exists() and read_json(identity_path)["identity"] != identity:
        raise ValueError("Existing P02 identity differs")
    if not identity_path.exists():
        write_json(identity_path, dict(identity=identity, started=datetime.now(timezone.utc).isoformat()))
    first = Path(next(iter(identity["weight_files"])))
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    native = build_backbone(backbone, weights=first if backbone.startswith("dinov2") else first.parent)
    recipe = identity["recipe"]["model"]
    adapter = SCSBackbone.from_recipe(native, recipe)
    torch.manual_seed(0)
    model = build_scs_segmentor(adapter, args.rein_root, recipe=recipe).cuda().train()
    opt, schedule = build_scs_optimizer(model)
    torch.manual_seed(0)
    digest = tree_digest({"head": model.head.state_dict(), "query": model.query_embed.state_dict()})
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if digest != expected_decoder or trainable != 21799636:
        raise RuntimeError(f"I0 A4 model mismatch: {digest}, {trainable}")
    versions = [(p, p._version) for p in native.parameters()]
    state_args = (identity, model, opt, schedule)
    latest = out / "latest.pt"
    rows, replay = restore(latest, *state_args, allowed_steps=SAVES) if latest.exists() else ([], None)
    start = len(rows)
    workers = min(4, loader_workers(4))
    print(f"Starting {out.name} from {start}, workers={workers}")
    begin = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    if start < 500:
        stream = ViewSource(pairs, pipeline, arm=arm, seed=0, start=4*start, stop=2000)
        extra = dict(prefetch_factor=1, worker_init_fn=worker_init, multiprocessing_context="spawn") if workers else {}
        loader = DataLoader(stream, batch_size=4, collate_fn=collate_views, num_workers=workers,
                            pin_memory=True, generator=torch.Generator().manual_seed(0), **extra)
        mark = begin
        for step, batch in enumerate(loader, start+1):
            row = train_step(model, opt, schedule, step, batch)
            torch.cuda.synchronize()
            row.update(seconds=time.monotonic()-mark, peak_allocated=torch.cuda.max_memory_allocated(),
                       peak_reserved=torch.cuda.max_memory_reserved(), workers=workers)
            if step == start+1:
                row["resumed_from"] = start
            rows.append(row)
            if step in (2, 10):
                save_checkpoint(out / ("two.pt" if step == 2 else "ten.pt"), *state_args, rows, None)
            if step == 20:
                save_checkpoint(out / "continuous.pt", *state_args, rows, None)
                replay = replay_gate(out, state_args, rows, stream)
                rows, _ = restore(out / "continuous.pt", *state_args, allowed_steps={20})
                print("10+10 comparison", replay)
            if step in SAVES:
                if any(p.grad is not None or p._version != ver for p, ver in versions):
                    raise RuntimeError("Frozen DINO changed")
                if not all(torch.stack([p.detach().isfinite().all() for p in model.parameters()
                                        if p.requires_grad]).tolist()):
                    raise FloatingPointError("Nonfinite smoke parameters")
                save_checkpoint(latest, *state_args, rows, replay)
                if step == 20:
                    for name in ("two.pt", "ten.pt", "continuous.pt"):
                        (out / name).unlink()
            if step in SAVES or step in (1, 2, 10):
                flush_rows(out, rows)
                print(out.name, step, "loss", row["loss"], "peak GiB", round(row["peak_reserved"]/2**30, 2))
            mark = time.monotonic()
    flush_rows(out, rows)
    result = dict(identity=identity, decoder_initial_sha256=digest, trainable=trainable,
                  last_segment_seconds=time.monotonic()-begin, last_segment_start=start,
                  files={n: file_sha(out/n) for n in ("identity.json", "train.jsonl", "latest.pt")},
                  **summarize(rows, replay))
    write_json(summary, result)
    return result


def run(args):
    from mmengine.config import Config

    for root, expected in ((PROJECT_ROOT, args.expected_sha), (args.rein_root, REIN_SHA)):
        if git(root, "rev-parse", "HEAD") != expected or git(root, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError(f"Git identity mismatch at {root}")
    cfg = read_json(CONFIG)
    validate(cfg, read_json(PROJECT_ROOT / "docs/causalq_v1224/p01_final_acceptance.json"))
    historical = read_json(PROJECT_ROOT / "docs/causalq_scs/p4_acceptance.json")
    runtime = evaluation_runtime()
    if not historical["accepted"] or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Need accepted A4 and BF16 GPU")
    pairs = build_source_datasets(args.gta_root, None, None)[0].pairs
    pipeline = Config.fromfile(str(args.rein_root / REIN_TRAIN_CONFIG)).train_pipeline[2:6]
    if [item["type"] for item in pipeline] != [
            "RandomChoiceResize", "RandomCrop", "RandomFlip", "PhotoMetricDistortion"]:
        raise ValueError("Unexpected upstream geometry")
    pipeline = paired_pipeline(pipeline)
    write_json(args.output / "i0.json", dict(matched_inputs_equal=True, reuse_historical_i0=False,
                                             samples=preflight(pairs, pipeline), pipeline=pipeline))
    context_preflight(pairs, pipeline, args.output)
    common = dict(git_sha=args.expected_sha, rein_sha=REIN_SHA, clean=True, recipe=cfg, seed=0,
                  config_sha256=file_sha(CONFIG), source=source_manifest_metadata(), runtime=runtime,
                  gpu=torch.cuda.get_device_name(0), gpu_bytes=torch.cuda.get_device_properties(0).total_memory,
                  python=sys.version, executable=sys.executable, gta_root=str(args.gta_root))
    jobs = {}
    for backbone, arms in JOBS.items():
        anchor = historical["jobs"][backbone + "_A4_s0"]["summary"]
        old = anchor["identity"]
        weights = old["weight_files"]
        if (runtime != old["runtime"] or cfg["model"] != old["recipe"] or old["source"] != common["source"]
                or old["rein_sha"] != REIN_SHA or cfg["precision"] != old["precision"]
                or any(file_sha(path) != digest for path, digest in weights.items())):
            raise ValueError("A4 provenance differs")
        for arm in arms:
            job = f"{backbone}_{arm}_s0"
            identity = dict(**common, job=job, backbone=backbone, arm=arm, weight_files=weights,
                            historical_sha=old["git_sha"])
            jobs[job] = smoke(args, pairs, pipeline, identity, anchor["decoder_initial_sha256"])
            gc.collect()
            torch.cuda.empty_cache()
    write_json(args.output / "report.json", dict(jobs=jobs, git_sha=args.expected_sha,
                                                formal_updates=0, target_data_accessed=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha", required=True)
    for key in ("rein-root", "gta-root", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    if not all(path.is_absolute() for path in (args.gta_root, args.rein_root, args.output)):
        parser.error("Absolute paths required")
    if args.output.resolve().is_relative_to(PROJECT_ROOT.resolve()):
        parser.error("Output must be outside release checkout")
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
