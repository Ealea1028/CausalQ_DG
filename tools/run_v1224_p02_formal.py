"""Train separate P02 arms from scratch and rank their four GTA-only candidates."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from causalq.datasets.strict_source import build_source_datasets, source_manifest_metadata
from causalq.models.backbone_factory import build_backbone
from causalq.models.scs_segmentor import SCSBackbone, build_scs_segmentor
from causalq.runtime.identity import file_sha, tree_digest, write_json
from causalq.runtime.input_stream import worker_init
from causalq.runtime.scs_evaluation import CROP, STRIDE, TILE_BATCH, select_source_checkpoint
from causalq.runtime.scs_source import REIN_TRAIN_CONFIG
from causalq.runtime.scs_training import TOTAL_UPDATES, build_scs_optimizer, scs_trainable_state
from causalq.runtime.v1224_training import check_history, restore, save_checkpoint, view_counts
from causalq.runtime.v1224_views import ViewSource, collate_views, paired_pipeline
from tools.accept_v1224_p02 import ACCEPTANCE, SMOKE_SHA
from tools.evaluate_scs_confirmation import evaluation_runtime
from tools.evaluate_scs_source import evaluate_job
from tools.probe_scs_rein_runtime import PROJECT_ROOT, REIN_SHA, git
from tools.run_v1224_p02 import CONFIG, JOBS, check_fallback, flush_rows, train_step, validate
from tools.train_scs_p4 import candidate, loader_workers, read_json, save_state

RELEASE = CONFIG.with_name("p02_formal.json")
BACKBONE = "dinov3_vitl16"
ARMS = ("I5", "I0", "I3", "I4", "I1", "I2")
INTERVAL = 1000
STEPS = (10000, 20000, 30000, 40000)


def validate_release(cfg, smoke, gate):
    validate(smoke, read_json(ACCEPTANCE.parent / "p01_final_acceptance.json"))
    expected = {f"{b}_{a}_s0" for b, arms in JOBS.items() for a in arms}
    if (cfg["stage"] != "P02-formal" or cfg["backbone"] != BACKBONE or cfg["seed"] != 0
            or tuple(cfg["arms"]) != ARMS or cfg["total_updates"] != TOTAL_UPDATES
            or cfg["resume_interval"] != INTERVAL or tuple(cfg["candidates"]) != STEPS
            or cfg["source_batch"] != 4 or cfg["target_data_accessed"] or cfg["reuse_smoke"]
            or not gate["accepted"] or gate["jobs"].keys() != expected
            or gate["git_sha"] != SMOKE_SHA or gate["archive_sha256"] != cfg["smoke_archive_sha256"]
            or gate["config_sha256"] != cfg["smoke_config_sha256"]
            or gate["target_data_accessed"] or gate["source"] != source_manifest_metadata()
            or any(r["completed_updates"] != 500 or not r["replay"]["inputs_equal"]
                   or not r["replay"]["reloaded_two"] or r["counts"]["fallback_rate"] > .05
                   for r in gate["jobs"].values())):
        raise ValueError("Unreleased formal recipe or missing smoke coverage")


def block_stats(rows, step):
    check_history(rows, step, offset=step-INTERVAL)
    return dict(step=step, counts=view_counts(rows), seconds=sum(r["seconds"] for r in rows),
                loss=sum(r["loss"] for r in rows)/len(rows), last_loss=rows[-1]["loss"],
                peak_reserved=max(r["peak_reserved"] for r in rows),
                peak_allocated=max(r["peak_allocated"] for r in rows),
                decoder_calls=sum(r["decoder_calls"] for r in rows),
                trajectory_sha256=tree_digest([r["samples"] for r in rows]))


def totals(blocks):
    counts = [b["counts"] for b in blocks]
    result = {k: dict(sum((Counter(c[k]) for c in counts), Counter())) for k in ("requested", "actual")}
    for k in ("fallback_c", "empty_overlap", "skipped_views"):
        result[k] = sum(c[k] for c in counts)
    result["fallback_rate"] = result["fallback_c"]/max(1, result["requested"].get("C", 0))
    return result


def check_saved(out, progress, step):
    blocks = progress["blocks"]
    if ([b["step"] for b in blocks] != list(range(INTERVAL, step+1, INTERVAL))
            or progress["candidate_sha256"].keys() != {candidate(out, s).name for s in STEPS if s <= step}):
        raise ValueError("Missing interval or candidate")
    for b in blocks:
        if file_sha(out / "blocks" / str(b["step"]) / "train.jsonl") != b["log_sha256"]:
            raise ValueError("Committed training log changed")
    for name, sha in progress["candidate_sha256"].items():
        if file_sha(out / name) != sha:
            raise ValueError("Candidate changed")


def checkpoint(out, state_args, rows, progress, step):
    identity, model, opt, scheduler = state_args
    stats = block_stats(rows, step)
    folder = out / "blocks" / str(step)
    folder.mkdir(parents=True, exist_ok=True)
    flush_rows(folder, rows)
    stats["log_sha256"] = file_sha(folder / "train.jsonl")
    progress["blocks"].append(stats)
    if step in STEPS:
        path = candidate(out, step)
        # A file left before the latest.pt commit belongs to an unfinished interval.
        save_state(path, dict(identity=identity, step=step, model=scs_trainable_state(model)))
        progress["candidate_sha256"][path.name] = file_sha(path)
    save_checkpoint(out / "latest.pt", identity, model, opt, scheduler, rows, progress, offset=step-INTERVAL)
    write_json(out / "progress.json", progress)
    print(out.name, "saved", step, "loss", round(stats["loss"], 5), "seconds", round(stats["seconds"], 1))


def train(out, identity, pairs, pipeline, rein_root, expected_decoder):
    out.mkdir(parents=True, exist_ok=True)
    ident_path = out / "identity.json"
    summary = out / "summary.json"
    if ident_path.exists():
        if read_json(ident_path)["identity"] != identity:
            raise ValueError("Incompatible training identity")
    else:
        write_json(ident_path, dict(identity=identity, started=datetime.now(timezone.utc).isoformat()))
    if summary.exists():
        prior = read_json(summary)
        if (prior["identity"] != identity or prior["completed_updates"] != TOTAL_UPDATES
                or prior["latest_sha256"] != file_sha(out / "latest.pt")):
            raise ValueError("Completed training differs")
        check_saved(out, prior, TOTAL_UPDATES)
        print(out.name, "already trained")
        return prior

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    native = build_backbone(BACKBONE, weights=Path(next(iter(identity["weight_files"]))).parent)
    recipe = identity["recipe"]
    adapter = SCSBackbone.from_recipe(native, recipe)
    torch.manual_seed(0)
    model = build_scs_segmentor(adapter, rein_root, recipe=recipe).cuda().train()
    opt, schedule = build_scs_optimizer(model)
    torch.manual_seed(0)
    digest = tree_digest({"head": model.head.state_dict(), "query": model.query_embed.state_dict()})
    if digest != expected_decoder or sum(p.numel() for p in model.parameters() if p.requires_grad) != 21799636:
        raise RuntimeError("A4 initialization mismatch")
    versions = [(p, p._version) for p in native.parameters()]
    state_args = (identity, model, opt, schedule)
    latest = out / "latest.pt"
    progress = dict(blocks=[], candidate_sha256={})
    if latest.exists():
        _, progress = restore(latest, *state_args, allowed_steps=range(INTERVAL, TOTAL_UPDATES+1, INTERVAL),
                              window_size=INTERVAL)
        check_saved(out, progress, schedule.last_epoch)
    start = schedule.last_epoch
    print(out.name, "start", start, "of", TOTAL_UPDATES)
    if start < TOTAL_UPDATES:
        stream = ViewSource(pairs, pipeline, arm=identity["arm"], seed=0, start=4*start, stop=4*TOTAL_UPDATES)
        workers = min(4, loader_workers(4))
        extra = dict(prefetch_factor=1, worker_init_fn=worker_init, multiprocessing_context="spawn") if workers else {}
        loader = DataLoader(stream, batch_size=4, collate_fn=collate_views, num_workers=workers,
                            pin_memory=True, generator=torch.Generator().manual_seed(0), **extra)
        torch.cuda.reset_peak_memory_stats()
        rows = []
        mark = time.monotonic()
        for step, batch in enumerate(loader, start+1):
            row = train_step(model, opt, schedule, step, batch)
            torch.cuda.synchronize()
            row.update(seconds=time.monotonic()-mark, peak_allocated=torch.cuda.max_memory_allocated(),
                       peak_reserved=torch.cuda.max_memory_reserved(), workers=workers)
            if step == start+1:
                row["resumed_from"] = start
            rows.append(row)
            if step % 100 == 0 or step == start+1:
                print(out.name, step, "loss", round(row["loss"], 5), "lr", row["lr"])
            if step % INTERVAL == 0:
                if any(p.grad is not None or p._version != v for p, v in versions):
                    raise RuntimeError("Frozen DINO changed")
                if not torch.stack([p.detach().isfinite().all() for p in model.parameters() if p.requires_grad]).all():
                    raise FloatingPointError("Nonfinite trained parameters")
                checkpoint(out, state_args, rows, progress, step)
                rows = []
            mark = time.monotonic()
    if schedule.last_epoch != TOTAL_UPDATES:
        raise RuntimeError("Short training run")
    check_saved(out, progress, TOTAL_UPDATES)
    blocks = progress["blocks"]
    counts = totals(blocks)
    check_fallback(counts, identity["arm"])
    seconds = sum(b["seconds"] for b in blocks)
    result = dict(identity=identity, **progress, counts=counts, latest_sha256=file_sha(latest),
                  completed_updates=TOTAL_UPDATES, decoder_initial_sha256=digest,
                  peak_allocated=max(b["peak_allocated"] for b in blocks),
                  peak_reserved=max(b["peak_reserved"] for b in blocks),
                  decoder_calls=sum(b["decoder_calls"] for b in blocks), training_hours=seconds/3600,
                  updates_per_s=TOTAL_UPDATES/seconds, sources_per_s=4*TOTAL_UPDATES/seconds,
                  views_per_s=8*TOTAL_UPDATES/seconds, target_data_accessed=False)
    write_json(summary, result)
    return result


def select(out, summary, dataset, rein_root):
    if len(dataset) != 2497:
        raise ValueError(f"Expected 2497 GTA5 holdout images, got {len(dataset)}")
    identity = summary["identity"]
    protocol = dict(git_sha=identity["git_sha"], rein_sha=REIN_SHA, runtime=identity["runtime"],
                    crop=CROP, stride=STRIDE, tile_batch=TILE_BATCH, geometry="native_gta5",
                    amp="bf16_backbone_fp32_head", target_data_accessed=False)
    # Reuse the historical evaluator including its 32-image atomic progress file.
    args = SimpleNamespace(output=out, p4_root=out.parent, rein_root=rein_root)
    result = evaluate_job(out.name, summary, dataset, args, protocol)
    if (result["images"] != 2497 or tuple(c["step"] for c in result["candidates"]) != STEPS
            or result["selected"] != select_source_checkpoint(result["candidates"])):
        raise ValueError("Incomplete source selection")
    for row in result["candidates"]:
        if file_sha(candidate(out, row["step"])) != row["sha256"]:
            raise ValueError("Candidate changed during evaluation")
    record = dict(protocol=protocol, job=out.name, training_sha=identity["git_sha"],
                  formal_optimizer_updates=0, **result)
    path = out / "selection.json"
    if path.exists() and read_json(path) != record:
        raise ValueError("Existing selection differs")
    write_json(path, record)
    print(out.name, "selected", result["selected"]["step"], "mIoU", result["selected"]["miou"])
    return {k: result["selected"][k] for k in ("step", "miou", "sha256", "valid_pixels")}


def run(args):
    from mmengine.config import Config

    for root, expected in ((PROJECT_ROOT, args.expected_sha), (args.rein_root, REIN_SHA)):
        if git(root, "rev-parse", "HEAD") != expected or git(root, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError(f"Git identity mismatch at {root}")
    cfg, smoke, gate = map(read_json, (RELEASE, CONFIG, ACCEPTANCE))
    validate_release(cfg, smoke, gate)
    if file_sha(CONFIG) != cfg["smoke_config_sha256"] or file_sha(ACCEPTANCE) != cfg["acceptance_sha256"]:
        raise ValueError("Smoke recipe or acceptance file changed")
    historical = read_json(PROJECT_ROOT / "docs/causalq_scs/p4_acceptance.json")
    anchor = historical["jobs"][BACKBONE + "_A4_s0"]["summary"]
    old = anchor["identity"]
    runtime = evaluation_runtime()
    if (not historical["accepted"] or not torch.cuda.is_bf16_supported() or old["rein_sha"] != REIN_SHA
            or runtime != gate["environment"]["runtime"] or runtime != old["runtime"]
            or old["recipe"] != smoke["model"] or old["precision"] != smoke["precision"]
            or any(file_sha(p) != h for p, h in old["weight_files"].items())):
        raise ValueError("Runtime, model or weights differ from accepted A4")
    pipeline = paired_pipeline(Config.fromfile(str(args.rein_root / REIN_TRAIN_CONFIG)).train_pipeline[2:6])
    if json.loads(json.dumps(pipeline)) != gate["pipeline"]:
        raise ValueError("Unverified training geometry")
    train_set, holdout = build_source_datasets(args.gta_root, None, None)
    if len(train_set) != 22469 or len(holdout) != 2497:
        raise ValueError("GTA5 split mismatch")
    common = dict(git_sha=args.expected_sha, rein_sha=REIN_SHA, clean=True, seed=0, backbone=BACKBONE,
                  recipe=smoke["model"], runtime=runtime, weight_files=old["weight_files"],
                  source=source_manifest_metadata(), gta_root=str(args.gta_root), precision=smoke["precision"],
                  config_sha256=file_sha(RELEASE), release=cfg, geometry=smoke["geometry"],
                  slots=smoke["slots"], python=sys.version, executable=sys.executable,
                  gpu=torch.cuda.get_device_name(0), gpu_bytes=torch.cuda.get_device_properties(0).total_memory)
    chosen = {}
    for arm in (ARMS if args.arm == "all" else (args.arm,)):
        job = f"{BACKBONE}_{arm}_s0"
        out = args.output / job
        identity = dict(**common, job=job, arm=arm)
        summary = train(out, identity, train_set.pairs, pipeline, args.rein_root, anchor["decoder_initial_sha256"])
        gc.collect()
        torch.cuda.empty_cache()
        chosen[job] = select(out, summary, holdout, args.rein_root)
        if len({s["valid_pixels"] for s in chosen.values()}) != 1:
            raise ValueError("GTA5 coverage differs")
        write_json(args.output / f"report_{args.arm}.json",
                   dict(git_sha=args.expected_sha, jobs=chosen, formal_updates=len(chosen)*TOTAL_UPDATES,
                        target_data_accessed=False))
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha", required=True)
    parser.add_argument("--arm", choices=("all", *ARMS), required=True)
    for key in ("rein-root", "gta-root", "output"):
        parser.add_argument("--"+key, required=True, type=Path)
    args = parser.parse_args()
    if (not all(p.is_absolute() for p in (args.rein_root, args.gta_root, args.output))
            or args.output.resolve().is_relative_to(PROJECT_ROOT.resolve())
            or args.output.name != args.expected_sha):
        parser.error("Need absolute paths and an external SHA-specific output")
    run(args)


if __name__ == "__main__":
    main()
