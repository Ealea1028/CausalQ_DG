"""Schedule the two new paired SCS seeds on one AutoDL vGPU."""

import argparse
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import torch

from causalq.datasets.strict_source import build_source_datasets
from causalq.runtime.identity import file_sha, write_json
from causalq.runtime.scs_evaluation import CROP, STRIDE, TILE_BATCH
from tools.evaluate_scs_source import evaluate_job
from tools.probe_scs_rein_runtime import PROJECT_ROOT, REIN_SHA, git
from tools.train_scs_p4 import TOTAL_UPDATES, read_json


def jobs_for(config):
    return [(seed, arm, tuple(config["backbones"])) for seed in config["seeds"] for arm in config["arms"]]


def job_folder(root, backbone, arm, seed):
    return root / f"{backbone}_{arm}_s{seed}"


def choose_parallel(serial_seconds, parallel_seconds, peak_reserved, gpu_bytes):
    return parallel_seconds > 0 and serial_seconds / parallel_seconds >= 1.05 and peak_reserved <= 0.9 * gpu_bytes


def stop_workers(processes):
    active = [process for process in processes if process.poll() is None]
    for process in active:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for process in active:
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def train_group(args, backbones, arm, seed, until, logs, *, workers):
    started = time.monotonic()
    attempts = []
    try:
        for backbone in backbones:
            folder = job_folder(args.output, backbone, arm, seed)
            folder.mkdir(exist_ok=True)
            log = folder / f"train_{until:05d}_{time.time_ns()}.log"
            logs.append(log)
            command = [sys.executable, "-u", "-m", "tools.train_scs_p4", "--expected-sha", args.expected_sha,
                       "--rein-root", str(args.rein_root), "--gta-root", str(args.gta_root),
                       "--output", str(folder), "--backbone", backbone, "--arm", arm, "--seed", str(seed),
                       "--until", str(until), "--max-workers", str(workers)]
            with log.open("xb") as stream:
                process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            attempts.append((process, log))
            print(f"{folder.name} through step {until} log={log}", flush=True)
        while any(process.poll() is None for process, _ in attempts):
            if any(process.poll() not in (None, 0) for process, _ in attempts):
                break
            time.sleep(1)
        for process, log in attempts:
            status = process.poll()
            if status not in (None, 0):
                tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-80:])
                print(tail, flush=True)
                if len(backbones) > 1 and ("cuda out of memory" in tail.lower() or "cuda outofmemoryerror" in tail.lower()):
                    return None
                raise RuntimeError(f"Training failed with {status}: {log}")
    finally:
        stop_workers([process for process, _ in attempts])
    return time.monotonic() - started


def tune(args, config):
    path = args.output / "schedule.json"
    if path.is_file():
        schedule = read_json(path)
        if schedule["git_sha"] != args.expected_sha:
            raise ValueError("Existing schedule has a different release identity")
        return schedule["parallel"]
    backbones = config["backbones"]
    folders = [job_folder(args.output, name, "A4", 1) for name in backbones]
    result = {"git_sha": args.expected_sha, "parallel": False, "comparison_completed": False}
    if not any((folder / "latest.pt").exists() for folder in folders):
        logs = []
        serial = sum(train_group(args, (name,), "A4", 1, 300, logs, workers=10) for name in backbones)
        logs = []
        parallel = train_group(args, backbones, "A4", 1, 600, logs, workers=4)
        if parallel is not None:
            peak = sum(max(json.loads(line)["peak_reserved_bytes"]
                           for line in path.read_text().splitlines() if line.startswith('{"step"'))
                       for path in logs)
            gpu_bytes = read_json(folders[0] / "run.json")["gpu_bytes"]
            result.update(comparison_completed=True, serial_seconds=serial, parallel_seconds=parallel,
                          aggregate_speedup=serial / parallel, summed_peak_reserved_bytes=peak, gpu_bytes=gpu_bytes,
                          parallel=choose_parallel(serial, parallel, peak, gpu_bytes))
        else:
            result["reason"] = "CUDA OOM during the two-job trial"
    else:
        result["reason"] = "Partial scheduling trial exists; resume formal states serially"
    write_json(path, result)
    print(json.dumps(result), flush=True)
    return result["parallel"]


def validate_summaries(summaries, config, p3, sha, *, decoder_initial_by_seed=None):
    weights = {model["backbone"]: model["weight_files"] for model in p3["models"]}
    for seed, arm, backbones in jobs_for(config):
        for name in backbones:
            job = job_folder(Path("."), name, arm, seed).name
            summary = summaries[job]
            identity = summary["identity"]
            if (identity["git_sha"], identity["seed"], identity["arm"], identity["backbone"],
                identity["weight_files"], identity["config_sha256"], summary["completed_updates"],
                summary["target_data_accessed"]) != (
                    sha, seed, arm, name, weights[name], config["training_config_sha256"], TOTAL_UPDATES, False):
                raise ValueError(f"Unexpected formal training identity: {job}")
    for seed in config["seeds"]:
        initial = {row["decoder_initial_sha256"] for row in summaries.values() if row["identity"]["seed"] == seed}
        if len(initial) != 1:
            raise ValueError(f"Decoder initialization differs within seed {seed}")
        if decoder_initial_by_seed is not None and initial != {decoder_initial_by_seed[seed]}:
            raise ValueError(f"Decoder initialization differs from the paired A4 reference at seed {seed}")


def select_on_gta5(args, training):
    source_out = args.output / "source"
    source_out.mkdir(exist_ok=True)
    source_args = argparse.Namespace(output=source_out, p4_root=args.output, rein_root=args.rein_root)
    runtime = dict(torch=str(torch.__version__), cuda=torch.version.cuda)
    for name in ("transformers", "mmcv", "mmengine", "mmdet", "mmseg"):
        runtime[name] = importlib.import_module(name).__version__
    if any(row["identity"]["runtime"] != runtime for row in training.values()):
        raise ValueError("Runtime differs from formal training")
    holdout = build_source_datasets(args.gta_root, None, None)[1]
    if len(holdout) != 2497:
        raise RuntimeError("Expected complete GTA5 holdout")
    protocol = dict(git_sha=args.expected_sha, rein_sha=REIN_SHA, runtime=runtime,
                    crop=CROP, stride=STRIDE, tile_batch=TILE_BATCH, geometry="native_gta5",
                    amp="bf16_backbone_fp32_head", target_data_accessed=False,
                    training_sha256=file_sha(args.output / "training.json"))
    results = {}
    for job, summary in training.items():
        results[job] = evaluate_job(job, summary, holdout, source_args, protocol)
        torch.cuda.empty_cache()
    if len({job["selected"]["valid_pixels"] for job in results.values()}) != 1:
        raise ValueError("GTA5 valid-pixel totals differ between jobs")
    path = source_out / "selection.json"
    report = dict(ok=True, protocol=protocol, formal_optimizer_updates=0, jobs=results)
    if path.is_file() and read_json(path) != report:
        raise ValueError("Existing selection has different content")
    if not path.is_file():
        write_json(path, report)
    print(f"Source selection: {path}", flush=True)
    return report


def run_training(args, config, parallel, *, decoder_initial_by_seed=None):
    logs = []
    for seed, arm, backbones in jobs_for(config):
        if parallel:
            if train_group(args, backbones, arm, seed, TOTAL_UPDATES, logs, workers=4) is not None:
                continue
            parallel = False
            path = args.output / "schedule.json"
            write_json(path, dict(read_json(path), parallel=False, fallback="CUDA OOM during formal training"))
        for name in backbones:
            train_group(args, (name,), arm, seed, TOTAL_UPDATES, logs, workers=10)
    summaries = {}
    for seed, arm, backbones in jobs_for(config):
        for name in backbones:
            folder = job_folder(args.output, name, arm, seed)
            summaries[folder.name] = read_json(folder / "summary.json")
    validate_summaries(summaries, config, read_json(PROJECT_ROOT / "docs/causalq_scs/p3_acceptance.json"),
                       args.expected_sha, decoder_initial_by_seed=decoder_initial_by_seed)
    write_json(args.output / "training.json", dict(
        git_sha=args.expected_sha, jobs=summaries, schedule=read_json(args.output / "schedule.json")
    ))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha", required=True)
    for name in ("rein-root", "gta-root", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    for root, sha in ((PROJECT_ROOT, args.expected_sha), (args.rein_root, REIN_SHA)):
        if git(root, "rev-parse", "HEAD") != sha or git(root, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError(f"Git identity differs at {root}")
    config = read_json(PROJECT_ROOT / "configs/scs/confirmation.json")
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = run_training(args, config, tune(args, config))
    select_on_gta5(args, summaries)


if __name__ == "__main__":
    main()
