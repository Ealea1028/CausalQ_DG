"""Complete T2/T3 on 112 GTA5 holdout images and select T4 actions on training data."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from causalq.datasets.strict_source import build_source_datasets
from causalq.interventions.style import StyleInterventionBank
from causalq.runtime.identity import file_sha, tree_digest, write_json
from causalq.runtime.input_stream import input_seed
from causalq.runtime.scs_diagnostics import semantic_scores
from causalq.runtime.v1224_context import read_context
from causalq.runtime.v1224_fixed import calibrate, calibration_ids
from causalq.runtime.v1224_slots import capture_memory, slot_effects
from tools.evaluate_scs_mechanisms import EVIDENCE, evaluation_runtime, locked_a4_pins
from tools.evaluate_scs_selected import SOURCE_IDS, crop_and_views
from tools.evaluate_scs_source import make_models
from tools.probe_scs_rein_runtime import PROJECT_ROOT, REIN_SHA, git
from tools.train_scs_p4 import read_json


def utility(ce):
    static = ce["off"] - ce["00"]
    key = ce["00"] - ce["10"]
    value = ce["00"] - ce["01"]
    interaction = ce["10"] + ce["01"] - ce["11"] - ce["00"]
    read = ce["00"] - ce["11"]
    if abs(read - (key + value + interaction)) > 1e-10:
        raise ArithmeticError("Inconsistent K/V decomposition")
    return dict(static=static, read=read, key=key, value=value, interaction=interaction)


def paired_views(sample, train, style):
    from mmseg.datasets.transforms import PhotoMetricDistortion

    history, label, trace = crop_and_views(sample, style)
    ref = history[:1]
    sample_id = sample["id"]
    def seed(purpose):
        return input_seed(0, 0, sample_id, purpose)

    bgr = (style._unit(ref)[0].permute(1, 2, 0).mul(255).round().byte().numpy()[:, :, ::-1].copy())
    state = np.random.get_state()
    try:
        np.random.seed(seed("P") % 2**32)
        photo = PhotoMetricDistortion()(dict(img=bgr))["img"]
    finally:
        np.random.set_state(state)
    rgb = torch.from_numpy(photo[:, :, ::-1].copy()).permute(2, 0, 1).float()[None] / 255
    photo = style._normalize(rgb, ref.dtype)
    index = seed("donor") % len(train)
    donor = train[index]
    h, w = donor["label"].shape
    dy, dx = (h - 512) // 2, (w - 512) // 2
    donor_rgb = style._unit(donor["image"][None, :, dy:dy+512, dx:dx+512])
    spectrum = torch.fft.fft2(style._unit(ref))
    amplitude = spectrum.abs()
    strength = torch.empty(()).uniform_(0.1, 0.35, generator=torch.Generator().manual_seed(seed("F"))).item()
    mixed = amplitude.lerp(torch.fft.fft2(donor_rgb).abs(), strength)
    raw = torch.fft.ifft2(mixed * (spectrum / amplitude.clamp_min(1e-8))).real
    fourier = style._normalize(raw, ref.dtype)
    y, x, bottom, right = trace["box"]
    trace.update(photo_seed=seed("P") % 2**32, donor=donor["id"], donor_box=[dy, dx, dy+512, dx+512],
                 donor_sha256=file_sha(train.pairs[index].image),
                 strength=strength, clipped=float(((raw < 0) | (raw > 1)).float().mean()),
                 fourier_rgb_mae=float((raw.clamp(0, 1) - style._unit(ref)).abs().mean()),
                 flip=False)
    views = dict(reference=(ref, {"full": label}), P=(photo, {"full": label}), F=(fourier, {"full": label}))
    # Fixed horizontal displacement on the native GTA5 canvas. Never count a substitute as C.
    offset = 128 if right + 128 <= sample["label"].shape[1] else -128
    if x + offset < 0:
        trace["context_missing"] = "no_horizontal_128px_shift"
        return history, label, views, trace
    shifted = sample["image"][None, :, y:bottom, x+offset:right+offset]
    shifted_gt = sample["label"][y:bottom, x+offset:right+offset]
    ref_gt, crop_gt = torch.full_like(label, 255), torch.full_like(label, 255)
    a, b = (slice(128, None), slice(None, -128)) if offset > 0 else (slice(None, -128), slice(128, None))
    if not torch.equal(label[:, a], shifted_gt[:, b]):
        raise ValueError("Crop label alignment differs")
    if not label[:, a].ne(255).any():
        trace["context_missing"] = "no_supervised_overlap"
        return history, label, views, trace
    ref_gt[:, a], crop_gt[:, b] = label[:, a], shifted_gt[:, b]
    trace["context_box"] = [y, x+offset, bottom, right+offset]
    views["reference"][1]["overlap"] = ref_gt
    views["C"] = shifted, {"overlap": crop_gt}
    return history, label, views, trace


def metrics(scores, label):
    valid = label != 255
    truth = label[valid]
    if not truth.numel():
        raise ValueError("Empty diagnostic region")
    scores = scores[0, :, valid].T.float()
    truth_score = scores.gather(1, truth[:, None])
    other = scores.scatter(1, truth[:, None], -torch.inf).amax(1)
    counts = torch.bincount(truth * 19 + scores.argmax(1), minlength=361)
    return dict(ce=float(F.cross_entropy(scores, truth)), margin=float((truth_score[:, 0] - other).mean()),
                valid_pixels=truth.numel(), confusion=counts.reshape(19, 19).tolist())


def score_difference(scores, reference):
    delta = (scores - reference).abs()
    return dict(max_abs=float(delta.max()), max_relative=float((delta / reference.abs().clamp_min(1e-6)).max()),
                argmax_agreement=float((scores.argmax(1) == reference.argmax(1)).float().mean()))


def diagnose(model, data, recipe, historical):
    history, label, views, trace = data
    history, label = history.cuda(), label.cuda()
    full = semantic_scores(model, history)
    def per_view(pred):
        losses = F.cross_entropy(pred, label.expand(len(pred), -1, -1), ignore_index=255, reduction="none")
        return losses.flatten(1).sum(1) / label.ne(255).sum()
    baseline = per_view(full)
    t0 = {}
    for layer in recipe["layers"]:
        disabled = semantic_scores(model, history, disabled_layers=(layer,))
        delta = per_view(disabled) - baseline
        t0[layer] = dict(off_minus_full=delta.tolist())
        if historical is not None:
            expected = delta.new_tensor(historical[str(layer)])
            t0[layer].update(historical=expected.tolist(), max_historical_error=float((delta - expected).abs().max()))
    t1 = {}
    for name, (image, regions) in views.items():
        image = image.cuda()
        regions = {k: v.cuda() for k, v in regions.items()}
        prefixes = {}
        full = semantic_scores(model, image, capture_prefix=lambda p: prefixes.update({p.layer: p}))
        base = {k: metrics(full, v) for k, v in regions.items()}
        fp32 = semantic_scores(model, image, backbone_amp=False)
        entry = dict(fp32_reference=score_difference(full, fp32), layers={})
        for layer in recipe["layers"]:
            actions = {"11": base}
            for action in recipe["actions"]:
                if action == "11":
                    continue
                scores = semantic_scores(model, image, actions={layer: action}, resume_prefix=prefixes[layer])
                actions[action] = {k: metrics(scores, v) for k, v in regions.items()}
            entry["layers"][layer] = dict(actions=actions, utility={
                k: utility({a: stats[k]["ce"] for a, stats in actions.items()}) for k in regions})
        t1[name] = entry
    return dict(trace=trace, t0_full_ce=baseline.tolist(), t0=t0, t1=t1)


def release_ids(recipe, smoke):
    ids = SOURCE_IDS.read_text().splitlines()[:16]
    if (not smoke["accepted"] or smoke["protocol"]["git_sha"] != recipe["smoke_sha"]
            or smoke["archive_sha256"] != recipe["smoke_archive_sha256"]
            or smoke["protocol"]["sample_ids"] != ids[:2] or len(smoke["records"]) != 12
            or ids != recipe["sample_ids"] or len(set(ids)) != 16
            or recipe["layers"] != [12, 16, 20, 24] or recipe["actions"] != ["off", "00", "10", "01", "11"]
            or recipe["t1_views"] != ["reference", "P", "F", "C"]):
        raise ValueError("P01 requires the accepted two-image run and the 16-image release recipe")
    for job, pin in recipe["jobs"].items():
        if (smoke["weights"][job]["checkpoint_sha256"] != pin["checkpoint"]
                or set(pin["historical_off_minus_full"]) != set(ids)):
            raise ValueError(f"Unverified P01 job: {job}")
    return ids


def batch_ids(config, recipe, previous):
    ids = SOURCE_IDS.read_text().splitlines()
    if (not previous["accepted"] or previous["protocol"]["git_sha"] != config["replication_sha"]
            or previous["archive_sha256"] != config["replication_archive_sha256"]
            or config["replication_recipe_sha256"] != previous["protocol"]["config_sha256"]
            or config["manifest_sha256"] != recipe["manifest_sha256"]
            or config["t0_t1_indices"] != [16, 128] or config["t2_t3_indices"] != [0, 16]
            or config["intervention_layers"] != [20, 24] or len(set(ids)) != len(ids) or len(ids) != 128
            or ids[:16] != previous["protocol"]["sample_ids"] or ids[:16] != recipe["sample_ids"]
            or set(previous["records"]) != {f"{job}/{sid}.json" for job in recipe["jobs"] for sid in ids[:16]}):
        raise ValueError("Expected complete 16-image acceptance and disjoint P01 batches")
    return ids


def measure_call(fn, *args):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = fn(*args)
    torch.cuda.synchronize()
    return dict(result=result, seconds=time.perf_counter() - start,
                peak_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved())


def pilot(model, data, sid):
    _, label, views, trace = data
    image = views["reference"][0].cuda()
    prefixes = {}
    full, memory = capture_memory(model, image, capture_prefix=lambda p: prefixes.update({p.layer: p}))
    args = (model, image, label)
    t2 = measure_call(read_context, *args, sid, prefixes, full)
    t3 = measure_call(slot_effects, *args, views, prefixes, full, memory)
    return dict(trace=trace, t2=t2, t3=t3)


@torch.no_grad()
def run(args):
    for root, expected in ((PROJECT_ROOT, args.expected_sha), (args.rein_root, REIN_SHA)):
        if git(root, "rev-parse", "HEAD") != expected or git(root, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError(f"Git identity differs at {root}")
    config = PROJECT_ROOT / "configs/v1224/p01_final.json"
    final = read_json(config)
    extension = read_json(PROJECT_ROOT / "docs/causalq_v1224/p01_extension_acceptance.json")
    release_file = config.with_name("p01_128.json")
    if (not extension["accepted"] or extension["archive_sha256"] != final["extension_archive_sha256"]
            or extension["protocol"]["git_sha"] != final["extension_sha"]
            or file_sha(release_file) != final["extension_config_sha256"]
            or extension["counts"] != {"t2": 96, "t3": 96, "t0_t1": 672}
            or final["t2_t3_indices"] != [16, 128] or final["intervention_layers"] != [20, 24]
            or final["manifest_sha256"] != file_sha(SOURCE_IDS)):
        raise ValueError("Expected accepted extension and disjoint final P01 recipe")
    release = read_json(release_file)
    recipe_file = config.with_name("p01_16.json")
    if file_sha(recipe_file) != release["replication_recipe_sha256"]:
        raise ValueError("Replication recipe differs")
    recipe = read_json(recipe_file)
    previous = read_json(PROJECT_ROOT / "docs/causalq_v1224/p01_16_acceptance.json")
    all_ids = batch_ids(release, recipe, previous)
    ids = all_ids[16:]
    evidence = {}
    for key in EVIDENCE:
        path = PROJECT_ROOT / f"docs/causalq_scs/{key}.json"
        if file_sha(path) != recipe["evidence_sha256"][key]:
            raise ValueError(f"Evidence digest differs for {key}")
        evidence[key] = read_json(path)
    runtime = evaluation_runtime()
    backbones = read_json(PROJECT_ROOT / "configs/scs/confirmation.json")["backbones"]
    pins = locked_a4_pins(evidence, backbones, runtime)
    if (file_sha(SOURCE_IDS) != recipe["manifest_sha256"]
            or set(pins) != set(recipe["jobs"]) or len(pins) != 6):
        raise ValueError("P01 source manifest or checkpoint set differs")
    train, val = build_source_datasets(args.gta_root, None, None)
    index = {pair.sample_id: i for i, pair in enumerate(val.pairs)}
    train_index = {pair.sample_id: i for i, pair in enumerate(train.pairs)}
    fixed_ids = calibration_ids(train_index, index, final["t4"])
    if not set(all_ids).issubset(index) or all_ids != extension["protocol"]["sample_ids"]:
        raise ValueError("Missing GTA5 diagnostic images")
    style = StyleInterventionBank()
    protocol = dict(git_sha=args.expected_sha, rein_sha=REIN_SHA, runtime=runtime, python=sys.version,
                    cudnn=torch.backends.cudnn.version(), interpreter=sys.executable,
                    gpu=torch.cuda.get_device_name(), config_sha256=file_sha(config), sample_ids=ids,
                    calibration_ids_sha256=final["t4"]["ids_sha256"], extension_archive=extension["archive_sha256"],
                    manifest_sha256=file_sha(SOURCE_IDS), formal_optimizer_updates=0, target_data_accessed=False)
    if (args.output / "protocol.json").exists() and read_json(args.output / "protocol.json") != protocol:
        raise ValueError("Previous launch identity differs")
    write_json(args.output / "protocol.json", protocol)
    records = {}
    policies = {}
    timings = {"t2": [], "t3": []}
    for job, pin in pins.items():
        picked = pin["selected"]
        if picked["sha256"] != recipe["jobs"][job]["checkpoint"]:
            raise ValueError(f"Checkpoint differs for {job}")
        model, = make_models(pin["identity"], [(picked["step"], Path(picked["checkpoint"]))], args.rein_root)
        before = tree_digest(model.state_dict())
        if before != previous["weights"][job]["model_sha256"]:
            raise ValueError(f"Loaded model differs from replication: {job}")
        calibration = args.output / job / "t4"
        fixed_identity = dict(job=job, weights=before, checkpoint=picked["sha256"],
                              git_sha=args.expected_sha, config_sha256=protocol["config_sha256"])
        policies[job] = calibrate(model, train, train_index, fixed_ids, calibration, fixed_identity)
        for path in calibration.glob("calibration_*.json"):
            records[path.relative_to(args.output).as_posix()] = file_sha(path)
        for sid in ids:
            data = paired_views(val[index[sid]], train, style)
            path = args.output / job / f"{sid}.json"
            identity = dict(protocol=protocol, job=job, id=sid, weights=before, checkpoint=picked["sha256"],
                            views_digest=tree_digest(data[2]), backbone_files=pin["identity"]["weight_files"],
                            producer=pin["identity"]["git_sha"], source_files={
                                kind: file_sha(getattr(val.pairs[index[sid]], kind)) for kind in ("image", "label")})
            checksum = path.with_suffix(".sha256")
            if path.exists() and checksum.exists():
                row = read_json(path)
                if file_sha(path) != checksum.read_text().strip() or row["identity"] != identity:
                    raise ValueError(f"Resume identity differs at {path}")
            else:
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                row = pilot(model, data, sid)
                torch.cuda.synchronize()
                peak = max(row["t3"]["peak_bytes"], row["t2"]["peak_bytes"])
                row.update(identity=identity, seconds=time.perf_counter()-start, peak_bytes=peak)
                write_json(path, row)
                temporary = checksum.with_suffix(".partial")
                temporary.write_text(file_sha(path) + "\n")
                temporary.replace(checksum)
            for name in ("t2", "t3"):
                timings[name].append(row[name]["seconds"])
            records[f"{job}/{sid}.json"] = file_sha(path)
            print(f"{job} {sid} completed", flush=True)
        after = tree_digest(model.state_dict())
        if before != after:
            raise ValueError(f"Model state changed for {job}")
        write_json(args.output / job / "weights.json", dict(before=before, after=after))
        del model
        torch.cuda.empty_cache()
    counts = {key: len(values) for key, values in timings.items()}
    counts["t4"] = sum(p["used"] + p["empty"] for p in policies.values())
    ok = counts == {"t2": 672, "t3": 672, "t4": 3072} and len(records) == 864
    write_json(args.output / "report.json", dict(ok=ok, records=records, protocol=protocol,
                                               counts=counts, seconds={k: sum(v) for k, v in timings.items()},
                                               fixed_policies=policies))
    if not ok:
        raise ValueError("Review final P01 coverage in report.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha", required=True)
    for name in ("rein-root", "gta-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
