"""Evaluate locked SCS checkpoints on Cityscapes and run paired GTA5 diagnostics."""

import argparse
import importlib
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from causalq.datasets.label_space import TRAIN_ID_PALETTE
from causalq.datasets.segmentation import IMAGENET_MEAN, IMAGENET_STD
from causalq.datasets.strict_source import build_source_datasets
from causalq.interventions.style import StyleInterventionBank
from causalq.runtime.hpi_source_loader import diagnostic_seeds
from causalq.runtime.hpi_target import NativeTargetDataset
from causalq.runtime.identity import file_sha, write_json
from causalq.runtime.input_stream import worker_init
from causalq.runtime.scs_diagnostics import intervention_statistics, layer_statistics, query_slot_cosine, semantic_scores
from causalq.runtime.scs_evaluation import confusion_on_device, slide_predictions, source_metrics
from tools.evaluate_scs_source import make_models
from tools.probe_scs_rein_runtime import PROJECT_ROOT, REIN_SHA, git
from tools.train_scs_p4 import loader_workers, read_json


CITY_IDS = PROJECT_ROOT / "manifests/cityscapes_val500.txt"
CITY_SHA = "3960bb34afdfbbc6a5a5be887626d7ab03196691de54d0c00eb047153e03ab4c"
SOURCE_IDS = PROJECT_ROOT / "experiments/LORA_CAUSALQ_1114/phase45_source128.txt"
SOURCE_SELECTION_SHA = "0c0e092926f88e3a0dd6c97701e5cd3e01ef8feb4359a37967123b1813e67093"
INTERVENTION_IMAGES = 16


def target_job(model, dataset, out, identity):
    path = out / "city_progress.json"
    matrix = torch.zeros(19, 19, device="cuda", dtype=torch.int64)
    done = 0
    files = []
    if path.is_file():
        state = read_json(path)
        done, files = state["images"], state["files"]
        previous_counts = torch.tensor(state["confusion"])
        if (state["identity"] != identity or not 0 <= done <= len(dataset) or len(files) != done
                or previous_counts.shape != matrix.shape or previous_counts.dtype != torch.int64
                or (previous_counts < 0).any()):
            raise ValueError("Invalid Cityscapes progress identity")
        matrix.copy_(previous_counts)
    if done < len(dataset):
        workers = min(4, loader_workers(8))
        options = dict(batch_size=None, num_workers=workers, pin_memory=True)
        if workers:
            options.update(multiprocessing_context="spawn", worker_init_fn=worker_init, prefetch_factor=1)
        for done, sample in enumerate(DataLoader(Subset(dataset, range(done, len(dataset))), **options),
                                      start=done + 1):
            image = sample["image"].cuda(non_blocking=True)
            label = sample["label"].cuda(non_blocking=True)
            matrix += confusion_on_device(slide_predictions([model], image), label)[0]
            files.append([sample["id"], sample["image_sha256"], sample["label_sha256"]])
            if done % 32 == 0 or done == len(dataset):
                write_json(path, dict(identity=identity, images=done, files=files, confusion=matrix.tolist()))
                print(f"{out.name} Cityscapes {done}/{len(dataset)}", flush=True)
    if [row[0] for row in files] != list(dataset.ids):
        raise RuntimeError("Cityscapes coverage differs from the frozen manifest")
    return dict(images=done, files=files, **source_metrics(matrix))


def json_array(value):
    array = np.asarray(value)
    return np.where(np.isfinite(array), array, None).tolist()


def elementwise_mean(rows):
    array = np.asarray(rows, dtype=np.float64)
    valid = np.isfinite(array)
    counts = valid.sum(axis=0)
    totals = np.where(valid, array, 0).sum(axis=0)
    return json_array(np.divide(totals, counts, out=np.full(totals.shape, np.nan), where=counts > 0))


def crop_and_views(sample, style):
    label, image = sample["label"], sample["image"]
    h, w = label.shape
    if min(h, w) < 512:
        raise ValueError("GTA5 diagnostics require a valid 512px center crop")
    top, left = (h - 512) // 2, (w - 512) // 2
    region = (slice(top, top + 512), slice(left, left + 512))
    image = image[:, *region].unsqueeze(0)
    seeds = diagnostic_seeds(sample["id"])
    styled = [style.photometric_view_with_trace(image, generator=torch.Generator().manual_seed(seed))
              for seed in seeds]
    return torch.cat([image, *(view for view, _ in styled)]), label[region], dict(
        box=[top, left, top + 512, left + 512], seeds=seeds, style_parameters=[trace for _, trace in styled])


def save_preview(path, views, label, scores):
    mean = views.new_tensor(IMAGENET_MEAN)[None, :, None, None]
    std = views.new_tensor(IMAGENET_STD)[None, :, None, None]
    rgb = ((views[:2] * std + mean).clamp(0, 1).permute(0, 2, 3, 1) * 255).byte().cpu().numpy()
    palette = np.zeros((256, 3), dtype=np.uint8)
    palette[:19] = TRAIN_ID_PALETTE
    predictions = palette[scores[:2].argmax(dim=1).cpu().numpy()]
    labels = palette[label.cpu().numpy()]
    top = np.concatenate((rgb[0], rgb[1], labels), axis=1)
    bottom = np.concatenate((predictions[0], predictions[1], labels), axis=1)
    Image.fromarray(np.concatenate((top, bottom), axis=0)).save(path)


def query_gradient_probe(model, image, label):
    injector = model.backbone.injector
    query_bank = injector.query_bank
    queries = {}
    scores = semantic_scores(model, image, observe=lambda layer, _memory, _mass, _aux, query:
                             queries.update({layer: query}))
    loss = F.cross_entropy(scores, label[None], ignore_index=255)
    *pieces, total = torch.autograd.grad(loss, (*queries.values(), query_bank))
    terms = [piece.sum(dim=0).reshape(query_bank.shape[-3:]) for piece in pieces]
    reconstructed = sum(terms) if injector.config.query_sharing == "shared" else torch.stack(terms)
    difference = (reconstructed - total).abs().max().item()
    torch.testing.assert_close(reconstructed, total, atol=1e-7, rtol=2e-4)
    return {"per_layer_norm": {str(layer): float(term.norm()) for layer, term in zip(queries, terms)},
            "total_norm": float(total.norm()), "max_sum_difference": difference}


def diagnostics(model, dataset, ids, out, identity, *,
                intervention_images=INTERVENTION_IMAGES, preview_images=3, gradient_probe=True,
                include_class_removal=False):
    index = {sample.sample_id: i for i, sample in enumerate(dataset.pairs)}
    records = out / "paired_records"
    records.mkdir(exist_ok=True)
    style = StyleInterventionBank()
    terminal = model.terminal
    prompter = model.backbone.prompter
    if terminal is not None:
        layers, bank = (terminal.last_layer,), terminal.query_bank(1)[0]
    elif prompter is not None:
        layers, bank = prompter.layers, prompter.query_bank
    else:
        injector = model.backbone.injector
        layers, bank = injector.config.selected_layers, injector.query_bank
    rows = []
    for position, sample_id in enumerate(ids):
        path = records / f"{sample_id}.json"
        if path.is_file():
            row = read_json(path)
            if row["id"] != sample_id or row["identity"] != identity:
                raise ValueError("Paired diagnostic record identity mismatch")
        else:
            views, label, trace = crop_and_views(dataset[index[sample_id]], style)
            views, label = views.cuda(), label.cuda()
            metrics = {}

            def observe(layer, memory, mass, aux, _query):
                metrics[str(layer)] = {key: json_array(tensor.cpu().numpy()) for key, tensor
                                       in layer_statistics(memory, mass, aux, label).items()}

            row = dict(id=sample_id, identity=identity, views=trace)
            with torch.no_grad():
                scores = semantic_scores(model, views, observe=observe)
                if position < preview_images:
                    save_preview(out / f"preview_{sample_id}.png", views, label, scores)
                if position < intervention_images:
                    classes = torch.unique(label[label != 255]).tolist()
                    if classes:
                        row["interventions"] = intervention_statistics(
                            model, views, label, scores, layers, classes, include_class=include_class_removal,
                        )
            if gradient_probe and position == 0 and label.ne(255).any().item():
                row["query_gradient"] = query_gradient_probe(model, views[:1], label)
            row["layers"] = metrics
            write_json(path, row)
        rows.append(row)
        if (position + 1) % 16 == 0:
            print(f"{out.name} GTA5 pairs {position + 1}/{len(ids)}", flush=True)
    means = {}
    for layer in map(str, layers):
        entries = [row["layers"][layer] for row in rows]
        means[layer] = {key: elementwise_mean([entry[key] for entry in entries]) for key in entries[0]}
        means[layer]["gt_observation_images"] = (np.asarray([e["gt_patch_area"] for e in entries]) > 0).sum(0).tolist()
        means[layer]["anchor_variance"] = float(np.mean(means[layer]["memory_anchor"][0]))
        means[layer]["residual_variance"] = float(np.mean(means[layer]["memory_residual"][0]))
    intervened = [row["interventions"] for row in rows if "interventions" in row]
    utilities = {str(layer): [r["layer_removal_utility"][str(layer)] for r in intervened] for layer in layers}
    effects = {}
    components = ("anchor", "residual", "class") if include_class_removal else ("anchor", "residual")
    for kind in components:
        effects[kind] = {
            name: float(np.mean([np.mean([cls[kind][name] for cls in r["last_layer_value_effect"].values()])
                                  for r in intervened]))
            for name in ("variance", "rms", "normalized_variance")
        } if intervened else None
    cosine = query_slot_cosine(bank)
    summary = dict(images=len(rows), layer_means=means, intervention_images=len(intervened),
                layer_removal={key: {"mean_ce_delta": float(np.mean(values)),
                                    "negative_fraction": float(np.mean(np.asarray(values) < 0))}
                               for key, values in utilities.items() if values},
                effect_means=effects, source_views=[{"id": row["id"], **row["views"]} for row in rows],
                query_gradient=rows[0].get("query_gradient"),
                within_class_query_cosine=None if cosine is None else cosine.cpu().tolist())
    if terminal is not None:
        summary["responsibility_basis"] = "terminal_cosine_softmax_over_slots"
    elif prompter is not None:
        summary["responsibility_basis"] = "patch_contextual_prompt_cosine_softmax_over_slots"
    if include_class_removal and intervened:
        summary["layer_mean_ce_delta_by_view"] = {
            str(layer): np.mean([r["layer_removal_utility_by_view"][str(layer)] for r in intervened], axis=0).tolist()
            for layer in layers
        }
        class_rows = [list(r["last_layer_class_value_utility"].values()) for r in intervened]
        summary["last_layer_class_utility"] = {
            key: np.mean([np.mean([row[key] for row in image], axis=0) for image in class_rows], axis=0).tolist()
            for key in ("ce_delta_by_view", "own_channel_abs_mean", "other_channel_abs_mean")
        }
        summary["last_layer_class_utility"]["image_class_pairs"] = sum(map(len, class_rows))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha", required=True)
    for name in ("rein-root", "gta-root", "city-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    for root, sha in ((PROJECT_ROOT, args.expected_sha), (args.rein_root, REIN_SHA)):
        if git(root, "rev-parse", "HEAD") != sha or git(root, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError(f"Git identity differs at {root}")
    source_pin = PROJECT_ROOT / "docs/causalq_scs/p5_source_selection.json"
    if file_sha(source_pin) != SOURCE_SELECTION_SHA or file_sha(CITY_IDS) != CITY_SHA:
        raise ValueError("Source selection or target manifest hash differs")
    source = read_json(source_pin)
    p4 = read_json(PROJECT_ROOT / "docs/causalq_scs/p4_acceptance.json")
    runtime = dict(torch=str(torch.__version__), cuda=torch.version.cuda)
    for name in ("transformers", "mmcv", "mmengine", "mmdet", "mmseg"):
        runtime[name] = importlib.import_module(name).__version__
    if source["protocol"]["runtime"] != runtime:
        raise RuntimeError("Runtime differs from frozen source selection")
    pins = {}
    for job, record in source["jobs"].items():
        pin = record["selected"]
        checkpoint = Path(pin["checkpoint"])
        summary = p4["jobs"][job]["summary"]
        if summary["candidate_sha256"][checkpoint.name] != pin["sha256"] or file_sha(checkpoint) != pin["sha256"]:
            raise ValueError(f"Selected checkpoint differs: {job}")
        pins[job] = dict(identity=summary["identity"], checkpoint=checkpoint, pin=pin)
    protocol = dict(git_sha=args.expected_sha, rein_sha=REIN_SHA, numbered_seed=0,
                    weights_selected_from_gta5=True, selection_sha256=SOURCE_SELECTION_SHA,
                    city_manifest_sha256=CITY_SHA, runtime=runtime, python=sys.version,
                    gpu=torch.cuda.get_device_name(), crop=512, stride=341, tile_batch=4,
                    formal_optimizer_updates=0)
    args.output.mkdir(parents=True, exist_ok=True)
    city = NativeTargetDataset(args.city_root, CITY_IDS.read_text().splitlines())
    jobs = {}
    for job, item in pins.items():
        out = args.output / job
        out.mkdir(exist_ok=True)
        model, = make_models(item["identity"], [(item["pin"]["step"], item["checkpoint"])], args.rein_root)
        identity = dict(protocol=protocol, checkpoint_sha256=item["pin"]["sha256"])
        target = target_job(model, city, out, identity)
        jobs[job] = dict(checkpoint_sha256=item["pin"]["sha256"], step=item["pin"]["step"],
                         source_miou=item["pin"]["miou"], cityscapes=target)
        del model
        torch.cuda.empty_cache()
    if any(j["cityscapes"]["files"] != next(iter(jobs.values()))["cityscapes"]["files"] for j in jobs.values()):
        raise ValueError("Cityscapes payload differs across jobs")
    write_json(args.output / "cityscapes.json", dict(protocol=protocol, jobs=jobs))
    holdout = build_source_datasets(args.gta_root, None, None)[1]
    ids = SOURCE_IDS.read_text().splitlines()
    if len(set(ids)) != len(ids) or len(ids) != 128 or set(ids) - {pair.sample_id for pair in holdout.pairs}:
        raise ValueError("Diagnostic manifest differs from frozen 128-image GTA5 holdout subset")
    protocol["diagnostic_manifest_sha256"] = file_sha(SOURCE_IDS)
    for job, item in pins.items():
        if item["identity"]["arm"] == "A0":
            jobs[job]["source_diagnostics"] = {"applicable": False, "reason": "No SCS query memory"}
            continue
        model, = make_models(item["identity"], [(item["pin"]["step"], item["checkpoint"])], args.rein_root)
        identity = dict(protocol=protocol, checkpoint_sha256=item["pin"]["sha256"])
        jobs[job]["source_diagnostics"] = diagnostics(model, holdout, ids, args.output / job, identity)
        del model
        torch.cuda.empty_cache()
    write_json(args.output / "report.json", dict(ok=True, protocol=protocol, jobs=jobs))


if __name__ == "__main__":
    main()
