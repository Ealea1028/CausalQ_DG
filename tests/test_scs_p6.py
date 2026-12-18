import pytest
import torch

from causalq.runtime.identity import file_sha
from tools import profile_scs_p6 as profile
from tools.scs_results import STEPS, accepted_runs


def test_p6_matrix_includes_all_paired_cqe_controls():
    runs = accepted_runs()
    assert len(runs) == 72
    assert sum(r["selected"]["step"] == 30000 for r in runs.values()) == 5
    for backbone in ("dinov2_vitl14_hpi_p16", "dinov3_vitl16"):
        for seed in range(3):
            a, e = (runs[f"{backbone}_{arm}_s{seed}"] for arm in ("A4", "E_cqe"))
            assert e["identity"]["recipe"] == {**a["identity"]["recipe"], "cqe_weight": 1.0}
            assert e["diagnostics"]["intervention_images"] == 16
            assert e["identity"]["runtime"] == a["identity"]["runtime"]
            assert e["selected"]["valid_classes"] == e["cityscapes"]["valid_classes"] == 19


@pytest.mark.parametrize("step", [30000, 40000])
def test_cleanup_preserves_pin_and_skips_unverified_job(tmp_path, step):
    for name in ["latest.pt", "summary.json", "other.pt"] + [f"source_candidate_{s}.pt" for s in STEPS]:
        (tmp_path / name).write_bytes(name.encode())
    locked = tmp_path / f"source_candidate_{step}.pt"
    pin = dict(checkpoint=str(locked), step=step, sha256=file_sha(locked))
    unused = set(profile.unused_files(pin))
    assert unused == {tmp_path / "latest.pt"} | {tmp_path / f"source_candidate_{s}.pt" for s in STEPS if s != step}
    locked.write_bytes(b"changed")
    assert not list(profile.unused_files(pin))
    locked.unlink()
    assert not list(profile.unused_files(pin))


def test_p6_synchronized_latency_excludes_warmups(monkeypatch):
    events = []
    monkeypatch.setattr(profile, "slide_predictions", lambda models, image: events.append(image))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: events.append("reset"))
    for name in ("max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda: 100)
    monkeypatch.setattr(profile.time, "perf_counter", iter([1, 1.01, 2, 2.02]).__next__)
    result = profile.measure(None, ["first", "second"], 2)
    assert events == ["first", "first", "sync", "reset", "first", "sync", "second", "sync"]
    assert result["samples_ms"] == pytest.approx([10, 20])
    assert result["median_ms"] == pytest.approx(15)
    image = torch.randn(3, 530, 580)
    assert torch.equal(profile.center(image), image[:, 9:521, 34:546])


def test_p6_accepted_timings_reproduce_table_and_reject_invalid_measurements():
    import csv
    import json

    from tools.accept_scs_p6 import ROOT, merge

    report = json.loads((ROOT / "p6_acceptance.json").read_bytes())
    with (ROOT / "p6_runs.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    runs = accepted_runs()
    assert report["accepted"] and len(rows) == 72
    assert [{k: str(v) for k, v in r.items()} for r in merge(report, rows, runs)] == rows
    with pytest.raises(ValueError, match="coverage"):
        merge(dict(report, missing=[rows[0]["run"]]), rows, runs)
    job = report["jobs"][rows[0]["run"]]
    job["native"]["samples_ms"][0] = float("nan")
    with pytest.raises(ValueError, match="native"):
        merge(report, rows, runs)
    job["checkpoint_sha256"] = "wrong"
    with pytest.raises(ValueError, match="Checkpoint"):
        merge(report, rows, runs)


def test_p6_rejects_wrong_archive_digest(tmp_path):
    from tools.accept_scs_p6 import read_return

    (tmp_path / "p6_return.tar.gz").write_bytes(b"changed")
    (tmp_path / "p6_return.tar.gz.sha256").write_text("bad  p6_return.tar.gz")
    with pytest.raises(ValueError, match="checksum"):
        read_return(tmp_path)
