from types import SimpleNamespace

import pytest
import torch

from causalq.runtime.identity import file_sha
from causalq.runtime.v1224_training import restore
from tools import run_v1224_p02_formal as formal


def test_release_requires_smoke_and_six_fresh_arms():
    cfg, smoke, gate = map(formal.read_json, (formal.RELEASE, formal.CONFIG, formal.ACCEPTANCE))
    formal.validate_release(cfg, smoke, gate)
    assert len(formal.ARMS)*formal.TOTAL_UPDATES == 240000
    for change in (dict(arms=["I1"]), dict(seed=1), dict(reuse_smoke=True),
                   dict(target_data_accessed=True), dict(candidates=[40000])):
        with pytest.raises(ValueError):
            formal.validate_release({**cfg, **change}, smoke, gate)
    with pytest.raises(ValueError):
        formal.validate_release(cfg, smoke, dict(gate, jobs={}))
    for path, key in [(formal.CONFIG, "smoke_config_sha256"), (formal.ACCEPTANCE, "acceptance_sha256")]:
        import hashlib
        assert hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == cfg[key]


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(1, 1)
        self.query_embed = torch.nn.Embedding(1, 1)
        self.backbone = SimpleNamespace(injector=None, prompter=None)
        self.terminal = None


def test_bounded_checkpoint_and_four_way_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(formal, "INTERVAL", 2)
    monkeypatch.setattr(formal, "STEPS", (2, 4, 6, 8))
    model = Tiny()
    opt = torch.optim.AdamW(model.parameters())
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 1-k/10)
    ident = dict(git_sha="formal", runtime={}, arm="I5")
    args = (ident, model, opt, schedule)
    progress = dict(blocks=[], candidate_sha256={})
    rows = []
    for step in range(1, 9):
        opt.zero_grad()
        model.head.weight.sum().backward()
        opt.step()
        schedule.step()
        samples = [dict(cursor=i, actual="P", requested="P", common_pixels=7)
                   for i in range(4*step-4, 4*step)]
        rows.append(dict(step=step, samples=samples, loss=1., peak_allocated=1, peak_reserved=2,
                         skipped_views=0, decoder_calls=2, seconds=.5))
        if step % 2 == 0:
            formal.checkpoint(tmp_path, args, rows, progress, step)
            loaded, progress = restore(tmp_path/"latest.pt", *args, allowed_steps={step}, window_size=2)
            assert len(loaded) == 2 and loaded[-1]["step"] == schedule.last_epoch == step
            formal.check_saved(tmp_path, progress, step)
            rows = []
    assert formal.totals(progress["blocks"])["actual"] == {"P": 32}
    summary = dict(identity=ident, **progress)
    def evaluate(job, accepted, dataset, args, protocol):
        assert args.p4_root/job == tmp_path and protocol["geometry"] == "native_gta5"
        assert not protocol["target_data_accessed"]
        candidates = [dict(step=i, miou=score, valid_pixels=100, sha256=file_sha(formal.candidate(tmp_path, i)))
                      for i, score in zip(formal.STEPS, [.65, .671, .671, .67])]
        return dict(images=len(dataset), candidates=candidates, selected=candidates[1])
    monkeypatch.setattr(formal, "evaluate_job", evaluate)
    assert formal.select(tmp_path, summary, range(2497), tmp_path)["step"] == 4
    with pytest.raises(ValueError, match="2497"):
        formal.select(tmp_path, summary, range(2496), tmp_path)
    formal.candidate(tmp_path, 4).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Candidate"):
        formal.check_saved(tmp_path, progress, 8)


def test_no_missing_or_duplicate_interval(tmp_path):
    with pytest.raises(ValueError, match="interval"):
        formal.check_saved(tmp_path, {"blocks": [], "candidate_sha256": {}}, 1000)
    with pytest.raises(ValueError, match="cursor"):
        formal.check_history([dict(step=2, loss=1., samples=[dict(cursor=i) for i in range(4)])],
                             2, offset=1)
