from pathlib import Path

import pytest

from tools import evaluate_scs_mechanisms as mechanisms


@pytest.mark.parametrize("corrupt", [False, True])
def test_stage4_locks_exactly_the_six_accepted_a4_checkpoints(monkeypatch, corrupt):
    evidence = {key: mechanisms.read_json(mechanisms.PROJECT_ROOT / f"docs/causalq_scs/{key}.json")
                for key in mechanisms.EVIDENCE}
    backbones = ("dinov2_vitl14_hpi_p16", "dinov3_vitl16")
    zero = evidence["p5_source_selection"]["jobs"]
    continuation = evidence["confirmation_acceptance"]["jobs"]
    runtime = evidence["p5_source_selection"]["protocol"]["runtime"]
    selected = {name: row["selected"] for name, row in (zero | continuation).items() if "_A4_" in name}
    digests = {Path(pin["checkpoint"]): pin["sha256"] for pin in selected.values()}
    if corrupt:
        digests[next(iter(digests))] = "bad"
    monkeypatch.setattr(mechanisms, "file_sha", digests.__getitem__)
    if corrupt:
        with pytest.raises(ValueError, match="Locked A4 identity differs"):
            mechanisms.locked_a4_pins(evidence, backbones, runtime)
    else:
        actual = mechanisms.locked_a4_pins(evidence, backbones, runtime)
        assert len(actual) == 6 and {name: item["selected"] for name, item in actual.items()} == selected
