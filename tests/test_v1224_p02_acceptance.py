import pytest

from tools.accept_v1224_p02 import check_trace


def test_check_trace_rejects_wrong_arm_donor_and_overlap():
    trace = dict(sample_id="a", requested="F", actual="F", cursor=0, donor="b", strength=.2)
    train = {"a", "b"}
    check_trace(trace, "a", "I1", train)
    for donor in ("a", "holdout"):
        with pytest.raises(ValueError, match="donor"):
            check_trace(dict(trace, donor=donor), "a", "I1", train)
    with pytest.raises(ValueError, match="draw"):
        check_trace(trace, "a", "I0", train)
    with pytest.raises(ValueError, match="overlap"):
        check_trace(dict(trace, requested="C", actual="C", overlap=.81), "a", "I2", train)
