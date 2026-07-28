from semres_ct.evaluation.metrics import exact_match, functional_accuracy


def test_basic_metrics() -> None:
    assert exact_match(["x", " y "], ["x", "y"]) == 1.0
    assert functional_accuracy([True, False, True, True]) == 0.75

