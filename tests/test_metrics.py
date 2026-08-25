from hld_detector.metrics import evaluate, select_threshold


def test_metrics_are_machine_oriented():
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]
    result = evaluate(labels, scores)
    assert result.auroc == 1.0
    assert result.accuracy == 1.0
    assert 0.2 < select_threshold(labels, scores) <= 0.8
