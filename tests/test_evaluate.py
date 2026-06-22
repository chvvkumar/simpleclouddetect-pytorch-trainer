from cloudtrainer.evaluate import compute_metrics


def test_perfect_predictions():
    y_true = [0, 1, 2, 1]
    y_pred = [0, 1, 2, 1]
    m = compute_metrics(y_true, y_pred, ["A", "B", "C"])
    assert m["accuracy"] == 1.0
    assert m["confusion"] == [[1, 0, 0], [0, 2, 0], [0, 0, 1]]
    assert m["per_class"]["B"]["recall"] == 1.0


def test_one_mistake_metrics():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]   # one A predicted as B
    m = compute_metrics(y_true, y_pred, ["A", "B"])
    assert m["accuracy"] == 0.75
    assert m["confusion"] == [[1, 1], [0, 2]]
    assert m["per_class"]["A"]["recall"] == 0.5
    assert round(m["per_class"]["B"]["precision"], 3) == round(2 / 3, 3)
