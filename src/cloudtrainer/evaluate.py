def compute_metrics(y_true, y_pred, class_names):
    n = len(class_names)
    confusion = [[0] * n for _ in range(n)]
    for t, p in zip(y_true, y_pred):
        confusion[t][p] += 1
    correct = sum(confusion[i][i] for i in range(n))
    total = len(y_true)
    accuracy = correct / total if total else 0.0

    per_class = {}
    for i, name in enumerate(class_names):
        tp = confusion[i][i]
        fp = sum(confusion[r][i] for r in range(n)) - tp
        fn = sum(confusion[i][c] for c in range(n)) - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[name] = {
            "precision": precision, "recall": recall, "f1": f1,
            "support": tp + fn,
        }
    return {"accuracy": accuracy, "confusion": confusion,
            "class_names": list(class_names), "per_class": per_class}
