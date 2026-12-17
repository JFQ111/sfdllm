import csv

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def aggregate(labels, scores, ids, field=False):
    if not field:
        return np.asarray(labels), np.asarray(scores), ids
    groups = {}
    for i, key in enumerate(ids):
        groups.setdefault(key, []).append(i)
    scores = np.asarray(scores)
    y, means = [], []
    for ix in groups.values():
        if len({labels[i] for i in ix}) != 1:
            raise ValueError("Conflicting record labels")
        y.append(labels[ix[0]])
        means.append(scores[ix].mean(0))
    return np.asarray(y), np.array(means), list(groups)


def evaluate_scores(y, scores, ids, output=None, temperature=None, votes=False):
    classes = np.arange(scores.shape[1])
    pred = scores.argmax(1)
    if votes:
        pred[scores.sum(1) == 0] = -1
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite logits")
    if output:
        with output.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["id", "label", "prediction", *[f"score_{i}" for i in classes], "cosine_margin"]
            )
            for key, label, guess, row in zip(ids, y, pred, scores, strict=True):
                margin = (
                    (row[label] - np.delete(row, label).max()) * temperature if temperature else ""
                )
                writer.writerow([key, label, guess, *row, margin])
    f1 = f1_score(y, pred, labels=classes, average=None, zero_division=0)
    return {
        "n": len(y),
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1.mean()),
        "per_class_f1": f1.tolist(),
        "confusion": confusion_matrix(y, pred, labels=classes).tolist(),
    }
