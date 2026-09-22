"""Metrics written out by hand so they are easy to check."""

from __future__ import annotations

from . import LABELS


def confusion(y_true, y_pred, labels=LABELS) -> list[list[int]]:
    idx = {l: i for i, l in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for t, p in zip(y_true, y_pred):
        m[idx[t]][idx[p]] += 1
    return m


def per_class(cm, labels=LABELS) -> dict[str, dict[str, float]]:
    out = {}
    for i, l in enumerate(labels):
        tp = cm[i][i]
        fn = sum(cm[i]) - tp
        fp = sum(cm[r][i] for r in range(len(labels))) - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        out[l] = {"precision": p, "recall": r, "f1": f, "support": tp + fn}
    return out


def summary(y_true, y_pred, labels=LABELS) -> dict:
    cm = confusion(y_true, y_pred, labels)
    pc = per_class(cm, labels)
    n = len(y_true)
    acc = sum(cm[i][i] for i in range(len(labels))) / n if n else 0.0
    macro = sum(v["f1"] for v in pc.values()) / len(labels)
    return {"n": n, "accuracy": acc, "macro_f1": macro, "per_class": pc, "confusion": cm}


def bootstrap_ci(y_true, y_pred, metric="accuracy", rounds=1000, seed=0, labels=LABELS) -> tuple[float, float]:
    """95 percent bootstrap interval by resampling test sentences."""
    import random

    rng = random.Random(seed)
    n = len(y_true)
    vals = []
    for _ in range(rounds):
        ix = [rng.randrange(n) for _ in range(n)]
        s = summary([y_true[i] for i in ix], [y_pred[i] for i in ix], labels)
        vals.append(s[metric])
    vals.sort()
    return vals[int(0.025 * rounds)], vals[int(0.975 * rounds) - 1]
