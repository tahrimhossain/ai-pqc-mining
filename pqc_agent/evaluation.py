"""Weighted confusion-matrix summary for a labeled probability sample."""

import csv
import json
from collections import defaultdict

from .models import Label
from typing import get_args

LABELS = get_args(Label)


def report(path):
    cells = defaultdict(float)
    raw = defaultdict(int)
    rows = 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"predicted", "reference", "inclusion_probability"}
        if not reader.fieldnames or not required <= set(reader.fieldnames):
            raise ValueError(f"evaluation CSV requires {sorted(required)}")
        for row in reader:
            pred, ref = row["predicted"], row["reference"]
            if pred not in LABELS or ref not in LABELS:
                raise ValueError("unknown classification label")
            probability = float(row["inclusion_probability"])
            if not 0 < probability <= 1:
                raise ValueError("inclusion_probability must be in (0, 1]")
            cells[(ref, pred)] += 1.0 / probability
            raw[(ref, pred)] += 1
            rows += 1
    metrics = {}
    for label in LABELS:
        tp = cells[(label, label)]
        predicted = sum(cells[(r, label)] for r in LABELS)
        actual = sum(cells[(label, p)] for p in LABELS)
        metrics[label] = {"precision": tp / predicted if predicted else None,
                          "recall": tp / actual if actual else None}
    return {
        "sample_count": rows,
        "raw_confusion": {f"{r} -> {p}": v for (r, p), v in raw.items()},
        "weighted_confusion": {f"{r} -> {p}": v for (r, p), v in cells.items()},
        "weighted_metrics": metrics,
        "limitations": "No confidence intervals are computed; use design-aware inference, especially for clustered samples."
    }
