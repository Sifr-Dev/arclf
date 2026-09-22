"""Load the dialect CSVs and check them for train and test overlap."""

from __future__ import annotations

import csv
from pathlib import Path

from . import LABELS

SPLITS = ("train", "dev", "test")


class DataError(Exception):
    pass


def load_csv(path: str | Path) -> tuple[list[str], list[str]]:
    p = Path(path)
    if not p.exists():
        raise DataError(f"{p} not found. Run scripts/fetch_data.py first.")
    texts, labels = [], []
    with p.open(encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            lab = row.get("dialect", "")
            if lab not in LABELS:
                raise DataError(f"{p}:{i}: unknown label {lab!r}")
            texts.append(row["sentence"])
            labels.append(lab)
    return texts, labels


def load_split(data_dir: str | Path, split: str) -> tuple[list[str], list[str]]:
    if split not in SPLITS:
        raise DataError(f"unknown split {split!r}")
    return load_csv(Path(data_dir) / f"arabic_dialects_{split}.csv")


def overlap_mask(texts: list[str], reference: list[str]) -> list[bool]:
    """True for each text that also appears verbatim in `reference`."""
    ref = set(reference)
    return [t in ref for t in texts]


def drop_overlap(texts: list[str], labels: list[str], reference: list[str]) -> tuple[list[str], list[str], int]:
    mask = overlap_mask(texts, reference)
    kept = [(t, l) for t, l, m in zip(texts, labels, mask) if not m]
    return [t for t, _ in kept], [l for _, l in kept], sum(mask)
