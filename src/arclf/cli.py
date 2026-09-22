"""arclf command line: train, eval, predict, normalize."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import LABEL_NAMES, __version__
from .data import DataError, load_split
from .evaluate import summary
from .model import DialectClassifier
from .normalize import LEVELS, normalize

DEFAULT_MODEL = Path("results/model.pkl")


def _train(a) -> int:
    try:
        x, y = load_split(a.data, "train")
    except DataError as exc:
        print(f"arclf: {exc}", file=sys.stderr)
        return 2
    m = DialectClassifier(a.model, a.level).fit(x, y)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    m.save(a.out)
    print(f"saved {a.out}")
    return 0


def _eval(a) -> int:
    try:
        x, y = load_split(a.data, a.split)
        m = DialectClassifier.load(a.model_file)
    except (DataError, OSError) as exc:
        print(f"arclf: {exc}", file=sys.stderr)
        return 2
    s = summary(y, m.predict(x))
    print(f"{a.split}: n={s['n']} accuracy={s['accuracy']:.3f} macro_f1={s['macro_f1']:.3f}")
    for lab, v in s["per_class"].items():
        print(f"  {lab}  precision={v['precision']:.3f} recall={v['recall']:.3f} f1={v['f1']:.3f} support={v['support']}")
    return 0


def _predict(a) -> int:
    try:
        m = DialectClassifier.load(a.model_file)
    except OSError as exc:
        print(f"arclf: {exc}. Train a model first with 'arclf train'.", file=sys.stderr)
        return 2
    texts = a.text or [line.rstrip("\n") for line in sys.stdin if line.strip()]
    for t, p, sc in zip(texts, m.predict(texts), m.scores(texts)):
        if a.json:
            print(json.dumps({"text": t, "label": p, "name": LABEL_NAMES[p], "scores": sc}, ensure_ascii=False))
        else:
            print(f"{p}\t{LABEL_NAMES[p]}\t{t}")
    return 0


def _normalize(a) -> int:
    for t in a.text:
        print(normalize(t, a.level))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="arclf", description="Arabic dialect identification.")
    p.add_argument("--version", action="version", version=f"arclf {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default="data")
    t.add_argument("--model", choices=("svm", "logreg"), default="svm")
    t.add_argument("--level", choices=LEVELS, default="full")
    t.add_argument("-o", "--out", default=str(DEFAULT_MODEL))
    t.set_defaults(fn=_train)
    e = sub.add_parser("eval")
    e.add_argument("--data", default="data")
    e.add_argument("--split", choices=("train", "dev", "test"), default="test")
    e.add_argument("--model-file", default=str(DEFAULT_MODEL))
    e.set_defaults(fn=_eval)
    q = sub.add_parser("predict", help="classify texts given as arguments, or lines on stdin")
    q.add_argument("text", nargs="*")
    q.add_argument("--model-file", default=str(DEFAULT_MODEL))
    q.add_argument("--json", action="store_true")
    q.set_defaults(fn=_predict)
    n = sub.add_parser("normalize")
    n.add_argument("text", nargs="+")
    n.add_argument("--level", choices=LEVELS, default="full")
    n.set_defaults(fn=_normalize)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
