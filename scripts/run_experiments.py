"""Train on train, choose on dev, report once on test. Writes results/metrics.json and results/REPORT.md."""

import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arclf import LABELS, __version__  # noqa: E402
from arclf.data import drop_overlap, load_split  # noqa: E402
from arclf.evaluate import bootstrap_ci, summary  # noqa: E402
from arclf.model import DialectClassifier, top_features  # noqa: E402
from arclf.normalize import has_diacritics  # noqa: E402


def main() -> int:
    data = ROOT / "data"
    xtr, ytr = load_split(data, "train")
    xdv, ydv = load_split(data, "dev")
    xte, yte = load_split(data, "test")
    out: dict = {"version": __version__, "n": {"train": len(xtr), "dev": len(xdv), "test": len(xte)}}
    out["train_label_counts"] = dict(Counter(ytr))
    out["diacritics_share_train"] = sum(has_diacritics(t) for t in xtr) / len(xtr)

    # Baseline 1: always the majority class.
    maj = Counter(ytr).most_common(1)[0][0]
    out["baseline_majority"] = {"label": maj, **{k: v for k, v in summary(ydv, [maj] * len(ydv)).items() if k in ("accuracy", "macro_f1")}}

    # Ablation on dev: normalisation level x model.
    dev_rows = []
    best = None
    for level in ("none", "light", "full"):
        for kind in ("svm", "logreg"):
            t0 = time.time()
            m = DialectClassifier(kind, level).fit(xtr, ytr)
            s = summary(ydv, m.predict(xdv))
            row = {"level": level, "model": kind, "dev_accuracy": s["accuracy"], "dev_macro_f1": s["macro_f1"], "seconds": round(time.time() - t0, 1)}
            dev_rows.append(row)
            print(row, flush=True)
            if best is None or row["dev_macro_f1"] > best["dev_macro_f1"]:
                best = row
    out["dev_ablation"] = dev_rows
    out["selected"] = {"level": best["level"], "model": best["model"]}

    # Final: refit on train, evaluate once on test, with and without sentences also seen in train.
    final = DialectClassifier(best["model"], best["level"]).fit(xtr, ytr)
    pred = final.predict(xte)
    full = summary(yte, pred)
    lo, hi = bootstrap_ci(yte, pred, "accuracy")
    full["accuracy_ci95"] = [lo, hi]
    xk, yk, dropped = drop_overlap(xte, yte, xtr)
    clean = summary(yk, final.predict(xk))
    out["test_all"] = full
    out["test_without_train_overlap"] = {**clean, "removed": dropped}
    out["top_features"] = {l: top_features(final, l, 12) for l in LABELS} if best["model"] in ("svm", "logreg") else {}
    final.save(ROOT / "results" / "model.pkl")

    # Errors worth reading.
    errs = [(t, a, p) for t, a, p in zip(xte, yte, pred) if a != p]
    out["error_examples"] = [{"text": t[:160], "gold": a, "predicted": p} for t, a, p in errs[:12]]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("selected", "baseline_majority")}, ensure_ascii=False))
    print("test accuracy", full["accuracy"], "macro F1", full["macro_f1"], "CI", full["accuracy_ci95"])
    print("without overlap", clean["accuracy"], clean["macro_f1"], "removed", dropped)
    return 0


if __name__ == "__main__":
    sys.exit(main())
