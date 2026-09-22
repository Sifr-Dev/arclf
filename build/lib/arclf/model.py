"""Feature extraction and the classifier."""

from __future__ import annotations

import pickle
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from . import LABELS
from .normalize import normalize


def build_pipeline(kind: str = "svm", level: str = "full", char_range=(1, 5), word_range=(1, 2), C: float = 1.0) -> Pipeline:
    feats = FeatureUnion(
        [
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=char_range, sublinear_tf=True, min_df=2, lowercase=False)),
            ("word", TfidfVectorizer(analyzer="word", ngram_range=word_range, sublinear_tf=True, min_df=1, lowercase=False, token_pattern=r"\S+")),
        ]
    )
    if kind == "svm":
        clf = LinearSVC(C=C, class_weight="balanced", random_state=0)
    elif kind == "logreg":
        clf = LogisticRegression(C=C * 10, max_iter=2000, class_weight="balanced", random_state=0)
    else:
        raise ValueError(f"unknown model kind {kind!r}")
    return Pipeline([("features", feats), ("clf", clf)])


class DialectClassifier:
    """Normalise, vectorise and classify. Wraps one fitted scikit-learn pipeline."""

    def __init__(self, kind: str = "svm", level: str = "full", **kw):
        self.kind, self.level = kind, level
        self.pipe = build_pipeline(kind, level, **kw)
        self.fitted = False

    def _prep(self, texts):
        return [normalize(t, self.level) for t in texts]

    def fit(self, texts, labels):
        self.pipe.fit(self._prep(texts), labels)
        self.fitted = True
        return self

    def predict(self, texts) -> list[str]:
        return list(self.pipe.predict(self._prep(texts)))

    def scores(self, texts) -> list[dict[str, float]]:
        """Per-label scores. Probabilities for logreg, margins for the SVM."""
        prep = self._prep(texts)
        clf = self.pipe.named_steps["clf"]
        x = self.pipe.named_steps["features"].transform(prep)
        raw = clf.predict_proba(x) if hasattr(clf, "predict_proba") else clf.decision_function(x)
        return [{str(c): float(v) for c, v in zip(clf.classes_, row)} for row in raw]

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump({"kind": self.kind, "level": self.level, "pipe": self.pipe}, f)

    @classmethod
    def load(cls, path: str | Path) -> "DialectClassifier":
        with open(path, "rb") as f:
            d = pickle.load(f)  # noqa: S301 - only load files you trained yourself
        obj = cls(d["kind"], d["level"])
        obj.pipe, obj.fitted = d["pipe"], True
        return obj


def top_features(model: DialectClassifier, label: str, n: int = 15) -> list[tuple[str, float]]:
    """The strongest features for one label, from a linear model."""
    clf = model.pipe.named_steps["clf"]
    names = model.pipe.named_steps["features"].get_feature_names_out()
    idx = list(clf.classes_).index(label)
    coef = clf.coef_[idx]
    order = coef.argsort()[::-1][:n]
    return [(str(names[i]).split("__", 1)[-1], float(coef[i])) for i in order]
