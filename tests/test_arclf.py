import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from arclf import LABELS  # noqa: E402
from arclf.cli import main  # noqa: E402
from arclf.data import DataError, drop_overlap, load_csv, overlap_mask  # noqa: E402
from arclf.evaluate import bootstrap_ci, confusion, per_class, summary  # noqa: E402
from arclf.model import DialectClassifier  # noqa: E402
from arclf.normalize import has_diacritics, normalize, squeeze, strip_diacritics  # noqa: E402

TOY = [
    ("ازيك يا صاحبي عامل ايه النهارده", "EGY"), ("ده كلام فاضي مش عايز اسمعه", "EGY"), ("احنا رايحين السوق دلوقتي", "EGY"),
    ("شلونك يا خوي وش اخبارك اليوم", "GLF"), ("ابغى اروح البيت الحين وايد تعبان", "GLF"), ("شو تبي مني يا ولد", "GLF"),
    ("كيفك شو عم تعمل هلق", "LAV"), ("بدي روح عالبيت هلق كتير تعبان", "LAV"), ("شو هالحكي يا زلمة", "LAV"),
    ("كيفاش حالك واش راك داير", "NOR"), ("نحب نمشي للدار برك بزاف", "NOR"), ("شنو تحب تاكل اليوم يا صاحبي", "NOR"),
    ("إن العلم نور والجهل ظلام في كل زمان", "MSA"), ("لقد أعلنت الحكومة عن خطة جديدة للتعليم", "MSA"), ("يجب علينا أن نحافظ على البيئة", "MSA"),
]


class Normalize(unittest.TestCase):
    def test_diacritics_and_tatweel(self):
        self.assertEqual(strip_diacritics("مُحَمَّد"), "محمد")
        self.assertEqual(strip_diacritics("جـمـيـل"), "جميل")
        self.assertTrue(has_diacritics("كَتَبَ"))
        self.assertFalse(has_diacritics("كتب"))

    def test_levels(self):
        t = "أَهْلاً جداااا"
        self.assertEqual(normalize(t, "none"), t)
        self.assertEqual(normalize(t, "light"), "أهلاً جداااا".replace("ً", ""))
        self.assertEqual(normalize(t, "full"), "اهلا جداا")

    def test_alef_yaa_and_placeholders(self):
        self.assertEqual(normalize("إسلام آمن على"), "اسلام امن علي")
        self.assertEqual(normalize("see http://a.b/c @ali 2024"), "LAT LAT URL USER NUM".replace("LAT LAT", "LAT"))

    def test_squeeze(self):
        self.assertEqual(squeeze("ههههههه"), "هه")
        self.assertEqual(squeeze("كتب"), "كتب")

    def test_unknown_level(self):
        with self.assertRaises(ValueError):
            normalize("x", "heavy")

    def test_idempotent(self):
        for t, _ in TOY:
            self.assertEqual(normalize(normalize(t)), normalize(t))


class Metrics(unittest.TestCase):
    def test_hand_computed(self):
        labels = ("A", "B")
        yt = ["A", "A", "A", "B", "B"]
        yp = ["A", "A", "B", "B", "A"]
        cm = confusion(yt, yp, labels)
        self.assertEqual(cm, [[2, 1], [1, 1]])
        pc = per_class(cm, labels)
        self.assertAlmostEqual(pc["A"]["precision"], 2 / 3)
        self.assertAlmostEqual(pc["A"]["recall"], 2 / 3)
        self.assertAlmostEqual(pc["B"]["f1"], 0.5)
        s = summary(yt, yp, labels)
        self.assertAlmostEqual(s["accuracy"], 0.6)

    def test_bootstrap_brackets_accuracy(self):
        yt = ["EGY"] * 50 + ["MSA"] * 50
        yp = ["EGY"] * 45 + ["MSA"] * 5 + ["MSA"] * 50
        lo, hi = bootstrap_ci(yt, yp, rounds=200)
        self.assertLessEqual(lo, 0.95)
        self.assertGreaterEqual(hi, 0.95)


class Data(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(overlap_mask(["a", "b"], ["b"]), [False, True])
        x, y, n = drop_overlap(["a", "b"], ["EGY", "MSA"], ["b"])
        self.assertEqual((x, y, n), (["a"], ["EGY"], 1))

    def test_bad_label(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            p.write_text("sentence,dialect\nhello,XXX\n", encoding="utf-8")
            with self.assertRaises(DataError):
                load_csv(p)

    def test_missing_file(self):
        with self.assertRaises(DataError):
            load_csv("/nonexistent/file.csv")


class Model(unittest.TestCase):
    def test_fit_predict_save_load(self):
        x = [t for t, _ in TOY] * 3
        y = [l for _, l in TOY] * 3
        m = DialectClassifier("svm", "full").fit(x, y)
        self.assertEqual(m.predict([TOY[0][0]]), ["EGY"])
        with tempfile.TemporaryDirectory() as d:
            m.save(Path(d) / "m.pkl")
            m2 = DialectClassifier.load(Path(d) / "m.pkl")
            self.assertEqual(m2.predict([t for t, _ in TOY]), m.predict([t for t, _ in TOY]))
        self.assertEqual(set(m.scores([TOY[3][0]])[0]), set(LABELS))

    def test_unknown_kind(self):
        with self.assertRaises(ValueError):
            DialectClassifier("forest")

    def test_deterministic(self):
        x = [t for t, _ in TOY] * 3
        y = [l for _, l in TOY] * 3
        a = DialectClassifier("svm").fit(x, y).scores([TOY[5][0]])
        b = DialectClassifier("svm").fit(x, y).scores([TOY[5][0]])
        self.assertEqual(a, b)


class Cli(unittest.TestCase):
    def test_train_predict_on_toy_csv(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            lines = "sentence,dialect\n" + "\n".join(f"{t},{l}" for t, l in TOY * 3) + "\n"
            (d / "arabic_dialects_train.csv").write_text(lines, encoding="utf-8")
            self.assertEqual(main(["train", "--data", str(d), "-o", str(d / "m.pkl")]), 0)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(main(["predict", "--model-file", str(d / "m.pkl"), TOY[6][0]]), 0)
            self.assertTrue(buf.getvalue().startswith("LAV"))

    def test_predict_without_model(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["predict", "--model-file", "/nonexistent.pkl", "x"]), 2)


if __name__ == "__main__":
    unittest.main()
