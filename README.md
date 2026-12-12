<p align="center"><img src="assets/brand/product.svg" alt="arclf" width="64" height="64"></p>

# arclf

English | [العربية](README.ar.md)

Arabic is my first language, and the thing I notice most when I read Arabic text online is that it is not one language on the page. An Egyptian comment, a Gulf tweet and a news paragraph look different within a few words. arclf is my attempt to teach a small model to tell them apart, and to be honest about how well it does.

It identifies five varieties: Egyptian (EGY), Gulf (GLF), Levantine (LAV), North African (NOR) and Modern Standard Arabic (MSA).

## Data

The Arabic Dialects Dataset by El-Haj, Rayson and Aboelezz (LREC 2018), released under CC-BY-4.0 on Hugging Face as `drelhaj/Arabic-Dialects`. It has 8,079 training, 1,010 development and 1,013 test sentences. The data is not in this repository. `scripts/fetch_data.py` downloads it and `data/SHA256SUMS` pins the files.

Two things about the data that I checked and you should know:

- It is imbalanced. Egyptian is 40 percent of the training set and MSA is 10 percent. A model that always answers EGY gets 40.2 percent accuracy and a macro F1 of 0.115.
- 28 of the 1,013 test sentences also appear in the training set. I report the score with and without them.

## Results

Trained on the training split, normalisation level and model chosen on the development split, test split used once.

| | Accuracy | Macro F1 |
|---|---|---|
| Always answer EGY | 0.402 | 0.115 |
| arclf, all 1,013 test sentences | 0.782 (95% interval 0.755 to 0.806) | 0.729 |
| arclf, without the 28 sentences seen in training | 0.783 | 0.734 |

| Dialect | Precision | Recall | F1 |
|---|---|---|---|
| EGY | 0.947 | 0.975 | 0.961 |
| MSA | 0.737 | 0.840 | 0.785 |
| NOR | 0.747 | 0.673 | 0.708 |
| LAV | 0.634 | 0.580 | 0.605 |
| GLF | 0.578 | 0.595 | 0.587 |

Gulf, Levantine and North African get confused with each other, mostly Gulf and Levantine (39 Levantine sentences predicted as Gulf, 29 Gulf predicted as Levantine). The numbers are in `results/metrics.json`, with the confusion matrix and twelve misclassified sentences.

I did not tune hard. The interval is a bootstrap over test sentences, so it says how much the test set size alone moves the number, not how it would do on a different source of text. The sentences come from one corpus, so expect lower numbers on text from elsewhere.

## What I tried on normalisation, and what I found

The model is a linear SVM on character n-grams (1 to 5) and word unigrams and bigrams, with TF-IDF weights. `arclf/normalize.py` has three levels: none, light (remove diacritics and tatweel) and full (also unify alef and yaa forms, squeeze letter elongation, replace URLs, mentions, Latin words and numbers with placeholders).

On the development set the three levels score the same to within one point (macro F1 0.769, 0.769 and 0.770 with the SVM). I expected normalisation to matter more. The reason is that only 1.1 percent of the training sentences carry any diacritics at all, and the character n-grams already absorb most spelling variation. So I do not claim normalisation helps on this data. It is there, tested, and it would matter on text with more diacritics. I did not train or use a diacritizer.

A look at the strongest features also shows corpus artefacts. A full stop is among the strongest Egyptian features, which tells you about how that part of the corpus was punctuated and not about Egyptian Arabic. Treat the features as a way to inspect the model and not as linguistics.

## Use

```
pip install .
python scripts/fetch_data.py
arclf train                       # about 5 seconds
arclf eval --split test
arclf predict "ازيك عامل ايه النهارده"
arclf predict --json "شلونك يا خوي"
arclf normalize --level full "جداااا http://x.co"
python scripts/run_experiments.py # the full ablation and results/metrics.json
```

`arclf train` writes a pickle. Only load model files you trained yourself.

## Tests

```
cd tests && PYTHONPATH=../src python3 -m unittest discover
```

16 tests: the normaliser, hand-computed metrics, the data checks, training and saving, and the command line on a toy corpus. A test caught that scikit-learn's SVM gave slightly different scores between runs, so the seed is fixed.

## Limits

Five varieties only, sentence level only, one corpus. Code-switching inside a sentence is not modelled. It is a small, honest baseline, and the next step would be a pretrained Arabic encoder compared on the same split.

## Continuous integration

`.github/workflows/ci.yml` installs the package, runs the unit tests, fetches the dataset and checks its checksums, then trains and evaluates on the real test split.

See [GitHub Actions](https://github.com/Sifr-Dev/arclf/actions/workflows/ci.yml) for CI results. I ran the same steps locally in a clean Ubuntu 24.04 root filesystem under bubblewrap with Python 3.12.3 in a fresh virtual environment: 16 tests OK, the three CSVs fetched from Hugging Face with all three checksums matching, and the training run reproduced the same test numbers (`n=1013 accuracy=0.782 macro_f1=0.729`). The exact commands and the captured output are in [docs/ci-local.md](docs/ci-local.md).

## Licence

MIT. Mohamed Salahy. The dataset has its own licence, CC-BY-4.0.

<p align="center"><picture><source media="(prefers-color-scheme: light)" srcset="assets/brand/lockup-horizontal-light.svg"><img src="assets/brand/lockup-horizontal-dark.svg" alt="Sifr" width="240"></picture><br><sub>Part of <a href="https://sifr.is-a.dev">Sifr / صفر</a> · <a href="assets/brand/README.md">Brand assets</a></sub></p>
