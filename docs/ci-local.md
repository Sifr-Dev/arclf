# CI steps reproduced locally

The workflow in `.github/workflows/ci.yml` has not run on GitHub Actions. These are the same steps, run by hand on 2026-01-01 in a clean Ubuntu 24.04 root filesystem under bubblewrap, with Python 3.12.3 in a fresh virtual environment.

```
python3 -m venv /tmp/venv
/tmp/venv/bin/pip install .
cd tests && PYTHONPATH=../src /tmp/venv/bin/python -m unittest discover
/tmp/venv/bin/python scripts/fetch_data.py
cd data && sha256sum -c SHA256SUMS
/tmp/venv/bin/arclf train
/tmp/venv/bin/arclf eval --split test
```

Output:

```
Ran 16 tests in 0.039s
OK
arabic_dialects_dev.csv: OK
arabic_dialects_test.csv: OK
arabic_dialects_train.csv: OK
saved results/model.pkl
test: n=1013 accuracy=0.782 macro_f1=0.729
  EGY  precision=0.947 recall=0.975 f1=0.961 support=407
  GLF  precision=0.578 recall=0.595 f1=0.587 support=168
  LAV  precision=0.634 recall=0.580 f1=0.605 support=176
  NOR  precision=0.747 recall=0.673 f1=0.708 support=162
  MSA  precision=0.737 recall=0.840 f1=0.785 support=100
```

The numbers match `results/metrics.json` from the original training run, so the pipeline is reproducible from a clean environment.

