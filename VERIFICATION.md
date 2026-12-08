# Verification — 2026-01-01

Re-run of the data and headline-result gate on this host.

## Commands

```
python3 -m venv /tmp/opencode/arclf-venv
/tmp/opencode/arclf-venv/bin/pip install 'scikit-learn>=1.4'   # sklearn 1.9.1, numpy 2.5.5
cd tests && /tmp/opencode/arclf-venv/bin/python -m unittest discover
# Ran 16 tests ... OK

/tmp/opencode/arclf-venv/bin/python scripts/fetch_data.py
cd data && sha256sum -c SHA256SUMS
# arabic_dialects_dev.csv: OK
# arabic_dialects_test.csv: OK
# arabic_dialects_train.csv: OK

/tmp/opencode/arclf-venv/bin/python scripts/run_experiments.py
```

## Result (test split, n = 1013)

```
test accuracy 0.7818361303060217 macro F1 0.7291899053775476
CI [0.7551826258637709, 0.805528134254689]
without overlap 0.782741116751269 0.7343465050726403 removed 28
baseline (always EGY) accuracy 0.401980198019802 macro F1 0.11468926553672318
```

These reproduce `results/metrics.json` to the last digit that matters; the only
diffs in the regenerated JSON were timings and 1e-16 float noise, so the
committed `metrics.json` was left as it was.

Dataset checksums matched `data/SHA256SUMS` exactly:
train `31247d02…`, dev `7e4aa143…`, test `3c789c95…`.

