"""Download the Arabic Dialects Dataset splits (CC-BY-4.0, El-Haj, Rayson and Aboelezz, LREC 2018)."""

import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/drelhaj/Arabic-Dialects/resolve/main/"
FILES = ["arabic_dialects_train.csv", "arabic_dialects_dev.csv", "arabic_dialects_test.csv"]


def main() -> int:
    out = Path(__file__).resolve().parent.parent / "data"
    out.mkdir(exist_ok=True)
    for name in FILES:
        dest = out / name
        if not dest.exists():
            print("downloading", name)
            urllib.request.urlretrieve(BASE + name, dest)
        print(name, hashlib.sha256(dest.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
