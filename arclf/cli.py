# arclf prototype entry point (dialect identification).
import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog="arclf")
    parser.add_argument("--version", action="store_true")
    args = parser.parse_args(argv)
    if args.version:
        print("arclf 0.1.0-proto")
    else:
        print("arclf: prototype ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
