# arclf prototype entry point (dialect identification).
import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog="arclf")
    parser.add_argument("--version", action="store_true")
    args = parser.parse_args(argv)