"""Run an image or short-text classification experiment."""
import argparse
import runpy
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("smile", "language"))
    args = parser.parse_args()
    scripts = {"smile": "smile_detection.py", "language": "language_identification.py"}
    runpy.run_path(str(Path(__file__).with_name(scripts[args.experiment])), run_name="__main__")


if __name__ == "__main__":
    main()
