"""Convert a single-shot RGB video into an editable Blender scene."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from run import run

    run(args.out.resolve(), [args.video.resolve(strict=True)], 1)


if __name__ == "__main__":
    main()
