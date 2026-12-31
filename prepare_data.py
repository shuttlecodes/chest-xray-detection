import argparse
from pathlib import Path

from cxr.preprocess import build_arrays, download


def main():
    parser = argparse.ArgumentParser(description="Download and resize ChestX-ray14.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/arrays"))
    parser.add_argument("--zip", type=Path, default=Path("data/chestxray14.zip"))
    args = parser.parse_args()

    if (args.data_dir / "DONE").exists():
        print(f"{args.data_dir} is already prepared.")
        return
    if not args.zip.exists():
        download(args.zip)
    build_arrays(args.zip, args.data_dir)


if __name__ == "__main__":
    main()
