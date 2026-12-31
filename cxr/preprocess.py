"""Download ChestX-ray14 and shrink it to two uint8 arrays."""

import multiprocessing
import os
import subprocess
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from cxr.config import LARGE_SIZE, SMALL_SIZE

URL = "https://www.kaggle.com/api/v1/datasets/download/nih-chest-xrays/data"
METADATA_FILES = ["Data_Entry_2017.csv", "train_val_list.txt", "test_list.txt"]

_archive = None


def download(zip_path, attempts=3):
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    command = ["curl", "-L", "--fail", "-C", "-", "-o", str(zip_path), URL]
    for _ in range(attempts):
        subprocess.run(command, check=False)
        if zipfile.is_zipfile(zip_path):
            return
    raise RuntimeError(
        f"Download failed. Get the zip from Kaggle and save it as {zip_path}."
    )


def _open_archive(zip_path):
    global _archive
    cv2.setNumThreads(1)
    _archive = zipfile.ZipFile(zip_path)


def _resize(image, size):
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def _load_image(task):
    row, member = task
    data = np.frombuffer(_archive.read(member), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if image is None:
        return row, None, None
    return row, _resize(image, LARGE_SIZE), _resize(image, SMALL_SIZE)


def _extract_metadata(zip_path, data_dir):
    with zipfile.ZipFile(zip_path) as archive:
        members = {Path(name).name: name for name in archive.namelist()}
        for filename in METADATA_FILES:
            (data_dir / filename).write_bytes(archive.read(members[filename]))
    return members


def build_arrays(zip_path, data_dir):
    """Read images straight from the zip, since unpacking it needs ~90 GB."""
    data_dir.mkdir(parents=True, exist_ok=True)
    members = _extract_metadata(zip_path, data_dir)

    meta = pd.read_csv(data_dir / "Data_Entry_2017.csv")
    meta = meta[meta["Image Index"].isin(members)].reset_index(drop=True)
    test_images = set((data_dir / "test_list.txt").read_text().split())
    is_test = meta["Image Index"].isin(test_images)
    meta["split"] = np.where(is_test, "test", "trainval")

    n = len(meta)
    large = np.lib.format.open_memmap(
        data_dir / "X_big.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(n, LARGE_SIZE, LARGE_SIZE),
    )
    small = np.zeros((n, SMALL_SIZE, SMALL_SIZE), np.uint8)
    readable = np.ones(n, bool)

    tasks = [(row, members[name]) for row, name in enumerate(meta["Image Index"])]
    context = multiprocessing.get_context("fork")
    with context.Pool(os.cpu_count(), _open_archive, (zip_path,)) as pool:
        results = pool.imap_unordered(_load_image, tasks, chunksize=64)
        for row, large_image, small_image in tqdm(results, total=n):
            if large_image is None:
                readable[row] = False
            else:
                large[row], small[row] = large_image, small_image

    large.flush()
    np.save(data_dir / "X_small.npy", small)
    meta["ok"] = readable
    meta.to_csv(data_dir / "meta.csv", index=False)
    (data_dir / "DONE").write_text("ok")
    print(f"Saved {readable.sum()} of {n} images to {data_dir}")
