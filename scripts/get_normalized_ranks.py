"""Assemble DrugBank_drugs_normalized_ranks.npy from the 158 per-outcome files on Harvard Dataverse.

The released array has shape (158, 11607, 11607), float32. Dataverse stores it as one file per
outcome, normalized_ranks_outcome_000.npy to normalized_ranks_outcome_157.npy (outcome order of
drugbank_ddi_directed_label_map.pkl). This script downloads the files, checks their md5 against
the values on the server, and writes the array to the path the notebooks read:
<BASE_DIR>/model_output/DrugBank/split_by_pairs/DrugBank_drugs_normalized_ranks.npy

usage: python scripts/get_normalized_ranks.py [--base-dir DIR] [--source-dir DIR] [--delete-parts]
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.parse
import urllib.request

import numpy as np

DOI = "doi:10.7910/DVN/ZFTW3J"
SERVER = "https://dataverse.harvard.edu"
SUBDIR = "model_output/DrugBank/split_by_pairs"
PARTS_DIRNAME = "normalized_ranks_by_outcome"
OUT_NAME = "DrugBank_drugs_normalized_ranks.npy"
N_OUTCOMES, N_DRUGS = 158, 11607
USER_AGENT = "madrigal-get-normalized-ranks/1.0"


def part_name(i):
    return f"normalized_ranks_outcome_{i:03d}.npy"


def md5_of(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def http_get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=120)


def server_files():
    url = f"{SERVER}/api/datasets/:persistentId/versions/:latest-published?persistentId={urllib.parse.quote(DOI)}"
    files = json.load(http_get(url))["data"]["files"]
    return {(f.get("directoryLabel", ""), f["label"]): f["dataFile"] for f in files}


def download(file_id, dest):
    tmp = dest + ".part"
    with http_get(f"{SERVER}/api/access/datafile/{file_id}") as r, open(tmp, "wb") as fh:
        while True:
            block = r.read(1 << 24)
            if not block:
                break
            fh.write(block)
    os.replace(tmp, dest)


def read_manifest(path):
    sums = {}
    with open(path) as fh:
        for line in fh:
            if line.strip():
                md5, name = line.split(None, 1)
                sums[name.strip()] = md5
    return sums


def fetch_parts(parts_dir):
    files = server_files()
    folder = f"{SUBDIR}/{PARTS_DIRNAME}"
    for i in range(N_OUTCOMES):
        name = part_name(i)
        info = files.get((folder, name))
        if info is None:
            sys.exit(f"{name} is not in the latest published version of {DOI}")
        dest = os.path.join(parts_dir, name)
        if os.path.isfile(dest) and os.path.getsize(dest) == info["filesize"] and md5_of(dest) == info["md5"]:
            continue
        download(info["id"], dest)
        if md5_of(dest) != info["md5"]:
            sys.exit(f"md5 mismatch after download: {name}")
        print(f"downloaded {name} ({i + 1}/{N_OUTCOMES})", flush=True)
    manifest = files.get((folder, "MD5SUMS.txt"))
    if manifest is not None:
        download(manifest["id"], os.path.join(parts_dir, "MD5SUMS.txt"))


def join(parts_dir, out_path):
    manifest = os.path.join(parts_dir, "MD5SUMS.txt")
    sums = read_manifest(manifest) if os.path.isfile(manifest) else {}
    for i in range(N_OUTCOMES):
        name = part_name(i)
        path = os.path.join(parts_dir, name)
        if name in sums and md5_of(path) != sums[name]:
            sys.exit(f"md5 mismatch: {name}")
    tmp = out_path + ".tmp"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(N_OUTCOMES, N_DRUGS, N_DRUGS))
    for i in range(N_OUTCOMES):
        part = np.load(os.path.join(parts_dir, part_name(i)), mmap_mode="r")
        if part.shape != (N_DRUGS, N_DRUGS) or part.dtype != np.float32:
            sys.exit(f"unexpected shape or dtype in {part_name(i)}: {part.shape} {part.dtype}")
        out[i] = part
        del part
    out.flush()
    del out
    if OUT_NAME in sums and md5_of(tmp) != sums[OUT_NAME]:
        os.remove(tmp)
        sys.exit(f"md5 of the assembled array differs from the value in MD5SUMS.txt")
    os.replace(tmp, out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-dir", default=os.environ.get("BASE_DIR"), help="data directory (BASE_DIR of the .env file)")
    ap.add_argument("--source-dir", help="folder that already holds the 158 files and MD5SUMS.txt; no download")
    ap.add_argument("--delete-parts", action="store_true", help="delete the 158 downloaded files after the array is written")
    args = ap.parse_args()
    if not args.base_dir:
        sys.exit("pass --base-dir or set BASE_DIR")
    out_dir = os.path.join(args.base_dir, SUBDIR)
    out_path = os.path.join(out_dir, OUT_NAME)
    if os.path.exists(out_path):
        sys.exit(f"{out_path} exists; remove it first")
    parts_dir = args.source_dir or os.path.join(out_dir, PARTS_DIRNAME)
    os.makedirs(out_dir, exist_ok=True)
    if not args.source_dir:
        os.makedirs(parts_dir, exist_ok=True)
        fetch_parts(parts_dir)
    join(parts_dir, out_path)
    if args.delete_parts and not args.source_dir:
        for i in range(N_OUTCOMES):
            os.remove(os.path.join(parts_dir, part_name(i)))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
