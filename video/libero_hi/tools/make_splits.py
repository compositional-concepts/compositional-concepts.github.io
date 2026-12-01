#!/usr/bin/env python3
"""Create the LIBERO-80 / held-out-10 split used for few-shot experiments.

Tasks are ordered by task name (the HDF5 file name without the `_demo.hdf5`
suffix), the same order the dataset loader and the LIBERO-90 benchmark use.
The first 80 tasks form `libero_80`; the last 10 (task indices 80-89) form
`libero_90_heldout`. Both are directories of symbolic links into `libero_90`.

Usage: python tools/make_splits.py DATA_ROOT
  where DATA_ROOT contains the downloaded `libero_90/` directory.
"""
import glob
import os
import sys


def main():
    root = sys.argv[1]
    src = os.path.join(root, "libero_90")
    files = sorted(glob.glob(os.path.join(src, "*_demo.hdf5")),
                   key=lambda p: os.path.basename(p).replace("_demo.hdf5", ""))
    assert len(files) == 90, f"expected 90 LIBERO-90 task files in {src}, found {len(files)}"
    for name, subset in (("libero_80", files[:80]), ("libero_90_heldout", files[80:])):
        out = os.path.join(root, name)
        os.makedirs(out, exist_ok=True)
        for f in subset:
            link = os.path.join(out, os.path.basename(f))
            if not os.path.exists(link):
                os.symlink(os.path.abspath(f), link)
        print(f"{name}: {len(subset)} tasks -> {out}")


if __name__ == "__main__":
    main()
