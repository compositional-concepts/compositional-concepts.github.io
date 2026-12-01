#!/usr/bin/env python3
"""Build a demonstration pool that holds only a run's own k demonstrations.

Few-shot evaluation conditions COIN's encoder only on the k demonstrations it
was fine-tuned on. This script copies those demonstrations (listed in a draw
file, see `draws/`) from the held-out task files into fresh HDF5 files,
renumbered demo_0..demo_{k-1}; pass the output directory to
`run_eval.py --compositional_demo_dir`.

Usage: python tools/build_kdemo_pool.py SRC_DIR DRAW_JSON OUT_DIR
  SRC_DIR   = e.g. DATA_ROOT/libero_90_heldout
  DRAW_JSON = e.g. draws/heldout_1demo_draw0.json
"""
import glob
import json
import os
import sys

import h5py


def main():
    src_dir, draw_path, out_dir = sys.argv[1:4]
    draw = json.load(open(draw_path))
    files = sorted(glob.glob(os.path.join(src_dir, "*_demo.hdf5")))
    os.makedirs(out_dir, exist_ok=True)
    for path in files:
        task = os.path.basename(path).replace("_demo.hdf5", "")
        indices = draw[task]
        out_path = os.path.join(out_dir, os.path.basename(path))
        tmp = out_path + ".tmp"
        with h5py.File(os.path.realpath(path), "r") as src, h5py.File(tmp, "w") as dst:
            group = dst.create_group("data")
            for key, value in src["data"].attrs.items():
                group.attrs[key] = value
            for j, idx in enumerate(indices):
                src.copy(src[f"data/demo_{idx}"], group, name=f"demo_{j}")
        os.replace(tmp, out_path)
        print(f"{task}: demos {indices}")
    print("pool written to", out_dir)


if __name__ == "__main__":
    main()
