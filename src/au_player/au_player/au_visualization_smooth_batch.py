"""Batch smoothing: process every .npz file in a folder.

For each npz file this script runs the same pipeline as
au_visualization_smooth.py, then saves:
  - <name>_smooth.png  : plot of the smoothed curves (same folder)
  - <name>_smooth.npz  : smoothed curves at SMOOTH_SAMPLE_RATE (same folder)

Usage:
    python au_visulization_smooth_batch.py /path/to/folder
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # batch mode: save figures instead of showing them
import matplotlib.pyplot as plt
import numpy as np

import au_visualization_smooth as aus


def process_npz(npz_path: Path) -> None:
    smooth_npz_path = npz_path.parent / f"{npz_path.stem}_smooth.npz"
    smooth_png_path = npz_path.parent / f"{npz_path.stem}_smooth.png"

    # Skip files produced by this script to avoid re-processing outputs.
    if npz_path.stem.endswith("_smooth"):
        print(f"skip (already smoothed): {npz_path}")
        return

    timestamps, au_values = aus.load_au_data(npz_path)
    smooth_x = aus.make_smooth_x(timestamps)

    # Same smoothing pipeline as aus.save_smoothed_npz, but with per-file path.
    smooth_func = aus.SMOOTH_FUNCS[aus.SMOOTH_METHOD]
    smoothed_values = {}
    for au_name, values in au_values.items():
        if len(timestamps) >= 4:
            smoothed_values[au_name] = smooth_func(timestamps, values, smooth_x)
        else:
            smoothed_values[au_name] = np.clip(
                np.interp(smooth_x, timestamps, values), 0, 5
            )
    np.savez(smooth_npz_path, time=smooth_x, **smoothed_values)
    print(f"saved: {smooth_npz_path}")

    # Reuse plot_groups; point its title at the current file.
    aus.NPZ_PATH = npz_path
    fig = aus.plot_groups(timestamps, au_values)
    fig.savefig(smooth_png_path, dpi=150)
    plt.close(fig)
    print(f"saved: {smooth_png_path}")


def main(folder: Path) -> None:
    npz_files = sorted(folder.glob("*.npz"))
    if not npz_files:
        print(f"no .npz files found in {folder}")
        return
    for npz_path in npz_files:
        try:
            process_npz(npz_path)
        except Exception as exc:  # keep processing remaining files
            print(f"FAILED: {npz_path}: {exc}")


if __name__ == "__main__":
    smooth_path = "/home/ysl/Desktop/CatFace/Catface_ws/cat_video/organized_model/excited"
    main(Path(smooth_path))
