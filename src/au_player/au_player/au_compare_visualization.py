"""Compare two AU NPZ files using the existing smoothing algorithms."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .au_visualization_smooth import (
        AU_DESCRIPTIONS, AU_GROUPS, SMOOTH_FUNCS, SMOOTH_METHOD,
        load_au_data, make_smooth_x,
    )
else:
    from au_visualization_smooth import (
        AU_DESCRIPTIONS, AU_GROUPS, SMOOTH_FUNCS, SMOOTH_METHOD,
        load_au_data, make_smooth_x,
    )


DATA_DIRECTORY = (Path(__file__).resolve().parent / "../../../cat_video/test").resolve()
NPZ_PATH_1 = DATA_DIRECTORY / "seedance_test2_auto.npz"
NPZ_PATH_2 = DATA_DIRECTORY / "seedance_test2_manual.npz"


def load_comparison_data(path):
    """Load sorted samples and validate the one-dimensional AU time series."""
    timestamps, au_values = load_au_data(path)
    if timestamps.ndim != 1 or timestamps.size == 0:
        raise ValueError(f"{path}: time must be a nonempty one-dimensional array")
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError(f"{path}: timestamps must be finite and unique")
    for name, values in au_values.items():
        if values.shape != timestamps.shape or not np.isfinite(values).all():
            raise ValueError(f"{path}: {name} must contain one finite value per timestamp")
    return timestamps, au_values


def plot_comparison(path_1, path_2, method=SMOOTH_METHOD):
    """Plot eleven AU comparisons in a 4-by-3 grid without saving data."""
    smooth_func = SMOOTH_FUNCS[method]
    datasets = []
    for index, path in enumerate((path_1, path_2), start=1):
        path = Path(path).expanduser()
        timestamps, values = load_comparison_data(path)
        datasets.append((timestamps, values, make_smooth_x(timestamps),
                         f"文件{index}：{path.name}"))

    fig, axes = plt.subplots(4, 3, figsize=(20, 15), sharex=True, sharey=True)
    au_names = sum(AU_GROUPS, [])
    descriptions = sum(AU_DESCRIPTIONS, [])
    for ax, name, description in zip(axes.flat, au_names, descriptions):
        for (timestamps, values, smooth_x, label), color, marker, linestyle in zip(
            datasets, ("tab:blue", "tab:orange"), ("o", "^"), ("-", "--")
        ):
            raw_y = values[name]
            if len(timestamps) >= 4:
                smooth_y = smooth_func(timestamps, raw_y, smooth_x)
            else:
                smooth_y = np.clip(np.interp(smooth_x, timestamps, raw_y), 0, 5)
            ax.scatter(timestamps, raw_y, s=14, alpha=0.5, color=color,
                       marker=marker, label=f"{label}（散点）")
            ax.plot(smooth_x, smooth_y, color=color, linestyle=linestyle,
                    linewidth=1.6, label=f"{label}（平滑曲线）")
        ax.set_title(f"{name} · {description}")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("AU Intensity")
        ax.set_ylim(-0.5, 5.5)
        ax.set_yticks(range(6))
        ax.tick_params(labelbottom=True, labelleft=True)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=7)

    for ax in axes.flat[len(au_names):]:
        ax.set_visible(False)
    fig.suptitle(f"AU 双文件对比 · {method} 平滑\n"
                 f"文件1：{Path(path_1).name}    文件2：{Path(path_2).name}")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def main():
    """Read two input files and show their raw and smoothed AU curves."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz_1", nargs="?", type=Path, default=NPZ_PATH_1,
                        help="First NPZ file (default: seedance_test_auto.npz)")
    parser.add_argument("npz_2", nargs="?", type=Path, default=NPZ_PATH_2,
                        help="Second NPZ file (default: seedance_test_manual.npz)")
    parser.add_argument("--method", choices=tuple(SMOOTH_FUNCS), default=SMOOTH_METHOD,
                        help="Smoothing method (default: %(default)s)")
    args = parser.parse_args()
    plot_comparison(args.npz_1, args.npz_2, method=args.method)
    plt.show()


if __name__ == "__main__":
    main()
