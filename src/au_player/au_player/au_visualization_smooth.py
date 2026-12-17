from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import BSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import Bounds, LinearConstraint, minimize

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP']
plt.rcParams['axes.unicode_minus'] = False   # 正常显示负号

# NPZ_PATH = (Path(__file__).resolve().parent / "../../../cat_video/organized_real/drowsy/1_auto.npz").resolve()
NPZ_PATH = (Path(__file__).resolve().parent / "../../../src/diffusion_model/checkpoints/12-16-22-23/ranked_samples/20261217_153205_914723/epoch3500_loss00127_top1.npz").resolve()
SMOOTH_NPZ_PATH = NPZ_PATH.parent / f"{NPZ_PATH.stem}_smooth.npz"

SMOOTH_SAMPLE_RATE = 120  # 平滑曲线每秒采样点数

SMOOTH_METHOD = "constrained"  # 可选: "pchip" / "chaikin" / "gaussian" / "constrained"

AU_GROUPS = [
    ["LAU143", "RAU143"],
    ["AU109+110", "AU118", "AU26"],
    ["LEAD101", "LEAD104", "LEAD106", "READ101", "READ104", "READ106"],
]

AU_DESCRIPTIONS = [
    ["左眼闭眼", "右眼闭眼"],
    ["皱鼻+上唇提升", "唇部前撅", "下颌下垂"],
    ["左耳向前", "左耳旋转", "左耳向后", "右耳向前", "右耳旋转", "右耳向后"],   
]




def load_au_data(npz_path):
    with np.load(npz_path, allow_pickle=False) as data:
        timestamps = np.asarray(data["time"], dtype=np.float64)
        au_values = {
            au_name: np.asarray(data[au_name]) for au_name in sum(AU_GROUPS, [])
        }
    order = np.argsort(timestamps)
    timestamps = timestamps[order]
    au_values = {name: values[order] for name, values in au_values.items()}
    return timestamps, au_values


def smooth_pchip(timestamps, values, smooth_x):
    smooth_y = PchipInterpolator(timestamps, values)(smooth_x)
    return np.clip(smooth_y, 0, 5)


def smooth_chaikin(timestamps, values, smooth_x, iterations=4):
    xs = np.asarray(timestamps, dtype=float)
    ys = np.asarray(values, dtype=float)
    for _ in range(iterations):
        new_xs = [xs[0]]
        new_ys = [ys[0]]
        for i in range(len(xs) - 1):
            new_xs.extend(
                [0.75 * xs[i] + 0.25 * xs[i + 1], 0.25 * xs[i] + 0.75 * xs[i + 1]]
            )
            new_ys.extend(
                [0.75 * ys[i] + 0.25 * ys[i + 1], 0.25 * ys[i] + 0.75 * ys[i + 1]]
            )
        new_xs.append(xs[-1])
        new_ys.append(ys[-1])
        xs, ys = np.array(new_xs), np.array(new_ys)
    return np.clip(np.interp(smooth_x, xs, ys), 0, 5)


def smooth_gaussian(timestamps, values, smooth_x, sigma=1.5):
    grid = np.linspace(timestamps.min(), timestamps.max(), 1000)
    dense_y = np.interp(grid, timestamps, values)
    smoothed = gaussian_filter1d(dense_y, sigma=sigma, mode="nearest")
    return np.clip(np.interp(smooth_x, grid, smoothed), 0, 5)


def repair_local_outliers(timestamps, values, window_seconds=0.25,
                          minimum_deviation=0.75, mad_factor=3.0):
    """Use both past and future samples; interpolate isolated local outliers."""
    repaired = np.asarray(values, dtype=float).copy()
    outliers = np.zeros(len(repaired), dtype=bool)
    for i, time in enumerate(timestamps):
        start = np.searchsorted(timestamps, time - window_seconds / 2)
        stop = np.searchsorted(timestamps, time + window_seconds / 2, side="right")
        # Exclude the candidate itself so a spike cannot set its own threshold.
        neighbors = np.concatenate((repaired[start:i], repaired[i + 1:stop]))
        if len(neighbors) < 3:
            continue
        median = np.median(neighbors)
        mad = np.median(np.abs(neighbors - median))
        threshold = max(minimum_deviation, mad_factor * 1.4826 * mad)
        outliers[i] = abs(repaired[i] - median) > threshold
    good = ~outliers
    if np.any(outliers) and np.count_nonzero(good) >= 2:
        repaired[outliers] = np.interp(timestamps[outliers], timestamps[good], repaired[good])
    return repaired


def smooth_constrained(timestamps, values, smooth_x, smooth_weight=0.0001,
                       fidelity_weight=0.85, robust_delta=0.8,
                       max_speed=50.0, max_acceleration=200.0,
                       outlier_window=0.12, outlier_threshold=1.0,
                       preserve_endpoints=False):
    """Offline robust C2 spline with time-based curvature and derivative limits.

    Weights apply to mean pseudo-Huber error and mean squared second derivative
    (AU/s²), respectively. They are not comparable to the old unscaled difference
    weight. Increase smooth_weight or decrease fidelity_weight for more smoothing.
    Speed and acceleration bounds apply throughout the spline, including between
    output samples, using the convex-hull property of derivative coefficients.
    """
    timestamps = np.asarray(timestamps, dtype=float)
    values = np.asarray(values, dtype=float)
    smooth_x = np.asarray(smooth_x, dtype=float)
    if (timestamps.ndim != 1 or len(timestamps) < 2
            or values.shape != timestamps.shape
            or not np.isfinite(timestamps).all() or not np.isfinite(values).all()
            or np.any(np.diff(timestamps) <= 0)):
        raise ValueError("Expected finite values and strictly increasing timestamps")
    parameters = [smooth_weight, fidelity_weight, robust_delta, max_speed,
                  max_acceleration, outlier_window, outlier_threshold]
    if not np.isfinite(parameters).all() or min(parameters) <= 0:
        raise ValueError("Smoothing weights, thresholds and derivative limits must be positive")
    if (not np.isfinite(smooth_x).all() or np.any(smooth_x < timestamps[0])
            or np.any(smooth_x > timestamps[-1])):
        raise ValueError("Output timestamps must lie within the input time range")
    cleaned = repair_local_outliers(timestamps, np.clip(values, 0, 5),
                                    outlier_window, outlier_threshold)
    duration = timestamps[-1] - timestamps[0]
    # About ten spline intervals per second, independent of output sampling rate.
    breaks = np.linspace(timestamps[0], timestamps[-1], max(2, int(np.ceil(duration / 0.1)) + 1))
    knots = np.r_[np.repeat(breaks[0], 3), breaks, np.repeat(breaks[-1], 3)]
    count = len(knots) - 4
    basis = BSpline(knots, np.eye(count), 3)
    grid = np.linspace(timestamps[0], timestamps[-1], max(3, int(np.ceil(duration * 60)) + 1))
    design = basis(grid)
    target = np.interp(grid, timestamps, cleaned)
    second = basis.derivative(2)(grid)
    # Trapezoidal integration / duration makes weights stable across video lengths.
    weights = np.ones(len(grid)) / (len(grid) - 1)
    weights[[0, -1]] *= 0.5
    curvature_matrix = second.T @ (weights[:, None] * second)

    def objective(coefficients):
        residual = design @ coefficients - target
        root = np.sqrt(1 + (residual / robust_delta) ** 2)
        fidelity = np.sum(weights * 2 * robust_delta ** 2 * (root - 1))
        curvature = coefficients @ curvature_matrix @ coefficients
        gradient = (fidelity_weight * design.T @ (weights * 2 * residual / root)
                    + 2 * smooth_weight * curvature_matrix @ coefficients)
        return fidelity_weight * fidelity + smooth_weight * curvature, gradient

    # Derivative control coefficients are linear functions of spline coefficients.
    speed_matrix = 3 * np.diff(np.eye(count), axis=0) / (
        knots[4:count + 3] - knots[1:count])[:, None]
    acceleration_matrix = 2 * np.diff(speed_matrix, axis=0) / (
        knots[4:count + 2] - knots[2:count])[:, None]
    constraints = [LinearConstraint(speed_matrix, -max_speed, max_speed),
                   LinearConstraint(acceleration_matrix, -max_acceleration, max_acceleration)]
    # A constant is always feasible, even for data with extreme jumps.
    initial = np.full(count, np.median(cleaned))
    if preserve_endpoints:
        endpoint_values = np.clip(values[[0, -1]], 0, 5)
        constraints.append(LinearConstraint(
            basis(timestamps[[0, -1]]), endpoint_values, endpoint_values))
        # Greville abscissae reproduce the straight line exactly as a cubic spline.
        greville = np.array([knots[i + 1:i + 4].mean() for i in range(count)])
        initial = np.interp(greville, timestamps[[0, -1]], endpoint_values)
    result = minimize(objective, initial, jac=True, method="SLSQP",
                      bounds=Bounds(0, 5), constraints=constraints,
                      options={"maxiter": 500, "ftol": 1e-9})
    if (not result.success or not np.isfinite(result.x).all()
            or np.max(np.abs(speed_matrix @ result.x)) > max_speed + 1e-6
            or np.max(np.abs(acceleration_matrix @ result.x)) > max_acceleration + 1e-6):
        raise RuntimeError(f"Constrained AU smoothing failed: {result.message}")
    return np.clip(basis(smooth_x) @ result.x, 0, 5)


SMOOTH_FUNCS = {
    "pchip": smooth_pchip,
    "chaikin": smooth_chaikin,
    "gaussian": smooth_gaussian,
    "constrained": smooth_constrained,
}


def get_smooth_npz(curve, source_fps=30, output_fps=120, method=None):
    """Return a smoothed (11, T) AU array in memory, without reading/writing NPZ.

    Channels follow AU_GROUPS flattened order. Preserve duration and endpoint
    values; 128 frames at 30 Hz become 509 frames at exactly 120 Hz.
    The constrained method uses the same spline objective and derivative limits
    as the visualization, adding endpoint equality constraints for playback.
    """
    curve = np.asarray(curve, dtype=np.float64)
    if (curve.ndim != 2 or curve.shape[0] != 11 or curve.shape[1] < 2
            or not np.isfinite(curve).all() or np.any((curve < 0) | (curve > 5))):
        raise ValueError("Expected finite (11, T>=2) AU curve in [0, 5]")
    if (not np.isfinite([source_fps, output_fps]).all()
            or min(source_fps, output_fps) <= 0):
        raise ValueError("Sampling rates must be finite and positive")
    method = SMOOTH_METHOD if method is None else method
    smooth_func = SMOOTH_FUNCS[method]
    intervals = (curve.shape[1] - 1) * output_fps / source_fps
    if not np.isclose(intervals, round(intervals)):
        raise ValueError("Duration must contain an integer number of output intervals")
    timestamps = np.arange(curve.shape[1]) / source_fps
    smooth_x = np.arange(round(intervals) + 1) / output_fps
    # Remove possible floating point error at the shared final timestamp.
    smooth_x[-1] = timestamps[-1]
    result = []
    for values in curve:
        if method == "constrained":
            smoothed = smooth_func(timestamps, values, smooth_x, preserve_endpoints=True)
        else:
            smoothed = smooth_func(timestamps, values, smooth_x)
            tau = smooth_x / smooth_x[-1]
            smoothed += ((values[0] - smoothed[0]) * (1 - tau)
                         + (values[-1] - smoothed[-1]) * tau)
        smoothed = np.clip(smoothed, 0, 5)
        smoothed[[0, -1]] = values[[0, -1]]
        result.append(smoothed)
    return np.stack(result)


def make_smooth_x(timestamps):
    count = max(int((timestamps.max() - timestamps.min())* SMOOTH_SAMPLE_RATE), 100) 
    return np.linspace(timestamps.min(), timestamps.max(), count)


def save_smoothed_npz(timestamps, au_values, smooth_x):
    smooth_func = SMOOTH_FUNCS[SMOOTH_METHOD]
    smoothed_values = {}
    for au_name, values in au_values.items():
        if len(timestamps) >= 4:
            smoothed_values[au_name] = smooth_func(timestamps, values, smooth_x)
        else:
            smoothed_values[au_name] = np.clip(np.interp(smooth_x, timestamps, values), 0, 5)
    np.savez(
        SMOOTH_NPZ_PATH,
        time=smooth_x,
        **smoothed_values,
    )
    print(f"saved: {SMOOTH_NPZ_PATH}")


def plot_groups(timestamps, au_values):
    fig, axes = plt.subplots(
        len(AU_GROUPS), 1, figsize=(12, 4 * len(AU_GROUPS)), sharex=True
    )

    for ax, group, description in zip(axes, AU_GROUPS, AU_DESCRIPTIONS):
        for au_name, au_description in zip(group, description):
            values = au_values[au_name]
            ax.scatter(timestamps, values, s=12, alpha=0.6)
            if len(timestamps) >= 4:
                smooth_x = make_smooth_x(timestamps)
                # print("timestamps:", timestamps.min(), timestamps.max())
                smooth_y = SMOOTH_FUNCS[SMOOTH_METHOD](timestamps, values, smooth_x)
                ax.plot(smooth_x, smooth_y, label=f"{au_description} ")
        ax.set_ylabel("AU Intensity")
        ax.set_ylim(-0.5, 5.5)
        ax.set_yticks(range(6))
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", ncol=2, fontsize=8)
        ax.set_title(" / ".join(group))

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"AU Intensities - {NPZ_PATH.name}")
    fig.tight_layout()
    return fig


def main():
    timestamps, au_values = load_au_data(NPZ_PATH)
    save_smoothed_npz(timestamps, au_values, make_smooth_x(timestamps))
    plot_groups(timestamps, au_values)
    plt.show()


if __name__ == "__main__":
    main()
