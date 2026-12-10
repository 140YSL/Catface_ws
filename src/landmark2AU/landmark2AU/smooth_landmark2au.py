#!/usr/bin/env python3
"""Edit monotone AU calibration curves without modifying the source CSV.

NPY layout: (11, 501, 2), in AU_NAMES order; [:, :, 0] is actual intensity
0..5 in steps of .01, and [:, :, 1] is the corresponding estimator value.
Run this file directly, or use the smooth_landmark2au console entry point.
"""

import argparse
import csv
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.optimize import least_squares


# Keep this order consistent with landmark2au_analysis.METRICS. Do not import
# that module here: it selects the noninteractive Agg backend and loads CV code.
AU_NAMES = (
    'LAU143', 'RAU143', 'LEAD104', 'READ104', 'LEAD101', 'READ101',
    'LEAD106', 'READ106', 'AU109-110', 'AU26', 'AU118',
)
SYMMETRY = {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4, 6: 7, 7: 6}
# Compensate simulated ear pitch direction in the editor only: keep each AU's
# image group and intensity, but read the opposite pitch estimator column.
CONTROL_ESTIMATORS = {
    'LEAD101': 'LEAD106', 'READ101': 'READ106',
    'LEAD106': 'LEAD101', 'READ106': 'READ101',
}
CONTROL_X = np.arange(26, dtype=np.float64) / 5
CURVE_X = np.arange(501, dtype=np.float64) / 100
WORKSPACE = Path(__file__).resolve().parents[3]
DEFAULT_CSV = WORKSPACE / 'cat_video/sim/landmark2au_analysis/au_estimates.csv'
DEFAULT_NPY = Path(__file__).resolve().parent.parent / 'config/landmark2au_curves.npy'


def read_csv_controls(path):
    """Read each AU's image group, swapping only ear pitch estimator columns."""
    controls = np.full((len(AU_NAMES), len(CONTROL_X)), np.nan)
    groups = {('AU109+110' if name == 'AU109-110' else name): i
              for i, name in enumerate(AU_NAMES)}
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'au', 'intensity', *(name + '_estimate' for name in AU_NAMES)}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError('CSV missing columns: ' + ', '.join(sorted(missing)))
        for line, row in enumerate(reader, start=2):
            if row['au'] not in groups:
                continue
            index = groups[row['au']]
            estimator = CONTROL_ESTIMATORS.get(AU_NAMES[index], AU_NAMES[index])
            try:
                intensity = float(row['intensity'])
                value = float(row[estimator + '_estimate'])
            except (TypeError, ValueError) as error:
                raise ValueError(f'CSV line {line}: invalid intensity/estimate') from error
            if not np.isfinite([intensity, value]).all():
                raise ValueError(f'CSV line {line}: nonfinite intensity/estimate')
            matches = np.flatnonzero(np.isclose(CONTROL_X, intensity, rtol=0, atol=1e-8))
            if len(matches) != 1:
                raise ValueError(f'CSV line {line}: expected intensity 0..5, step 0.2')
            sample = matches[0]
            if np.isfinite(controls[index, sample]):
                raise ValueError(f'CSV line {line}: duplicate {row["au"]}/{intensity}')
            controls[index, sample] = value
    if not np.isfinite(controls).all():
        index, sample = np.argwhere(~np.isfinite(controls))[0]
        raise ValueError(f'CSV missing {AU_NAMES[index]}/{CONTROL_X[sample]:.1f}')
    return controls


def monotone_fit(values, increasing=True):
    """Fit a strictly monotone, smooth sigmoid to the control ordinates.

    The four parameters are lower level, positive range, midpoint and positive
    slope.  Least-squares fitting deliberately allows control-point residuals;
    unlike piecewise interpolation this cannot create a corner at every point.
    Reversing the ordinates provides the decreasing variant while retaining a
    positive derivative in the requested direction.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.shape != CONTROL_X.shape or not np.isfinite(values).all():
        raise ValueError('Expected 26 finite control values')
    direction = 1 if increasing else -1
    target = direction * values

    def sigmoid(x, low, span, center, slope):
        z = np.clip(slope * (x - center), -60.0, 60.0)
        return low + span / (1.0 + np.exp(-z))

    low0 = float(np.min(target))
    high0 = float(np.max(target))
    span0 = max(high0 - low0, 1e-3)
    center0 = float(CONTROL_X[np.argmin(np.abs(target - (low0 + high0) / 2))])
    # Normalize ordinates so tiny AU ratios and large manually edited values
    # have the same optimizer conditioning. Keep the inflection within 0..5
    # and limit steepness: a 10%-90% transition spans at least 1.76 AU units.
    normalized_target = (target - low0) / span0
    initial = [0.0, 1.0, 1.0, np.clip(center0, 0.01, 4.99)]

    def residual(parameter):
        low, span, slope, center = parameter
        return sigmoid(CONTROL_X, low, span, center, slope) - normalized_target

    result = least_squares(
        residual, initial,
        bounds=([-4.0, 1e-8, 0.2, 0.0], [2.0, 8.0, 2.5, 5.0]),
        loss='soft_l1', f_scale=0.1, max_nfev=2000,
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError('Unable to fit a smooth monotone AU curve')
    low, span, slope, center = result.x
    fitted = low0 + span0 * sigmoid(CURVE_X, low, span, center, slope)
    # Numerical safety: the analytic sigmoid is strictly increasing, but make
    # the stored grid satisfy a strict finite-difference check as well.
    fitted = np.maximum.accumulate(fitted)
    minimum_step = max(np.finfo(np.float64).eps * max(1.0, np.max(np.abs(fitted))), 1e-12)
    fitted += minimum_step * np.arange(len(fitted))
    return direction * fitted


def load_curves(path):
    """Validate the fixed numeric NPY schema; never load Python objects."""
    curves = np.load(path, allow_pickle=False)
    if not isinstance(curves, np.ndarray):
        curves.close()
        raise ValueError('Expected a numeric .npy array, not an NPZ archive')
    if (curves.shape != (len(AU_NAMES), len(CURVE_X), 2)
            or curves.dtype.kind not in 'fiu' or not np.isfinite(curves).all()):
        raise ValueError('NPY must be a finite numeric array of shape (11, 501, 2)')
    if not np.allclose(curves[:, :, 0], CURVE_X, rtol=0, atol=1e-6):
        raise ValueError('NPY intensity coordinates must be 0..5, step 0.01')
    return curves.astype(np.float64, copy=True)


class CurveStore:
    """Keep CSV controls, editable drafts and saved NPY curves separate."""

    def __init__(self, csv_path, npy_path, increasing=True):
        self.csv_path = Path(csv_path).expanduser().resolve()
        self.npy_path = Path(npy_path).expanduser().resolve()
        if self.npy_path.suffix.lower() != '.npy':
            raise ValueError('Output filename must end in .npy')
        self.increasing = increasing
        self.original = read_csv_controls(self.csv_path)
        self.original.setflags(write=False)
        self.controls = self.original.copy()
        self.loaded_existing = self.npy_path.exists()
        if self.loaded_existing:
            self.saved = load_curves(self.npy_path)
        else:
            self.saved = np.empty((len(AU_NAMES), len(CURVE_X), 2), dtype=np.float64)
            self.saved[:, :, 0] = CURVE_X
            self.saved[:, :, 1] = np.stack([
                monotone_fit(values, increasing) for values in self.controls])
        self.drafts = self.saved.copy()
        self.needs_fit = np.zeros(len(AU_NAMES), dtype=bool)

    def set_control(self, index, sample, value):
        """Change a control ordinate only; the displayed fitted curve stays fixed."""
        if not np.isfinite(value):
            raise ValueError('Control value must be finite')
        self.controls[index, sample] = value
        self.needs_fit[index] = True

    def interpolate(self, index):
        """Update the draft, leaving both the CSV and saved NPY untouched."""
        self.drafts[index, :, 1] = monotone_fit(self.controls[index], self.increasing)
        self.needs_fit[index] = False

    def copy_symmetric(self, index):
        """Copy the counterpart's current fitted draft, not its unfitted controls."""
        other = SYMMETRY.get(index)
        if other is None:
            raise ValueError('该 AU 没有左右对称动作')
        self.drafts[index] = self.drafts[other].copy()
        # Resample controls from the copied curve so the editor remains coherent.
        self.controls[index] = self.drafts[index, ::20, 1]
        self.needs_fit[index] = False
        return other

    def save(self, index):
        """Atomically save only the selected draft; preserve all other saved rows."""
        if self.needs_fit[index]:
            raise ValueError('控制点已改变，请先点击“插值”，再保存拟合曲线')
        # Reload on save to preserve other rows even if another editor saved them.
        output = load_curves(self.npy_path) if self.npy_path.exists() else self.saved.copy()
        output[index] = self.drafts[index]
        self.npy_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.npy_path.parent,
                                             prefix='.landmark2au-', suffix='.npy',
                                             delete=False) as stream:
                temporary = Path(stream.name)
                np.save(stream, output, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.npy_path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
        self.saved = output
        self.loaded_existing = True


class CurveEditor:
    """Matplotlib UI: draggable controls and an immutable dense fitted line."""

    def __init__(self, store, figure):
        from matplotlib.widgets import Button

        self.store = store
        self.figure = figure
        self.index = 0
        self.drag_sample = None
        self.buttons = []
        self.au_buttons = []
        self.axes = figure.add_axes([0.09, 0.36, 0.87, 0.52])
        self.csv_line, = self.axes.plot([], [], ':', color='0.6', label='CSV 原始点（只读）')
        self.fit_line, = self.axes.plot([], [], color='#167ac6', lw=2, label='当前拟合曲线')
        self.control_line, = self.axes.plot([], [], 'o', color='#e58b23', ms=6,
                                           label='可拖动控制点（步长 0.2）', zorder=4)
        self.axes.set_xlabel('实际 AU 强度')
        self.axes.set_ylabel('AU 估计值（CSV 中的估计量）')
        self.axes.grid(alpha=0.25)
        self.axes.legend(loc='best')
        figure.text(0.09, 0.94, 'AU 曲线编辑器', fontsize=17, weight='bold')
        rule = '严格单调递增 S 型' if store.increasing else '严格单调递减 S 型'
        figure.text(0.09, 0.905, f'上下拖动橙色点 → 插值 → 保存；规则：{rule}，不强制过控制点')
        for index, name in enumerate(AU_NAMES):
            row, column = divmod(index, 6)
            button_axes = figure.add_axes([0.09 + column * 0.148, 0.22 - row * 0.065,
                                           0.135, 0.05])
            button = Button(button_axes, name)
            button.on_clicked(lambda event, i=index: self.select(i))
            self.au_buttons.append(button)
            self.buttons.append(button)
        for x, label, callback in [(0.09, '保存', self.save),
                                   (0.39, '由对称获得', self.copy_symmetric),
                                   (0.69, '插值', self.interpolate)]:
            button = Button(figure.add_axes([x, 0.078, 0.27, 0.055]), label)
            button.on_clicked(callback)
            self.buttons.append(button)
        self.status = figure.text(0.09, 0.025, '', fontsize=9)
        self.connections = [
            figure.canvas.mpl_connect('button_press_event', self.on_press),
            figure.canvas.mpl_connect('motion_notify_event', self.on_motion),
            figure.canvas.mpl_connect('button_release_event', self.on_release),
        ]
        self.select(0)
        origin = '已加载 NPY' if store.loaded_existing else 'NPY 尚不存在：已从 CSV 初始化全部曲线，首次保存时创建'
        self.message(f'{origin}；{store.npy_path}')

    def message(self, text, error=False):
        """Display feedback without opening blocking dialogs."""
        self.status.set_text(text)
        self.status.set_color('#b22222' if error else '#333333')
        self.figure.canvas.draw_idle()

    def refresh(self, rescale=False):
        """Redraw controls and the draft, preserving edits on other AU tabs."""
        index = self.index
        self.csv_line.set_data(CONTROL_X, self.store.original[index])
        self.control_line.set_data(CONTROL_X, self.store.controls[index])
        self.fit_line.set_data(CURVE_X, self.store.drafts[index, :, 1])
        dirty = not np.array_equal(self.store.drafts[index], self.store.saved[index])
        state = '控制点有修改，待插值' if self.store.needs_fit[index] else (
            '拟合曲线未保存' if dirty or not self.store.loaded_existing else '拟合曲线已保存')
        self.axes.set_title(f'{AU_NAMES[index]} — {state}')
        if rescale:
            self.axes.relim()
            self.axes.set_autoscaley_on(True)
            self.axes.autoscale_view(scalex=False, scaley=True)
            self.axes.set_xlim(-0.1, 5.1)
            low, high = self.axes.get_ylim()
            padding = max((high - low) * 0.15, 0.01)
            self.axes.set_ylim(low - padding, high + padding)
        self.figure.canvas.draw_idle()

    def select(self, index):
        """Switch AU without discarding any unsaved edits."""
        self.drag_sample = None
        self.index = index
        for i, button in enumerate(self.au_buttons):
            button.color = '#c8e6f5' if i == index else '0.85'
            button.ax.set_facecolor(button.color)
        self.refresh(rescale=True)
        other = SYMMETRY.get(index)
        partner = AU_NAMES[other] if other is not None else '无'
        estimator = CONTROL_ESTIMATORS.get(AU_NAMES[index], AU_NAMES[index])
        self.message(f'图片组：{AU_NAMES[index]}；估计列：{estimator}_estimate；对称动作：{partner}；'
                     '控制点仅上下拖动，蓝线不可拖动')

    def on_press(self, event):
        """Pick a control within 12 display pixels; ignore toolbar pan/zoom."""
        toolbar = getattr(self.figure.canvas, 'toolbar', None)
        if (event.inaxes is not self.axes or event.button != 1
                or (toolbar is not None and toolbar.mode)):
            return
        positions = self.axes.transData.transform(
            np.column_stack((CONTROL_X, self.store.controls[self.index])))
        distances = np.linalg.norm(positions - [event.x, event.y], axis=1)
        sample = int(np.argmin(distances))
        if distances[sample] <= 12:
            self.drag_sample = sample

    def on_motion(self, event):
        """Drag vertically only; do not change the fitted curve until fitting."""
        if (self.drag_sample is None or event.inaxes is not self.axes
                or event.ydata is None or not np.isfinite(event.ydata)):
            return
        self.store.set_control(self.index, self.drag_sample, float(event.ydata))
        self.refresh()
        self.message(f'{AU_NAMES[self.index]}：实际强度 {CONTROL_X[self.drag_sample]:.1f}，'
                     f'估计值 {event.ydata:.6g}；请点击“插值”更新蓝线')

    def on_release(self, event):
        """Finish dragging even if the mouse was released outside the axes."""
        if self.drag_sample is not None:
            self.drag_sample = None
            self.refresh(rescale=True)

    def interpolate(self, event=None):
        """Fit this AU in memory, then refresh its immutable dense curve."""
        self.store.interpolate(self.index)
        self.refresh(rescale=True)
        self.message(f'{AU_NAMES[self.index]}：已生成 501 点严格单调 S 型曲线；点击“保存”写入 NPY')

    def copy_symmetric(self, event=None):
        """Use the symmetric AU's current draft as this AU's fitted curve."""
        try:
            other = self.store.copy_symmetric(self.index)
        except ValueError as error:
            self.message(str(error), error=True)
            return
        self.refresh(rescale=True)
        self.message(f'已将 {AU_NAMES[other]} 的拟合曲线复制到 {AU_NAMES[self.index]}；尚未保存')

    def save(self, event=None):
        """Write this fitted curve, reporting errors without losing the draft."""
        try:
            self.store.save(self.index)
        except (OSError, ValueError) as error:
            self.message(f'保存失败：{error}', error=True)
            return
        self.refresh()
        self.message(f'已保存 {AU_NAMES[self.index]} → {self.store.npy_path}')


def main(argv=None):
    """Open the desktop editor; data processing remains usable without a GUI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=DEFAULT_CSV, help='Read-only analysis CSV')
    parser.add_argument('--npy', type=Path, default=DEFAULT_NPY, help='Editable calibration NPY')
    parser.add_argument('--monotonic', choices=('increasing', 'decreasing'), default='increasing')
    args = parser.parse_args(argv)
    try:
        store = CurveStore(args.csv, args.npy, args.monotonic == 'increasing')
    except (OSError, ValueError) as error:
        parser.exit(1, f'Error: {error}\n')
    import matplotlib
    # The analysis script uses Agg; this standalone editor explicitly needs a GUI.
    matplotlib.use('TkAgg')
    from matplotlib import font_manager
    import matplotlib.pyplot as plt

    available = set(font_manager.get_font_names())
    chinese = [name for name in ('Noto Sans CJK SC', 'Noto Sans CJK JP',
                                'Noto Sans CJK TC', 'WenQuanYi Zen Hei', 'SimHei',
                                'Droid Sans Fallback')
               if name in available]
    matplotlib.rcParams['font.sans-serif'] = chinese + ['DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False
    figure = plt.figure(figsize=(13, 9))
    figure.canvas.manager.set_window_title('smooth_landmark2au — AU 曲线编辑器')
    editor = CurveEditor(store, figure)
    # Keep the editor and widget callbacks alive for the lifetime of the window.
    figure._landmark2au_editor = editor
    plt.show()


if __name__ == '__main__':
    main()
