"""Exercise calibration fitting, persistence and mouse editing without a display."""

import csv

import matplotlib
matplotlib.use('Agg')
from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pytest

from landmark2AU.smooth_landmark2au import (
    AU_NAMES, CONTROL_X, CURVE_X, CurveEditor, CurveStore, load_curves, monotone_fit,
)


@pytest.fixture
def paths(tmp_path):
    """Provide an analysis-style CSV with distinct curves and local output."""
    path = tmp_path / 'au_estimates.csv'
    fields = ['au', 'intensity', 'image', *(name + '_estimate' for name in AU_NAMES)]
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, name in enumerate(AU_NAMES):
            for x in CONTROL_X:
                row = {field: 999 for field in fields}
                row.update(au='AU109+110' if name == 'AU109-110' else name,
                           intensity=x, image='unused.png')
                row[name + '_estimate'] = index + x * 0.1
                writer.writerow(row)
    return path, tmp_path / 'curves.npy'


def test_monotone_projection_and_dense_interpolation():
    """Conflicting points produce a strict smooth sigmoid, not interpolation."""
    values = CONTROL_X.copy()
    values[:4] = [0, 0.6, 0.2, 0.8]
    curve = monotone_fit(values)
    assert curve.shape == (501,)
    assert np.all(np.diff(curve) > 0)
    curvature = np.diff(curve, n=2)
    significant = curvature[np.abs(curvature) > 1e-10]
    assert np.count_nonzero(np.diff(np.sign(significant))) <= 1
    assert not np.allclose(curve[::20], values)
    decreasing = monotone_fit(-values, increasing=False)
    np.testing.assert_allclose(decreasing, -curve)
    flat = monotone_fit(np.zeros(26))
    assert np.all(np.diff(flat) > 0)
    x = CONTROL_X
    expected = 0.1 + 0.8 / (1 + np.exp(-1.4 * (x - 2.3)))
    np.testing.assert_allclose(monotone_fit(expected)[::20], expected, atol=1e-5)


def test_csv_read_only_and_save_selected_curve(paths):
    """Saving a selected draft leaves other drafts unsaved and CSV unchanged."""
    csv_path, npy_path = paths
    original_bytes = csv_path.read_bytes()
    store = CurveStore(*paths)
    assert not npy_path.exists()
    np.testing.assert_allclose(store.original[8], 8 + CONTROL_X * 0.1)
    baseline = store.saved.copy()
    store.set_control(0, 10, 3)
    with pytest.raises(ValueError, match='插值'):
        store.save(0)
    store.interpolate(0)
    store.set_control(2, 10, 5)
    store.interpolate(2)
    store.save(0)
    disk = load_curves(npy_path)
    np.testing.assert_array_equal(disk[0], store.drafts[0])
    np.testing.assert_array_equal(disk[1:], baseline[1:])
    assert not np.array_equal(disk[2], store.drafts[2])
    assert csv_path.read_bytes() == original_bytes
    reopened = CurveStore(*paths)
    np.testing.assert_array_equal(reopened.drafts, disk)
    # Reload-on-save preserves another editor's saved AU row.
    reopened.set_control(1, 12, 4)
    reopened.interpolate(1)
    reopened.save(1)
    store.save(2)
    np.testing.assert_array_equal(load_curves(npy_path)[1], reopened.drafts[1])


def test_symmetry_uses_draft_and_copies_without_aliasing(paths):
    """Copy the current fitted counterpart, without changing its source."""
    store = CurveStore(*paths)
    store.set_control(0, 12, 2)
    store.interpolate(0)
    assert store.copy_symmetric(1) == 0
    np.testing.assert_array_equal(store.drafts[0], store.drafts[1])
    np.testing.assert_array_equal(store.controls[1], store.drafts[0, ::20, 1])
    store.set_control(1, 2, -5)
    store.interpolate(1)
    assert not np.array_equal(store.drafts[0], store.drafts[1])
    with pytest.raises(ValueError, match='没有左右对称'):
        store.copy_symmetric(8)


def test_reject_invalid_npy(paths):
    """Reject wrong dimensions, nonfinite ordinates and shifted x grids."""
    store = CurveStore(*paths)
    wrong_grid = store.saved.copy()
    wrong_grid[0, 0, 0] = 0.5
    for bad in (np.zeros((11, 500, 2)), wrong_grid):
        np.save(paths[1], bad)
        with pytest.raises(ValueError):
            CurveStore(*paths)
    bad = store.saved.copy()
    bad[0, 0, 1] = np.nan
    np.save(paths[1], bad)
    with pytest.raises(ValueError):
        CurveStore(*paths)


@pytest.mark.filterwarnings('ignore:Glyph .* missing from .*')
def test_mouse_drag_and_ui_actions(paths):
    """Move only a control's y coordinate; fit/save/copy via UI callbacks."""
    store = CurveStore(*paths)
    figure = Figure(figsize=(13, 9))
    canvas = FigureCanvasAgg(figure)
    editor = CurveEditor(store, figure)
    canvas.draw()
    assert len(editor.buttons) == 14
    sample = 10
    point = editor.axes.transData.transform([CONTROL_X[sample], store.controls[0, sample]])
    start_curve = store.drafts[0].copy()
    canvas.callbacks.process('button_press_event',
                             MouseEvent('button_press_event', canvas, *point, button=1))
    moved = editor.axes.transData.transform([2.7, 0.4])
    canvas.callbacks.process('motion_notify_event',
                             MouseEvent('motion_notify_event', canvas, *moved, button=1))
    canvas.callbacks.process('button_release_event',
                             MouseEvent('button_release_event', canvas, *moved, button=1))
    assert store.controls[0, sample] == pytest.approx(0.4)
    np.testing.assert_array_equal(editor.control_line.get_xdata(), CONTROL_X)
    np.testing.assert_array_equal(store.drafts[0], start_curve)
    editor.save()
    assert not paths[1].exists()
    editor.interpolate()
    assert not store.needs_fit[0]
    editor.save()
    assert paths[1].exists()
    editor.select(1)
    editor.copy_symmetric()
    np.testing.assert_array_equal(store.drafts[0], store.drafts[1])
    editor.select(0)
    assert store.controls[0, sample] == pytest.approx(0.4)
    # Clicking the dense curve away from orange handles cannot move it.
    location = editor.axes.transData.transform([0.1, store.drafts[0, 10, 1]])
    editor.on_press(MouseEvent('button_press_event', canvas, *location, button=1))
    assert editor.drag_sample is None
    np.testing.assert_array_equal(store.drafts[0, :, 0], CURVE_X)
