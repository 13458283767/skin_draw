"""基线校准导出：保留最近一批样本、写 CSV、界面按钮落盘。"""

from types import SimpleNamespace

import numpy as np
import pytest

from skin_draw.baseline_export import CSV_HEADER, write_baseline_csv
from skin_draw.live import LiveBuffer
from skin_draw.models import Block
from skin_draw.preprocessing import BaselineGate, BaselineTracker
from skin_draw.ui.main_window import MainWindow


def test_live_buffer_retains_latest_batch_for_export():
    buffer = LiveBuffer(calib_n=3, norm="A", filter_enabled=False)
    for _ in range(3):
        buffer.receive(Block(1, [[2500, 2400]]))
    payload = buffer.baseline_export()
    assert list(payload) == [1]
    row, col, values, median, attempt, status, filtered = payload[1][0]
    assert (row, col) == (0, 0)
    assert (attempt, status) == (1, "fixed")
    assert not filtered
    assert median == pytest.approx(2500.)
    np.testing.assert_allclose(values, [2500., 2500., 2500.])


def test_write_baseline_csv_has_one_row_per_sample(tmp_path):
    payload = {7: [(0, 1, np.array([2500., 2400., 2450.]), 2450., 1, "fixed", False)]}
    path = tmp_path / "baseline_20261119-120000.csv"
    assert write_baseline_csv(path, payload) == 3
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == CSV_HEADER
    # 行列从 1 开始，便于与界面提示“行r列c”对应。
    assert lines[1].split(",") == ["7", "1", "2", "0", "2500.0", "2450.0", "1", "fixed", "0"]


def test_rejected_batch_kept_with_candidate_median():
    tracker = BaselineTracker(calib_n=3, gate=BaselineGate(min_samples=3))
    for value in (2500, 2500, 2000):
        tracker.update(value)
    assert tracker.baseline is None
    assert tracker.last_batch["status"] == "rejected"
    assert tracker.last_batch["median"] == pytest.approx(2500.)
    assert "波动" in tracker.last_batch["issue"]
    tracker.reset()
    assert tracker.last_batch is None and tracker.attempts == 0


def test_main_window_export_writes_csv(app, tmp_path, monkeypatch):
    window = MainWindow(mask_path=tmp_path / "masks.json")
    buffer = LiveBuffer(calib_n=3, norm="A", filter_enabled=False)
    for _ in range(3):
        buffer.receive(Block(1, [[2500, 2400]]))
    window.worker = SimpleNamespace(buffer=buffer)
    monkeypatch.setattr("skin_draw.ui.main_window.default_export_dir",
                        lambda: tmp_path / "sensor_test" / "data")
    try:
        window._export_baseline()
        files = list((tmp_path / "sensor_test" / "data").glob("baseline_*.csv"))
        assert len(files) == 1
        assert files[0].read_text(encoding="utf-8").splitlines()[0].split(",") == CSV_HEADER
    finally:
        window.worker = None
        window.close()
