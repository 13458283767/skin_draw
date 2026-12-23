"""量程面板：按块显示、测试按钮信号与主窗口导出。"""

import json
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QItemSelectionModel

from skin_draw.live import LiveBuffer
from skin_draw.mapping import BlockLayout
from skin_draw.models import Block
from skin_draw.range_monitor import RangeCell, RangeSnapshot
from skin_draw.ui.main_window import MainWindow
from skin_draw.ui.range_panel import RangePanel


def test_panel_shows_selected_block(app):
    panel = RangePanel()
    panel.setChecked(True)
    snapshot = RangeSnapshot((
        RangeCell(1, 1, 1, 2500., 2400., 100., 5, 3, "ok", "observed"),
        RangeCell(2, 1, 1),
    ), 1, False)
    panel.update_snapshot(snapshot, {})
    assert panel.block.count() == 2
    panel.block.setCurrentIndex(0)
    assert panel.table.rowCount() == 1
    assert panel.table.item(0, 2).text() == "2500.0"
    assert panel.table.item(0, 4).text() == "100.0"


def test_test_button_emits_state(app):
    panel = RangePanel()
    seen = []
    panel.test_toggled.connect(seen.append)
    panel.test_button.setChecked(True)
    panel.test_button.setChecked(False)
    assert seen == [True, False]


def test_merge_button_emits_signal(app):
    panel = RangePanel()
    panel.setChecked(True)  # 未展开时 QGroupBox 会禁用子控件
    seen = []
    panel.merge_requested.connect(lambda: seen.append(True))
    panel.merge_button.click()
    assert seen == [True]


def test_export_button_emits_signal(app):
    panel = RangePanel()
    panel.setChecked(True)
    seen = []
    panel.export_requested.connect(lambda: seen.append(True))
    panel.export_button.click()
    assert seen == [True]


def test_lock_button_emits_block_and_state(app):
    panel = RangePanel()
    panel.setChecked(True)
    snapshot = RangeSnapshot((
        RangeCell(2, 1, 1, 2500., 2400., 100., 5, 3, "ok", "observed"),
    ), 1, False)
    panel.update_snapshot(snapshot, {})
    assert panel.lock_button.text() == "锁定当前块"
    seen = []
    panel.lock_requested.connect(lambda *args: seen.append(args))
    panel.lock_button.setChecked(True)
    assert seen == [(2, True)]
    assert panel.lock_button.text() == "解锁当前块"
    # 快照里已锁定时，按钮按实际状态回写。
    locked = RangeSnapshot((
        RangeCell(2, 1, 1, 2500., 2400., 100., 5, 3, "ok", "observed", True),
    ), 2, False)
    panel.update_snapshot(locked, {})
    assert panel.lock_button.isChecked() and panel.is_block_locked()
    assert "已锁定" in panel.status.text()


def test_undo_button_follows_snapshot_and_emits(app):
    panel = RangePanel()
    panel.setChecked(True)
    snapshot = RangeSnapshot((
        RangeCell(2, 1, 1, 2500., 2400., 100., 5, 3, "ok", "observed"),
    ), 1, False)
    panel.update_snapshot(snapshot, {})
    assert panel.undo_button.isEnabled() is False
    with_undo = RangeSnapshot((
        RangeCell(2, 1, 1, 2500., 2400., 100., 5, 3, "ok", "observed"),
    ), 2, False, undo="重置全部量程")
    panel.update_snapshot(with_undo, {})
    assert panel.undo_button.isEnabled() and "重置全部量程" in panel.undo_button.toolTip()
    seen = []
    panel.undo_requested.connect(lambda: seen.append(True))
    panel.undo_button.click()
    assert seen == [True]


def test_reset_menu_emits_point_block_and_all(app):
    panel = RangePanel()
    snapshot = RangeSnapshot((
        RangeCell(2, 1, 1, 2500., 2400., 100., 5, 3, "ok", "observed"),
    ), 1, False)
    panel.update_snapshot(snapshot, {})
    points, blocks, all_resets = [], [], []
    panel.reset_points_requested.connect(lambda *args: points.append(args))
    panel.reset_block_requested.connect(blocks.append)
    panel.reset_all_requested.connect(lambda: all_resets.append(True))
    panel.table.selectRow(0)
    panel.reset_point_action.trigger()
    panel.reset_block_action.trigger()
    panel.reset_all_action.trigger()
    assert points == [(2, [(1, 1)])]
    assert blocks == [2]
    assert all_resets == [True]


def _select_rows(panel, *rows):
    """按行号多选；QTableWidget.selectRow 会清除其他选择，必须走 selectionModel。"""
    flags = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
    for index in rows:
        panel.table.selectionModel().select(panel.table.model().index(index, 0), flags)


def test_reset_menu_handles_multiple_selected_rows(app):
    panel = RangePanel()
    panel.setChecked(True)
    snapshot = RangeSnapshot((
        RangeCell(2, 1, 1, 2500., 2400., 100., 5, 3, "ok", "observed"),
        RangeCell(2, 1, 2, 2500., 2400., 100., 5, 3, "ok", "observed"),
        RangeCell(2, 2, 1, 2500., 2400., 100., 5, 3, "ok", "observed"),
    ), 1, False)
    panel.update_snapshot(snapshot, {})
    seen = []
    panel.reset_points_requested.connect(lambda block, points: seen.append((block, points)))
    _select_rows(panel, 0, 2)
    panel.reset_point_action.trigger()
    # 一次请求带上全部选中点，坐标是硬件原始行列。
    assert seen == [(2, [(1, 1), (2, 1)])]
    assert "2 个点" in panel.status.text()


def test_multi_selection_survives_refresh(app):
    """5 Hz 重建表格后必须仍是多选，否则用户点第二个点时第一个会被清掉。"""
    panel = RangePanel()
    panel.setChecked(True)
    snapshot = RangeSnapshot((
        RangeCell(2, 1, 1, 2500., 2400., 100., 5, 3, "ok", "observed"),
        RangeCell(2, 1, 2, 2500., 2400., 100., 5, 3, "ok", "observed"),
        RangeCell(2, 2, 1, 2500., 2400., 100., 5, 3, "ok", "observed"),
    ), 1, False)
    panel.update_snapshot(snapshot, {})
    _select_rows(panel, 0, 2)
    panel.update_snapshot(snapshot, {})
    selected = panel.table.selectionModel().selectedRows()
    assert len(selected) == 2
    assert {index.row() for index in selected} == {0, 2}


def test_window_range_filters_to_current_layout(app, tmp_path):
    window = MainWindow(mask_path=tmp_path / "masks.json", dataset_dir=tmp_path / "dataset")
    try:
        # 量程表跟随画布 layout_specs，而不是保存布局文件里的旧尺寸。
        window.heatmap.layout_specs = (BlockLayout(7, 1, 1),)
        snapshot = RangeSnapshot((
            RangeCell(7, 1, 1, 2500., 2400., 100., 5, 3, "ok", "observed"),
            RangeCell(8, 1, 1, 2500., 2400., 100., 5, 3, "ok", "observed"),
        ), 1, False)
        filtered = window._range_for_layout(snapshot)
        assert [cell.block_id for cell in filtered.cells] == [7]
    finally:
        window.close()


def test_window_reset_point_recovers_after_no_contact(app, tmp_path):
    window = MainWindow(mask_path=tmp_path / "masks.json", dataset_dir=tmp_path / "dataset")
    buffer = LiveBuffer(calib_n=3, norm="A", filter_enabled=False)
    raw = np.array([[2500, 2400]], dtype=np.uint16)
    for _ in range(3):
        buffer.receive(Block(1, raw))
    for _ in range(3):
        buffer.receive(Block(1, raw))
    window.worker = SimpleNamespace(buffer=buffer)
    try:
        window._refresh_range_panel()
        window.range_panel.table.selectRow(0)
        window.range_panel.reset_point_action.trigger()
        cells = {cell.col: cell for cell in buffer.range_snapshot().cells}
        # 重置选中点后 U/L 都为空（不再用基线回填）。
        assert cells[1].status == "unknown" and cells[1].no_contact_max is None
        assert cells[2].no_contact_max == 2400
        for _ in range(2):
            buffer.receive(Block(1, raw))
        window._refresh_range_panel()
        cells = {cell.col: cell for cell in buffer.range_snapshot().cells}
        assert cells[1].no_contact_max == 2500
    finally:
        window.worker = None
        window.close()


def test_window_merges_old_range_csv(app, tmp_path, monkeypatch):
    window = MainWindow(mask_path=tmp_path / "masks.json", dataset_dir=tmp_path / "dataset")
    buffer = LiveBuffer(calib_n=3, norm="A", filter_enabled=False)
    raw = np.array([[2500, 2400]], dtype=np.uint16)
    for _ in range(3):
        buffer.receive(Block(1, raw))
    for _ in range(3):
        buffer.receive(Block(1, raw))
    window.worker = SimpleNamespace(buffer=buffer)
    old = tmp_path / "old.csv"
    old.write_text("block_id,row,col,no_contact_max,press_min,span,status\n"
                   "1,1,1,2500.0,2000.0,500.0,ok\n"
                   "1,1,2,2400.0,1800.0,600.0,ok\n", encoding="utf-8")
    monkeypatch.setattr("skin_draw.ui.main_window.QFileDialog.getOpenFileName",
                        lambda *args, **kwargs: (str(old), ""))
    monkeypatch.setattr("skin_draw.ui.main_window.new_range_table_path",
                        lambda layout_id=None, session_id=None: tmp_path / "ranges" / "table.csv")
    try:
        window._merge_range_table()
        cells = {cell.col: cell for cell in buffer.range_snapshot().cells}
        # 本次只采了无接触帧，两个点都没有 L，全部由旧表回填。
        assert cells[1].press_min == 2000 and cells[2].press_min == 1800
        assert cells[1].source == "imported"
        # 回填值必须同时进入工作表，否则 30 秒后被自动保存冲掉。
        table = (tmp_path / "ranges" / "table.csv").read_text(encoding="utf-8")
        assert ",2000.0,500.0," in table
        # 合并后记下归属文件：之后导出只更新它。
        assert window._range_merge_target == old
    finally:
        window.worker = None
        window.close()


def test_window_merge_adopts_old_worksheet(app, tmp_path, monkeypatch):
    """合并旧工作表时原地改名接替，不再另存一份副本。"""
    window = MainWindow(mask_path=tmp_path / "masks.json", dataset_dir=tmp_path / "dataset")
    buffer = LiveBuffer(calib_n=3, norm="A", filter_enabled=False)
    raw = np.array([[2500]], dtype=np.uint16)
    for _ in range(3):
        buffer.receive(Block(1, raw))
    for _ in range(3):
        buffer.receive(Block(1, raw))
    window.worker = SimpleNamespace(buffer=buffer)
    folder = tmp_path / "ranges"
    folder.mkdir()
    old = folder / "range_skin_layout_v5_session_20261127-150000.csv"
    old.write_text("block_id,row,col,no_contact_max,press_min,span,status\n"
                   "1,1,1,2500.0,2000.0,500.0,ok\n", encoding="utf-8")
    stale = folder / "range_skin_layout_v5_session_20261127-160000.csv"
    stale.write_text("block_id,row,col,no_contact_max,press_min,span,status\n", encoding="utf-8")
    window._range_file_path = stale
    window._range_file_key = (None, None)
    monkeypatch.setattr("skin_draw.ui.main_window.QFileDialog.getOpenFileName",
                        lambda *args, **kwargs: (str(old), ""))
    adopted = folder / "range_skin_layout_v5_session_20261127-170000.csv"
    monkeypatch.setattr("skin_draw.ui.main_window.new_range_table_path",
                        lambda layout_id=None, session_id=None: adopted)
    try:
        window._merge_range_table()
        # 旧表被改名接替，旧的工作表被清掉，目录里只剩一份合并结果。
        assert not old.exists() and not stale.exists()
        assert window._range_file_path == adopted
        assert window._range_merge_target == adopted
        assert ",2000.0,500.0," in adopted.read_text(encoding="utf-8")
        assert [path.name for path in folder.iterdir()] == [adopted.name]
    finally:
        window.worker = None
        window.close()


def test_window_export_updates_merged_table(app, tmp_path, monkeypatch):
    """合并过旧表后，导出只能更新那张表，不得再新建新表。"""
    window = MainWindow(mask_path=tmp_path / "masks.json", dataset_dir=tmp_path / "dataset")
    buffer = LiveBuffer(calib_n=3, norm="A", filter_enabled=False)
    raw = np.array([[2500]], dtype=np.uint16)
    for _ in range(3):
        buffer.receive(Block(1, raw))
    for _ in range(3):
        buffer.receive(Block(1, raw))
    window.worker = SimpleNamespace(buffer=buffer)
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    report = outputs / "range_20261130-100000.csv"
    report.write_text("block_id,row,col,no_contact_max,press_min,span,status\n"
                      "1,1,1,2500.0,2000.0,500.0,ok\n", encoding="utf-8")
    report_json = report.with_suffix(".json")
    report_json.write_text("{}", encoding="utf-8")
    monkeypatch.setattr("skin_draw.ui.main_window.QFileDialog.getOpenFileName",
                        lambda *args, **kwargs: (str(report), ""))
    monkeypatch.setattr("skin_draw.ui.main_window.default_range_output_dir",
                        lambda: outputs)
    monkeypatch.setattr("skin_draw.ui.main_window.new_range_table_path",
                        lambda layout_id=None, session_id=None: tmp_path / "ranges" / "table.csv")
    try:
        window._merge_range_table()
        window._export_range()
        # 没有新建 range_*.csv，只有原来那张报告；状态栏报“已更新旧表”。
        assert sorted(path.name for path in outputs.iterdir()) == [
            "range_20261130-100000.csv", "range_20261130-100000.json"]
        assert "已更新旧表" in window.range_panel.status.text()
        assert ",2000.0,500.0," in report.read_text(encoding="utf-8")
        assert json.loads(report_json.read_text(encoding="utf-8"))["cells"]
    finally:
        window.worker = None
        window.close()


def test_window_toggle_range_lock(app, tmp_path):
    window = MainWindow(mask_path=tmp_path / "masks.json", dataset_dir=tmp_path / "dataset")
    buffer = LiveBuffer(calib_n=3, norm="A", filter_enabled=False)
    raw = np.array([[2500]], dtype=np.uint16)
    for _ in range(3):
        buffer.receive(Block(1, raw))
    for _ in range(3):
        buffer.receive(Block(1, raw))
    window.worker = SimpleNamespace(buffer=buffer)
    try:
        window._toggle_range_lock(1, True)
        assert buffer.range_snapshot().cells[0].locked is True
        assert "已锁定" in window.range_panel.status.text()
        # 锁定后误触（按压到 2000）不得改变量程。
        buffer.receive(Block(1, np.array([[2000]], dtype=np.uint16)))
        assert buffer.range_snapshot().cells[0].press_min is None
        window._toggle_range_lock(1, False)
        assert buffer.range_snapshot().cells[0].locked is False
    finally:
        window.worker = None
        window.close()


def test_window_reset_can_be_undone(app, tmp_path):
    window = MainWindow(mask_path=tmp_path / "masks.json", dataset_dir=tmp_path / "dataset")
    buffer = LiveBuffer(calib_n=3, norm="A", filter_enabled=False)
    raw = np.array([[2500]], dtype=np.uint16)
    for _ in range(3):
        buffer.receive(Block(1, raw))
    for _ in range(3):
        buffer.receive(Block(1, raw))
    buffer.receive(Block(1, np.array([[2000]], dtype=np.uint16)))
    window.worker = SimpleNamespace(buffer=buffer)
    try:
        assert buffer.range_snapshot().cells[0].press_min == 2000
        window._reset_range_block(1)
        assert buffer.range_snapshot().cells[0].press_min is None
        assert buffer.range_snapshot().undo == "重置 BLOCK 01 的整块"
        window._undo_range_reset()
        assert buffer.range_snapshot().cells[0].press_min == 2000
        assert "已撤销" in window.range_panel.status.text()
        # 只退一步
        window._undo_range_reset()
        assert "没有可撤销" in window.range_panel.status.text()
    finally:
        window.worker = None
        window.close()


def test_window_exports_range_report(app, tmp_path, monkeypatch):
    window = MainWindow(mask_path=tmp_path / "masks.json", dataset_dir=tmp_path / "dataset")
    buffer = LiveBuffer(calib_n=3, norm="A", filter_enabled=False)
    raw = np.array([[2500]], dtype=np.uint16)
    for _ in range(3):
        buffer.receive(Block(1, raw))
    for _ in range(3):
        buffer.receive(Block(1, raw))
    window.worker = SimpleNamespace(buffer=buffer)
    monkeypatch.setattr("skin_draw.ui.main_window.default_range_output_dir",
                        lambda: tmp_path / "outputs")
    monkeypatch.setattr("skin_draw.ui.main_window.new_range_table_path",
                        lambda layout_id=None, session_id=None: tmp_path / "ranges" / "table.csv")
    try:
        window._autosave_range()
        assert (tmp_path / "ranges" / "table.csv").exists()
        window._export_range()
        files = list((tmp_path / "outputs").glob("range_*.csv"))
        assert len(files) == 1
        assert files[0].read_text(encoding="utf-8").splitlines()[0].startswith("block_id,row,col")
    finally:
        window.worker = None
        window.close()
