"""量程记录器：初始 null、running max/min、状态机与重置。"""

import numpy as np

from skin_draw.range_monitor import (STATUS_NEVER_PRESSED, STATUS_OBSERVING, STATUS_OK,
                                     STATUS_SATURATED, STATUS_UNKNOWN, RangeMonitor)


def test_initial_cells_are_null_and_unknown():
    monitor = RangeMonitor()
    monitor.configure(1, (1, 2), [[True, False]])
    snapshot = monitor.snapshot()
    assert len(snapshot.cells) == 1
    cell = snapshot.cells[0]
    assert cell.no_contact_max is None
    assert cell.press_min is None
    assert cell.span is None
    assert cell.status == STATUS_UNKNOWN


def test_running_max_min_and_span():
    monitor = RangeMonitor(min_contact_frames=3)
    monitor.configure(1, (1, 1), [[True]])
    baseline = np.array([[2500.]])
    monitor.observe(1, np.array([[2500.]]), baseline)
    monitor.observe(1, np.array([[2502.]]), baseline)
    cell = monitor.snapshot().cells[0]
    assert cell.no_contact_max == 2502
    assert cell.press_min is None
    assert cell.status == STATUS_NEVER_PRESSED

    for value in (2400, 2390, 2395):
        monitor.observe(1, np.array([[value]]), baseline)
    cell = monitor.snapshot().cells[0]
    assert cell.press_min == 2390
    assert cell.span == 112
    assert cell.status == STATUS_OK


def test_contact_frames_below_minimum_stay_observing():
    monitor = RangeMonitor(min_contact_frames=3)
    monitor.configure(1, (1, 1), [[True]])
    baseline = np.array([[2500.]])
    monitor.observe(1, np.array([[2500.]]), baseline)
    monitor.observe(1, np.array([[2400.]]), baseline)
    assert monitor.snapshot().cells[0].status == STATUS_OBSERVING


def test_saturation_and_reset():
    monitor = RangeMonitor(min_contact_frames=1)
    monitor.configure(1, (1, 1), [[True]])
    baseline = np.array([[2500.]])
    monitor.observe(1, np.array([[2500.]]), baseline)
    for _ in range(3):
        monitor.observe(1, np.array([[3.]]), baseline)
    cell = monitor.snapshot().cells[0]
    assert cell.status == STATUS_SATURATED
    assert cell.span == 2497

    monitor.reset()
    cell = monitor.snapshot().cells[0]
    # 重置后 U/L 都回到未知，不再用基线当参考值。
    assert cell.status == STATUS_UNKNOWN and cell.no_contact_max is None
    assert cell.press_min is None and cell.span is None


def test_reset_does_not_fabricate_span_from_baseline():
    # 重置后手还按着：只能累积 L，U 仍为空，不得凭空算出 span。
    monitor = RangeMonitor(min_contact_frames=1)
    monitor.configure(1, (1, 1), [[True]])
    baseline = np.array([[2500.]])
    monitor.observe(1, baseline, baseline)
    monitor.reset()
    for _ in range(2):
        monitor.observe(1, np.array([[2000.]]), baseline)
    cell = monitor.snapshot().cells[0]
    assert cell.press_min == 2000 and cell.no_contact_max is None and cell.span is None
    # 松开后第一帧无接触数据就把 U 填回来。
    monitor.observe(1, np.array([[2498.]]), baseline)
    cell = monitor.snapshot().cells[0]
    assert cell.no_contact_max == 2498 and cell.span == 498


def test_test_mode_marks_confirmed_source():
    monitor = RangeMonitor()
    monitor.configure(1, (1, 1), [[True]])
    baseline = np.array([[2500.]])
    monitor.set_confirmed(True)
    monitor.observe(1, np.array([[2500.]]), baseline)
    cell = monitor.snapshot().cells[0]
    assert cell.source == "confirmed"
    assert monitor.snapshot().confirmed is True


def test_restore_point_fills_only_unmeasured_cells():
    monitor = RangeMonitor(min_contact_frames=3)
    monitor.configure(1, (1, 2), [[True, True]])
    baseline = np.array([[2500., 2500.]])
    monitor.observe(1, baseline, baseline)
    # 旧表回填：只补空白点，状态直接是正常，来源标为 imported。
    assert monitor.restore_point(1, 1, 1, 2500., 2000.) is True
    cell = monitor.snapshot().cells[0]
    assert cell.press_min == 2000 and cell.span == 500
    assert cell.status == STATUS_OK and cell.source == "imported"
    # 本次已实测的点不允许被旧表盖掉。
    assert monitor.restore_point(1, 1, 1, 2500., 1000.) is False
    assert monitor.snapshot().cells[0].press_min == 2000
    # 旧值不合理（L > U）或点不存在时直接拒绕。
    assert monitor.restore_point(1, 1, 2, 2400., 2500.) is False
    assert monitor.restore_point(2, 1, 1, 2500., 2000.) is False


def test_reset_clears_imported_flag():
    monitor = RangeMonitor(min_contact_frames=1)
    monitor.configure(1, (1, 1), [[True]])
    monitor.restore_point(1, 1, 1, 2500., 2000.)
    assert monitor.snapshot().cells[0].source == "imported"
    monitor.reset()
    assert monitor.snapshot().cells[0].source == "observed"


def test_locked_block_ignores_frames_until_unlocked():
    monitor = RangeMonitor(min_contact_frames=1)
    monitor.configure(1, (1, 1), [[True]])
    baseline = np.array([[2500.]])
    monitor.observe(1, baseline, baseline)
    monitor.observe(1, np.array([[2400.]]), baseline)
    assert monitor.snapshot().cells[0].press_min == 2400
    # 锁定后误触（更低的值）不得改变量程，帧数也不涨。
    monitor.set_locked(1, True)
    assert monitor.snapshot().cells[0].locked is True
    for _ in range(3):
        monitor.observe(1, np.array([[1500.]]), baseline)
    cell = monitor.snapshot().cells[0]
    assert cell.press_min == 2400 and cell.press_frames == 1
    # 解锁后恢复记录。
    monitor.set_locked(1, False)
    monitor.observe(1, np.array([[2000.]]), baseline)
    assert monitor.snapshot().cells[0].press_min == 2000


def test_lock_only_affects_one_block():
    monitor = RangeMonitor(min_contact_frames=1)
    monitor.configure(1, (1, 1), [[True]])
    monitor.configure(2, (1, 1), [[True]])
    baseline = np.array([[2500.]])
    monitor.set_locked(1, True)
    monitor.observe(1, np.array([[2000.]]), baseline)
    monitor.observe(2, np.array([[2000.]]), baseline)
    cells = {cell.block_id: cell for cell in monitor.snapshot().cells}
    assert cells[1].press_min is None and cells[2].press_min == 2000


def test_undo_restores_reset_block_once():
    monitor = RangeMonitor(min_contact_frames=1)
    monitor.configure(1, (1, 1), [[True]])
    baseline = np.array([[2500.]])
    monitor.observe(1, baseline, baseline)
    monitor.observe(1, np.array([[2400.]]), baseline)
    assert monitor.snapshot().undo is None
    monitor.reset(1)
    snapshot = monitor.snapshot()
    assert snapshot.cells[0].press_min is None
    assert snapshot.undo == "重置 BLOCK 01 的整块"
    # 撤销后量程与帧数都回来，且只能退一步。
    assert monitor.undo_reset() == "重置 BLOCK 01 的整块"
    cell = monitor.snapshot().cells[0]
    assert cell.press_min == 2400 and cell.span == 100 and cell.press_frames == 1
    assert monitor.snapshot().undo is None
    assert monitor.undo_reset() is None


def test_undo_restores_reset_point():
    monitor = RangeMonitor(min_contact_frames=1)
    monitor.configure(1, (1, 2), [[True, True]])
    baseline = np.array([[2500., 2500.]])
    monitor.observe(1, baseline, baseline)
    monitor.observe(1, np.array([[2400., 2300.]]), baseline)
    monitor.reset_point(1, 1, 1)
    cells = {cell.col: cell for cell in monitor.snapshot().cells}
    assert cells[1].press_min is None and cells[2].press_min == 2300
    assert monitor.undo_reset() == "重置 BLOCK 01 的选中点"
    cells = {cell.col: cell for cell in monitor.snapshot().cells}
    assert cells[1].press_min == 2400 and cells[2].press_min == 2300


def test_non_undoable_reset_drops_entry():
    monitor = RangeMonitor(min_contact_frames=1)
    monitor.configure(1, (1, 1), [[True]])
    baseline = np.array([[2500.]])
    monitor.observe(1, baseline, baseline)
    monitor.reset(1)
    assert monitor.snapshot().undo is not None
    # 基线/掩码/方向变化引起的清空不允许撤销，同时丢弃旧的可撤销项。
    monitor.reset(1, record_undo=False)
    assert monitor.snapshot().undo is None
    assert monitor.undo_reset() is None


def test_undo_skips_blocks_with_changed_mask():
    monitor = RangeMonitor(min_contact_frames=1)
    monitor.configure(1, (1, 2), [[True, True]])
    baseline = np.array([[2500., 2500.]])
    monitor.observe(1, baseline, baseline)
    monitor.observe(1, np.array([[2400., 2400.]]), baseline)
    monitor.reset(1)
    # 有效点位变了，旧值不能套到新掩码上。
    monitor.configure(1, (1, 2), [[True, False]])
    assert monitor.undo_reset() is None


def test_discard_removes_block():
    monitor = RangeMonitor()
    monitor.configure(1, (1, 1), [[True]])
    monitor.configure(2, (1, 1), [[True]])
    monitor.discard(1)
    assert [cell.block_id for cell in monitor.snapshot().cells] == [2]


def test_reset_point_only_clears_one_cell():
    monitor = RangeMonitor()
    monitor.configure(1, (1, 2), [[True, True]])
    baseline = np.array([[2500., 2400.]])
    monitor.observe(1, baseline, baseline)
    monitor.reset_point(1, 1, 1)
    cells = {cell.col: cell for cell in monitor.snapshot().cells}
    # U 也一起清掉，而不是用基线回填。
    assert cells[1].status == STATUS_UNKNOWN and cells[1].no_contact_max is None
    assert cells[2].no_contact_max == 2400


def test_reset_without_seed_drops_baseline_reference():
    monitor = RangeMonitor()
    monitor.configure(1, (1, 1), [[True]])
    baseline = np.array([[2500.]])
    monitor.observe(1, baseline, baseline)
    monitor.reset(keep_baseline=False)
    cell = monitor.snapshot().cells[0]
    assert cell.status == STATUS_UNKNOWN and cell.no_contact_max is None


def test_reset_points_clears_whole_selection_with_one_undo():
    monitor = RangeMonitor(min_contact_frames=1)
    monitor.configure(1, (1, 3), [[True, True, True]])
    baseline = np.array([[2500., 2500., 2500.]])
    monitor.observe(1, baseline, baseline)
    monitor.observe(1, np.array([[2400., 2300., 2200.]]), baseline)
    assert monitor.reset_points(1, [(1, 1), (1, 3)]) == 2
    cells = {cell.col: cell for cell in monitor.snapshot().cells}
    assert cells[1].press_min is None and cells[3].press_min is None
    assert cells[2].press_min == 2300   # 没选中的点不动
    assert monitor.snapshot().undo == "重置 BLOCK 01 的 2 个选中点"
    # 一次撤销把两个点一起退回来，而不是只恢复最后一个。
    assert monitor.undo_reset() == "重置 BLOCK 01 的 2 个选中点"
    cells = {cell.col: cell for cell in monitor.snapshot().cells}
    assert cells[1].press_min == 2400 and cells[3].press_min == 2200


def test_reset_points_ignores_bad_targets():
    monitor = RangeMonitor(min_contact_frames=1)
    monitor.configure(1, (1, 2), [[True, True]])
    before = monitor.revision
    assert monitor.reset_points(1, [(9, 9)]) == 0
    assert monitor.reset_points(1, []) == 0
    assert monitor.reset_points(2, [(1, 1)]) == 0
    # 没真正重置就不该产生新 revision，否则会触发无意义的落盘。
    assert monitor.revision == before
