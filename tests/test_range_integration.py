"""LiveBuffer 量程钩子：基线 ready 后累计，重置/掩码/测试标记。"""

import numpy as np

from skin_draw.live import LiveBuffer
from skin_draw.models import Block


def test_range_monitor_updates_after_baseline_ready():
    buffer = LiveBuffer(calib_n=3, norm="A", filter_enabled=False)
    raw = np.array([[2500, 2400]], dtype=np.uint16)
    for _ in range(3):
        buffer.receive(Block(1, raw))
    # 标定完成的这几帧不参与量程；先保持无接触。
    for _ in range(3):
        buffer.receive(Block(1, raw))
    snapshot = buffer.range_snapshot()
    cells = {cell.col: cell for cell in snapshot.cells}
    assert cells[1].no_contact_max == 2500
    assert cells[2].no_contact_max == 2400
    assert cells[1].press_min is None

    pressed = np.array([[2400, 2300]], dtype=np.uint16)
    for _ in range(3):
        buffer.receive(Block(1, pressed))
    snapshot = buffer.range_snapshot()
    cells = {cell.col: cell for cell in snapshot.cells}
    assert cells[1].press_min == 2400 and cells[1].span == 100
    assert cells[2].press_min == 2300 and cells[2].span == 100


def test_range_reset_and_confirmed_source():
    buffer = LiveBuffer(calib_n=3, norm="A", filter_enabled=False)
    raw = np.array([[2500]], dtype=np.uint16)
    for _ in range(3):
        buffer.receive(Block(1, raw))
    buffer.range_set_confirmed(True)
    buffer.receive(Block(1, raw))
    snapshot = buffer.range_snapshot()
    assert snapshot.confirmed is True
    assert snapshot.cells[0].source == "confirmed"

    buffer.range_reset()
    cells = buffer.range_snapshot().cells
    # 重置后 U/L 均为未知，下一帧无接触数据重新填出 U。
    assert cells[0].status == "unknown"
    assert cells[0].no_contact_max is None
    buffer.receive(Block(1, raw))
    assert buffer.range_snapshot().cells[0].no_contact_max == 2500


def test_masked_points_are_not_recorded():
    buffer = LiveBuffer(calib_n=3, norm="A", filter_enabled=False)
    from skin_draw.sensor_masks import SensorMasks
    buffer.set_sensor_masks(SensorMasks().with_mask(1, np.array([[True, False]])))
    for _ in range(3):
        buffer.receive(Block(1, [[2500, 999]]))
    snapshot = buffer.range_snapshot()
    assert len(snapshot.cells) == 1
    assert snapshot.cells[0].col == 1


def test_reset_point_keeps_other_points():
    buffer = LiveBuffer(calib_n=3, norm="A", filter_enabled=False)
    raw = np.array([[2500, 2400]], dtype=np.uint16)
    for _ in range(3):
        buffer.receive(Block(1, raw))
    for _ in range(3):
        buffer.receive(Block(1, raw))
    buffer.range_reset_point(1, 1, 1)
    cells = {cell.col: cell for cell in buffer.range_snapshot().cells}
    assert cells[1].status == "unknown" and cells[1].no_contact_max is None
    assert cells[2].no_contact_max == 2400
    buffer.receive(Block(1, raw))
    cells = {cell.col: cell for cell in buffer.range_snapshot().cells}
    assert cells[1].no_contact_max == 2500
