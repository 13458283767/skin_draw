"""量程判据：按压事件、平台、擦过、覆盖度、多轮重复性与 r_ref 自适应。"""

import numpy as np
import pytest

from skin_draw.live import LiveBuffer
from skin_draw.models import Block
from skin_draw.range_monitor import (STATUS_GLANCING, STATUS_OK, RangeMonitor)
from skin_draw.range_quality import RangeQuality, load_range_quality


BASELINE = np.array([[2500.]])


def _frames(monitor, values, times=1):
    for _ in range(times):
        monitor.observe(1, np.array([[values]]), BASELINE)


def _round(monitor, press_min, rest_frames=3, press_frames=3):
    """一轮 = 静息 → 按压 → 松开；松开帧数要够触发分轮。"""
    _frames(monitor, 2500., rest_frames)
    _frames(monitor, press_min, press_frames)
    _frames(monitor, 2500., rest_frames)


def _monitor(**kwargs):
    options = dict(min_contact_frames=1, rounds=3, round_gap_frames=2, round_max_frames=500,
                   hold_tol_counts=10., hold_ratio=.15, plateau_frames=1, glancing_frames=0,
                   coverage_ratio=.6, repeat_cv_pct=5.)
    options.update(kwargs)
    monitor = RangeMonitor(**options)
    monitor.configure(1, (1, 1), [[True]])
    return monitor


def test_press_events_count_separate_presses():
    monitor = _monitor()
    _frames(monitor, 2500.)
    _frames(monitor, 2000.)
    _frames(monitor, 2500.)
    _frames(monitor, 2000.)
    assert monitor.snapshot().cells[0].press_events == 2


def test_rounds_keep_median_and_repeatability():
    monitor = _monitor()
    for press_min in (2000., 2050., 1950.):
        _round(monitor, press_min)
    cell = monitor.snapshot().cells[0]
    assert cell.rounds == 3
    assert cell.span == 550.          # 历史极值口径不变：2500 - 1950
    assert cell.span_median == 500.   # 三轮中位数
    assert cell.span_range == 100.    # 550 - 450
    assert cell.span_cv_pct == pytest.approx(10., abs=.1)
    # 重复性超过 5% 必须能被下游看到，而不是只留在界面上。
    assert "repeat_suspect" in cell.flags.split("|")


def test_rounds_are_capped_and_round_in_place():
    monitor = _monitor(rounds=2)
    for press_min in (2000., 2100., 1900.):
        _round(monitor, press_min)
    cell = monitor.snapshot().cells[0]
    # 只保留最近 2 轮：2100/1900 对应的 400 与 600
    assert cell.rounds == 2
    assert cell.span_median == 500.


def test_glancing_press_is_not_reported_as_ok():
    monitor = _monitor(glancing_frames=7)
    _frames(monitor, 2500.)
    _frames(monitor, 2000.)          # 一帧到峰即回落
    cell = monitor.snapshot().cells[0]
    assert cell.status == STATUS_GLANCING
    assert "glancing" in cell.flags


def test_sustained_press_passes_glancing_gate():
    monitor = _monitor(glancing_frames=7)
    _frames(monitor, 2500.)
    _frames(monitor, 2000., 12)      # 峰上稳定十余帧
    cell = monitor.snapshot().cells[0]
    assert cell.status == STATUS_OK
    assert "no_plateau" not in cell.flags.split("|")
    assert cell.plateau_frames >= 10


def test_short_flat_press_is_flagged_without_plateau():
    monitor = _monitor(plateau_frames=10)
    _frames(monitor, 2500.)
    _frames(monitor, 2000., 3)
    cell = monitor.snapshot().cells[0]
    assert cell.status == STATUS_OK      # 帧数够，只是没压稳
    assert "no_plateau" in cell.flags.split("|")


def test_coverage_marks_points_that_were_not_pressed_home():
    monitor = _monitor()
    monitor.configure(1, (1, 2), [[True, True]])
    baseline = np.array([[2500., 2500.]])
    for _ in range(2):
        monitor.observe(1, np.array([[2500., 2500.]]), baseline)
    for _ in range(3):
        monitor.observe(1, np.array([[2000., 2400.]]), baseline)
    monitor.observe(1, np.array([[2500., 2500.]]), baseline)
    cells = {cell.col: cell for cell in monitor.snapshot().cells}
    assert cells[1].coverage > 1. and "under_pressed" not in cells[1].flags
    assert cells[2].coverage < .6 and "under_pressed" in cells[2].flags.split("|")


def test_imported_points_skip_observation_flags():
    monitor = _monitor(glancing_frames=7)
    monitor.configure(1, (1, 1), [[True]])
    assert monitor.restore_point(1, 1, 1, 2500., 2000.)
    cell = monitor.snapshot().cells[0]
    # 旧表回填没有经过本轮观测：不能因为“没平台/没停留”被判成擦过。
    assert cell.status == STATUS_OK
    assert cell.flags == "edge"


def test_block_reference_uses_round_median():
    monitor = _monitor()
    for press_min in (2000., 2050., 1950.):
        _round(monitor, press_min)
    reference = monitor.block_reference(1, quantile=95., min_points=1)
    assert reference is not None and 450. <= reference <= 550.
    # 点数不足时不要硬凑一个参考值回来。
    assert monitor.block_reference(1, quantile=95., min_points=5) is None


def test_reference_requires_measured_span():
    monitor = _monitor()
    _frames(monitor, 2500.)          # 只有无接触帧，没有量程
    assert monitor.block_reference(1, min_points=1) is None


def test_quality_roundtrip_reaches_snapshot():
    quality = RangeQuality(rounds=2, glancing_frames=3, coverage_ratio=.5)
    monitor = RangeMonitor.from_quality(quality)
    monitor.configure(1, (1, 1), [[True]])
    payload = monitor.snapshot().quality
    assert payload["rounds"] == 2 and payload["glancing_frames"] == 3
    assert payload["coverage_ratio"] == .5


def test_load_range_quality_defaults_and_rejects_unknown(tmp_path):
    assert load_range_quality(tmp_path / "missing.json").rounds == 3
    bad = tmp_path / "bad.json"
    bad.write_text('{"r_ref_mode": "point_p99"}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_range_quality(bad)
    bad.write_text('{"not_a_field": 1}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_range_quality(bad)


def test_noisy_press_is_not_treated_as_glancing():
    """按压时手抖 ±5 LSB 不能把“压到底”判成擦过——旧判据的实测故障。"""
    monitor = _monitor(glancing_frames=5)
    _frames(monitor, 2500.)
    for value in (2000, 2004, 1997, 2003, 1996, 2005, 2001, 1999, 2006, 1995, 2002, 1998):
        _frames(monitor, float(value))
    cell = monitor.snapshot().cells[0]
    assert cell.status == STATUS_OK
    assert "glancing" not in cell.flags.split("|")
    # 到峰那帧算“还在加压”，不计停留；剩下 11 帧应全部累加（噪声偶尔触发一帧上升也无所谓）。
    assert cell.peak_hold_frames >= 10


def test_quick_tap_after_ramp_is_still_glancing():
    """匀速压到底再立即松手：爬坡帧不能算停留，否则擦过就漏完了。"""
    monitor = _monitor(glancing_frames=5)
    _frames(monitor, 2500.)
    for step in np.linspace(0., 500., 10):   # 10 帧爬坡到 Δ=500
        _frames(monitor, float(2500. - step))
    cell = monitor.snapshot().cells[0]
    assert cell.status == STATUS_GLANCING
    assert cell.peak_hold_frames == 0


def test_peak_tolerance_absorbs_a_single_noise_spike():
    """一帧噪声尖峰把峰值抬高 100 LSB，后续真实按压仍算“停在峰上”。"""
    monitor = _monitor(glancing_frames=5)
    _frames(monitor, 2500.)
    _frames(monitor, 1900.)      # Δ=600 的孤立尖峰
    _frames(monitor, 1950., 10)  # Δ=550，比尖峰低 50，仍在 15% 容差窗内
    cell = monitor.snapshot().cells[0]
    assert cell.status == STATUS_OK
    assert "glancing" not in cell.flags.split("|")


def test_hold_window_scales_with_peak():
    """容差按峰值成比例：重压时窗口宽，轻压时不会把它当成大峰。"""
    assert RangeQuality(hold_tol_counts=8., hold_ratio=.2).hold_ratio == .2
    with pytest.raises(ValueError):
        RangeQuality(hold_ratio=1.5)


def test_glancing_resets_between_rounds():
    """上一轮压得好不能给这一轮洗白：每轮重新累计。"""
    monitor = _monitor(glancing_frames=5)
    _round(monitor, 2000.)       # 第一轮：压住 3 帧
    _frames(monitor, 2500., 3)
    _frames(monitor, 2000.)      # 第二轮只碰一下
    cell = monitor.snapshot().cells[0]
    assert cell.status == STATUS_GLANCING


def test_apply_range_r_ref_overrides_block_reference():
    quality = RangeQuality(min_contact_frames=1, rounds=1, round_gap_frames=2,
                          plateau_frames=1, glancing_frames=0, r_ref_mode="block_p95",
                          r_ref_quantile=95., r_ref_min_points=1)
    buffer = LiveBuffer(calib_n=3, norm="B", filter_enabled=False, range_quality=quality)
    for _ in range(3):
        buffer.receive(Block(1, np.array([[2500]], dtype=np.uint16)))
    for _ in range(3):
        buffer.receive(Block(1, np.array([[2000]], dtype=np.uint16)))
    for _ in range(3):
        buffer.receive(Block(1, np.array([[2500]], dtype=np.uint16)))
    applied = buffer.apply_range_r_ref(95., 1)
    assert list(applied) == [1]
    assert applied[1] == pytest.approx(500.)
    assert buffer.preprocessors[1].r_ref == pytest.approx(500.)
    # 覆盖过的 r_ref 要能跟着块重建保住，否则改一次掩码就悄悄回退到 600。
    assert buffer.r_ref_overrides[1] == pytest.approx(500.)


def test_live_reset_points_returns_count_and_clears():
    buffer = LiveBuffer(calib_n=3, norm="A", filter_enabled=False)
    raw = np.array([[2500, 2500]], dtype=np.uint16)
    for _ in range(3):
        buffer.receive(Block(1, raw))
    for _ in range(3):
        buffer.receive(Block(1, raw))
    assert all(cell.no_contact_max == 2500 for cell in buffer.range_snapshot().cells)
    assert buffer.range_reset_points(1, [(1, 1), (1, 2)]) == 2
    assert all(cell.no_contact_max is None for cell in buffer.range_snapshot().cells)
    assert buffer.range_snapshot().undo == "重置 BLOCK 01 的 2 个选中点"
