"""量程导出：CSV null、显示坐标映射、报告文件。"""

import json

from skin_draw.collection_layout import CollectionBlock, CollectionLayout
from skin_draw.mapping import BlockLayout
from skin_draw.range_export import (display_mapping, display_mapping_from_specs, invert_mapping,
                                    new_range_table_path, range_csv_text, read_range_rows,
                                    update_range_file, write_range_report)
from skin_draw.range_monitor import RangeCell, RangeSnapshot


def test_csv_keeps_null_empty():
    snapshot = RangeSnapshot((
        RangeCell(1, 1, 1, 2500., 2400., 100., 5, 3, "ok", "observed"),
        RangeCell(1, 1, 2),
    ), 1, False)
    text = range_csv_text(snapshot, {})
    lines = text.splitlines()
    header = lines[0].split(",")
    # 前 7 列是旧表契约，新增列只能追加在后面，旧报表才能直接合并回来。
    assert header[:7] == ["block_id", "row", "col", "no_contact_max", "press_min",
                          "span", "status"]
    assert header[7:] == ["baseline", "peak_delta", "peak_hold_frames", "press_events",
                          "plateau_frames", "rounds", "span_median", "span_range",
                          "span_cv_pct", "coverage", "flags"]
    first = lines[1].split(",")
    assert first[:7] == ["1", "1", "1", "2500.0", "2400.0", "100.0", "ok"]
    # 本次没有任何轮次与可信度信息：未知写空，计数写 0，不得互相冒充。
    assert first[7] == "" and first[8] == ""
    assert first[11] == "0" and first[16] == ""
    assert lines[2].split(",")[:7] == ["1", "1", "2", "", "", "", "unknown"]


def test_csv_writes_confidence_columns():
    # 多轮中位数、重复性与标记必须落盘，否则离线无法再判断量程可不可信。
    snapshot = RangeSnapshot((
        RangeCell(1, 1, 1, 2500., 2400., 100., 5, 3, "ok", "confirmed", False,
                  baseline=2500., peak_delta=110., peak_hold_frames=12, press_events=3,
                  plateau_frames=15, rounds=3, span_median=96.5, span_range=7.,
                  span_cv_pct=3.1, coverage=.82, flags="edge|repeat_suspect"),
    ), 2, True)
    row = range_csv_text(snapshot, {}).splitlines()[1].split(",")
    assert row[7:9] == ["2500.0", "110.0"]
    assert row[9:11] == ["12", "3"]          # 峰值保持帧数 / 按压事件数
    assert row[11:16] == ["15", "3", "96.5", "7.0", "3.1"]
    assert row[16] == "0.8"                   # 覆盖度按比例写，不写百分比
    assert row[17] == "edge|repeat_suspect"


def test_display_mapping_from_specs_matches_canvas_shape():
    # 画布当前是 1 行 1 列时，量程表也必须只有 (1,1)。
    assert display_mapping_from_specs([BlockLayout(7, 1, 1)]) == {7: {(1, 1): (1, 1)}}


def test_display_mapping_uses_layout_orientation():
    layout = CollectionLayout("skin_layout_v1", (
        CollectionBlock(BlockLayout(1, 2, 3, rotation=90), [[True] * 3] * 2),
    ))
    mapping = display_mapping(layout)
    assert len(mapping[1]) == 6
    # 逆时针旋转 90° 后，显示 (1,1) 对应原始 (1,3)。
    assert mapping[1][(1, 3)] == (1, 1)


def test_new_range_table_path_uses_layout_and_session():
    path = new_range_table_path("skin_layout_v5", "session_20261124_01")
    assert path.parent.name == "ranges"
    assert path.name.startswith("range_skin_layout_v5_session_20261124_01_")
    fallback = new_range_table_path(None, None)
    assert fallback.name.startswith("range_connected_session_")


def test_read_range_rows_keeps_null_and_status(tmp_path):
    path = tmp_path / "old.csv"
    path.write_text("block_id,row,col,no_contact_max,press_min,span,status\n"
                    "1,1,1,2500.0,2400.0,100.0,ok\n"
                    "1,1,2,2480.0,,,never_pressed\n", encoding="utf-8")
    rows = read_range_rows(path)
    assert rows[(1, 1, 1)]["press_min"] == 2400.0
    assert rows[(1, 1, 1)]["status"] == "ok"
    # 空单元格是“未知”，不能读成 0。
    assert rows[(1, 1, 2)]["press_min"] is None and rows[(1, 1, 2)]["span"] is None


def test_invert_mapping_returns_raw_coordinates():
    layout = CollectionLayout("skin_layout_v1", (
        CollectionBlock(BlockLayout(1, 2, 3, rotation=90), [[True] * 3] * 2),
    ))
    inverted = invert_mapping(display_mapping(layout))
    # 正向是原始 (1,3) -> 显示 (1,1)，反向必须能回到原始 (1,3)。
    assert inverted[1][(1, 1)] == (1, 3)


def test_update_range_file_overwrites_csv_and_sibling_json(tmp_path):
    # 合并过旧表后导出：覆写原文件（含同名 JSON），不新建别的表。
    report = tmp_path / "range_20261130-100000.csv"
    report.write_text("stale\n", encoding="utf-8")
    json_path = report.with_suffix(".json")
    json_path.write_text("{}", encoding="utf-8")
    snapshot = RangeSnapshot((
        RangeCell(1, 1, 1, 2500., 2400., 100., 5, 3, "ok", "observed"),
    ), 3, False)
    csv_path, written_json = update_range_file(snapshot, {}, report)
    assert csv_path == report and written_json == json_path
    assert "2500.0" in report.read_text(encoding="utf-8")
    assert json.loads(json_path.read_text(encoding="utf-8"))["cells"][0]["span"] == 100
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "range_20261130-100000.csv", "range_20261130-100000.json"]


def test_report_writes_csv_and_json_without_tmp(tmp_path):
    snapshot = RangeSnapshot((
        RangeCell(1, 1, 1, 2500., 2400., 100., 5, 3, "ok", "confirmed"),
    ), 7, True)
    csv_path, json_path = write_range_report(snapshot, {}, output_dir=tmp_path)
    assert csv_path.exists() and json_path.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["confirmed"] is True
    assert payload["cells"][0]["no_contact_max"] == 2500
    assert payload["cells"][0]["source"] == "confirmed"
    # 锁状态进 JSON，方便后续审计。
    assert payload["cells"][0]["locked"] is False
    assert not list(tmp_path.glob("*.tmp"))
