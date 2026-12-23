"""量程记录的落盘与展示坐标转换。

- CSV 前 7 列固定为 block_id,row,col,no_contact_max,press_min,span,status，
  其后追加可信度列（基线、峰值、轮次、重复性、覆盖度、标记），旧表按已知列读取仍兼容；
- 空值写空字符串，绝不写 0；
- 所有写入使用临时文件 + 原子替换，避免半截文件；
- 工作表按“当前布局 + 场次”生成新文件，不再固定一个 sensor_range_table.csv；
- 提供从 v5 布局原始行列到显示行列的映射，供界面和导出共用。
"""

import csv
import json
import os
from datetime import datetime
from pathlib import Path
import tempfile

from .range_monitor import RangeSnapshot

# 工作表和报告共用同一套表头，旧表才能直接合并回来。
# 新增列只能追加在 status 之后：read_range_rows 按列名取值，旧表不会因此读错。
BASE_HEADER = ("block_id", "row", "col", "no_contact_max", "press_min", "span", "status")
EXTRA_HEADER = ("baseline", "peak_delta", "peak_hold_frames", "press_events",
                "plateau_frames", "rounds", "span_median", "span_range",
                "span_cv_pct", "coverage", "flags")
CSV_HEADER = BASE_HEADER + EXTRA_HEADER
SCHEMA_VERSION = "1.1"


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_range_data_dir() -> Path:
    """量程工作表按“布局 + 场次”分文件存放，不再写死单一文件。"""
    return project_root() / "sensor_test" / "data" / "ranges"


def new_range_table_path(layout_id=None, session_id=None) -> Path:
    """为当前布局/场次创建新的工作表路径；同一布局+场次由调用方复用。"""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    layout = layout_id or "connected"
    session = session_id or "session"
    return default_range_data_dir() / f"range_{layout}_{session}_{stamp}.csv"


def default_range_output_dir() -> Path:
    return project_root() / "sensor_test" / "outputs"


def display_mapping_from_specs(specs) -> dict[int, dict[tuple[int, int], tuple[int, int]]]:
    """当前画布 BlockLayout 列表 -> 原始行列到显示行列的映射。

    直接使用 heatmap.layout_specs，因此行/列、旋转、镜像与界面看到的完全一致；
    这是修复“量程表行列和画布不一致”的关键。
    """
    result = {}
    for spec in specs:
        raw_cols = spec.cols
        index_map = spec.index_map()
        display_rows, display_cols = spec.display_shape
        mapping = {}
        for display_row in range(display_rows):
            for display_col in range(display_cols):
                raw_flat = int(index_map[display_row, display_col])
                raw_row, raw_col = divmod(raw_flat, raw_cols)
                mapping[(raw_row + 1, raw_col + 1)] = (display_row + 1, display_col + 1)
        result[spec.block_id] = mapping
    return result


def display_mapping(layout) -> dict[int, dict[tuple[int, int], tuple[int, int]]]:
    """CollectionLayout -> {块号: {(原始行, 原始列): (显示行, 显示列)}}。

    仅保留给“保存布局”本身的测试/工具使用；界面运行时应优先用
    display_mapping_from_specs(self.heatmap.layout_specs)，才能匹配当前画布。
    """
    if layout is None:
        return {}
    return display_mapping_from_specs(block.spec for block in layout.blocks)


def _cell_position(cell, mapping):
    return mapping.get((cell.row, cell.col), (cell.row, cell.col))


def _ordered_cells(snapshot: RangeSnapshot, mapping):
    rows = []
    for cell in snapshot.cells:
        row, col = _cell_position(cell, mapping.get(cell.block_id, {}))
        rows.append((cell.block_id, row, col, cell))
    rows.sort(key=lambda item: (item[0], item[1], item[2]))
    return rows


def _text(value):
    return "" if value is None else f"{float(value):.1f}"


def _count(value):
    return "" if value is None else str(int(value))


def range_csv_text(snapshot: RangeSnapshot, mapping) -> str:
    lines = [",".join(CSV_HEADER)]
    for block_id, row, col, cell in _ordered_cells(snapshot, mapping):
        lines.append(
            f"{block_id},{row},{col},{_text(cell.no_contact_max)},"
            f"{_text(cell.press_min)},{_text(cell.span)},{cell.status},"
            f"{_text(cell.baseline)},{_text(cell.peak_delta)},"
            f"{_count(cell.peak_hold_frames)},{_count(cell.press_events)},"
            f"{_count(cell.plateau_frames)},{_count(cell.rounds)},"
            f"{_text(cell.span_median)},{_text(cell.span_range)},"
            f"{_text(cell.span_cv_pct)},{_text(cell.coverage)},{cell.flags}")
    return "\n".join(lines) + "\n"


def range_json_text(snapshot: RangeSnapshot, mapping, *, coordinates: str,
                    extra: dict | None = None) -> str:
    cells = []
    counts = {}
    for block_id, row, col, cell in _ordered_cells(snapshot, mapping):
        counts[cell.status] = counts.get(cell.status, 0) + 1
        cells.append({
            "block_id": block_id,
            "row": row,
            "col": col,
            "raw_row": cell.row,
            "raw_col": cell.col,
            "no_contact_max": cell.no_contact_max,
            "press_min": cell.press_min,
            "span": cell.span,
            "rest_frames": cell.rest_frames,
            "press_frames": cell.press_frames,
            "status": cell.status,
            "source": cell.source,
            "locked": cell.locked,
            "baseline": cell.baseline,
            "peak_delta": cell.peak_delta,
            "peak_hold_frames": cell.peak_hold_frames,
            "press_events": cell.press_events,
            "plateau_frames": cell.plateau_frames,
            "rounds": cell.rounds,
            "span_median": cell.span_median,
            "span_range": cell.span_range,
            "span_cv_pct": cell.span_cv_pct,
            "coverage": cell.coverage,
            "flags": cell.flags,
        })
    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "coordinates": coordinates,
        "confirmed": snapshot.confirmed,
        "revision": snapshot.revision,
        "status_counts": counts,
        "quality": snapshot.quality,
        "cells": cells,
    }
    if extra:
        payload.update(extra)
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def atomic_write_text(path, text: str):
    """先写临时文件再替换，避免中断留下半截工作表。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="",
                                         dir=path.parent, prefix=path.name + ".",
                                         suffix=".tmp", delete=False) as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
            temporary = Path(stream.name)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_range_table(snapshot: RangeSnapshot, mapping, path) -> Path:
    """写当前布局/场次对应的工作表；路径由调用方决定。"""
    target = Path(path)
    atomic_write_text(target, range_csv_text(snapshot, mapping))
    return target


def _number(text):
    """空单元格/缺列一律视为未知（None），绝不当作 0。"""
    text = (text or "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def read_range_rows(path) -> dict[tuple[int, int, int], dict]:
    """读回旧工作表/报告 CSV：{(块号, 行, 列): {no_contact_max, press_min, span, status}}。

    行列为文件里的坐标（报告默认是显示方向），回填前需用 invert_mapping 换回原始坐标。
    """
    rows = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            try:
                key = (int(row["block_id"]), int(row["row"]), int(row["col"]))
            except (KeyError, TypeError, ValueError):
                continue  # 表头不匹配或脏行直接跳过，不阻断整份文件
            values = {name: _number(row.get(name))
                      for name in ("no_contact_max", "press_min", "span")}
            values["status"] = (row.get("status") or "").strip()
            rows[key] = values
    return rows


def invert_mapping(mapping) -> dict[int, dict[tuple[int, int], tuple[int, int]]]:
    """显示行列 -> 原始行列；旧表按显示坐标存，回填时必须换回原始坐标。"""
    return {block_id: {display: raw for raw, display in points.items()}
            for block_id, points in mapping.items()}


def write_range_report(snapshot: RangeSnapshot, mapping, *, output_dir=None,
                       coordinates: str = "display",
                       extra: dict | None = None) -> tuple[Path, Path]:
    """写正式报告 CSV + JSON，文件名带时间戳，不覆盖旧报告。"""
    folder = Path(output_dir) if output_dir is not None else default_range_output_dir()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    csv_path = folder / f"range_{stamp}.csv"
    json_path = folder / f"range_{stamp}.json"
    atomic_write_text(csv_path, range_csv_text(snapshot, mapping))
    atomic_write_text(json_path, range_json_text(snapshot, mapping,
                                                 coordinates=coordinates, extra=extra))
    return csv_path, json_path


def update_range_file(snapshot: RangeSnapshot, mapping, path, *, coordinates: str = "display",
                      extra: dict | None = None) -> tuple[Path, Path | None]:
    """把当前量程覆写回已合并的旧文件；同名 JSON 存在时一并更新。

    合并不再新建报告：导出时更新用户选中的那张表，时间戳保持不变。
    """
    target = Path(path)
    atomic_write_text(target, range_csv_text(snapshot, mapping))
    json_path = target.with_suffix(".json")
    if json_path.exists():
        atomic_write_text(json_path, range_json_text(snapshot, mapping,
                                                    coordinates=coordinates, extra=extra))
        return target, json_path
    return target, None
