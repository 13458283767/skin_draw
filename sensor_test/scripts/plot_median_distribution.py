"""按皮肤块统计逐点 270 帧中位数的点分布：默认打开窗口并自动刷新最新导出。

用法：
    .venv\\Scripts\\python.exe sensor_test\\scripts\\plot_median_distribution.py
    ... --watch 0        # 关闭自动刷新
    ... --no-labels      # 不显示点旁的行-列标签
    ... --shared-x       # 所有块共用一条横轴（默认各块按自身量程缩放）
    ... --png out.png    # 只渲染图片后退出，不打开窗口
不指定 csv 时，自动读取 `sensor_test/data/` 下最新的 baseline_*.csv。
"""

import argparse
import csv
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SENSOR_DIR = HERE.parent
DATA_DIR = SENSOR_DIR / "data"
OUTPUT_DIR = SENSOR_DIR / "outputs"

try:
    import numpy as np
    import pyqtgraph as pg
    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication
except ModuleNotFoundError:
    # 双击 .py 时 Windows 可能用全局 Python（没有 pyqtgraph），自动换成本项目 .venv 重跑。
    venv = HERE.parents[1] / ".venv" / "Scripts" / "python.exe"
    if venv.exists() and Path(sys.executable).resolve() != venv.resolve():
        os.execv(str(venv), [str(venv), str(Path(__file__).resolve()), *sys.argv[1:]])
    raise SystemExit(
        "缺少 numpy/pyqtgraph/PySide6。请用项目环境运行：\n"
        r"  .venv\Scripts\python.exe sensor_test\scripts\plot_median_distribution.py")

STATS_PATH = OUTPUT_DIR / "median_distribution_stats.csv"

# 横轴主刻度只在下列“好读”的整数里挑，避免 4 位数标签挤成一片。
NICE_STEPS = (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000)
TARGET_MAJOR_TICKS = 7


def nice_step(span, target=TARGET_MAJOR_TICKS):
    """按横轴跨度挑主刻度步长，使主刻度数量保持在 target 附近。"""
    rough = span / max(1, target)
    for step in NICE_STEPS:
        if step >= rough:
            return step
    return NICE_STEPS[-1]


def block_axis_range(data, min_span=60.0):
    """单块横轴范围：贴合该块自身数据，跨度不足 min_span 时居中撑开。"""
    lo, hi = float(np.min(data)), float(np.max(data))
    if hi - lo < min_span:
        mid = (lo + hi) / 2
        lo, hi = mid - min_span / 2, mid + min_span / 2
    pad = max((hi - lo) * 0.05, 2.0)
    return lo - pad, hi + pad


def latest_csv(folder):
    files = sorted(folder.glob("baseline_*.csv"))
    if not files:
        raise SystemExit(f"{folder} 下没有 baseline_*.csv，请先在界面点击“导出基线校准”")
    return files[-1]


def load_medians(path):
    """(block, row, col) -> 该点的批次中位数；同一点多行取最后一行。"""
    medians = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["block_id"]), int(row["row"]), int(row["col"]))
            medians[key] = float(row["batch_median"])
    return medians


def load_display_layout(path):
    """块号 -> (显示行数, 显示列数, 原始行列到显示行列的映射)；找不到时返回空表。"""
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    result = {}
    for key, block in data.get("blocks", {}).items():
        rows, cols = int(block["rows"]), int(block["cols"])
        raw_cols = int(block["raw_cols"])
        mapping = {}
        for display_row in range(rows):
            for display_col in range(cols):
                raw_index = int(block["saved_to_raw_index"][display_row][display_col])
                raw_row, raw_col = divmod(raw_index, raw_cols)
                # CSV 里的 row/col 从 1 开始，映射表也必须用 1 起始坐标。
                mapping[(raw_row + 1, raw_col + 1)] = (display_row + 1, display_col + 1)
        result[int(key)] = {"rows": rows, "cols": cols, "map": mapping}
    return result


def build(widget, medians, display_layout, layout_name, columns=2, show_labels=True,
          shared_axis=False):
    """清空并重建所有子图；返回 (逐块统计行, 全局点数)。"""
    widget.clear()
    keys = sorted(medians)
    values = np.array([medians[key] for key in keys])
    by_block = defaultdict(dict)
    for block, point_row, point_col in keys:
        by_block[block][(point_row, point_col)] = medians[(block, point_row, point_col)]

    global_median = float(np.median(values))
    axis_low = np.floor((values.min() - 5) / 5) * 5
    axis_high = np.ceil((values.max() + 5) / 5) * 5
    axis_note = "所有块共用一条横轴" if shared_axis else "横轴按各块自身量程缩放，看清块内分布"
    widget.addLabel(
        f"每个圆点 = 一个传感器的 270 帧中位数；横轴 = 中位数 ADC（{axis_note}），"
        f"纵轴 = 行号（按 {layout_name} 显示方向）<br>"
        f"点旁数字 = 显示行-列（例如 3-2 表示第 3 行第 2 列）· "
        f"<span style='color:#b91c1c'>红线</span> = 该块中位数 · "
        f"<span style='color:#888888'>灰虚线</span> = 全局中位数 {global_median:.0f}（超出本块横轴时不显示）",
        row=0, col=0, colspan=columns, size="12pt")

    stats_rows = []
    for index, block in enumerate(sorted(by_block)):
        points = by_block[block]
        data = np.asarray(list(points.values()), dtype=float)
        layout = display_layout.get(block)
        if layout is None:
            rows = max(row for row, _ in points)
            cols = max(col for _, col in points)
            mapping = {(row, col): (row, col) for row, col in points}
        else:
            rows, cols, mapping = layout["rows"], layout["cols"], layout["map"]
        # 按显示方向分行（与热力图看到的行列一致），每列固定一个纵向偏移，点更整齐。
        grouped = defaultdict(list)
        for (raw_row, raw_col), value in points.items():
            display_row, display_col = mapping.get((raw_row, raw_col), (raw_row, raw_col))
            grouped[display_row].append((display_col, value))
        plot = widget.addPlot(row=1 + index // columns, col=index % columns)
        for display_row, items in sorted(grouped.items()):
            items.sort()
            xs = np.array([value for _, value in items], dtype=float)
            offsets = np.array([(col - (cols + 1) / 2) * 0.08 for col, _ in items])
            ys = np.full(xs.size, display_row) + offsets
            plot.plot(xs, ys, pen=None, symbol="o", symbolSize=6,
                      symbolBrush=pg.mkBrush("#2b6f8f"), symbolPen=None)
            # 每个点旁标出“显示行-列”，便于和热力图位置对应；
            # 点位密集时奇数列标在左侧、偶数列标在右侧，减少文字互相压住。
            if show_labels:
                for (display_col, _), x, y in zip(items, xs, ys):
                    side = 1 if display_col % 2 == 0 else -1
                    text = pg.TextItem(f"{display_row}-{display_col}",
                                       color=(90, 90, 90), anchor=(0 if side > 0 else 1, 0.5))
                    text.setFont(QFont("Microsoft YaHei", 6))
                    text.setPos(float(x) + side * 2.5, float(y))
                    plot.addItem(text)
        block_median = float(np.median(data))
        plot.addLine(x=block_median, pen=pg.mkPen("#b91c1c", width=2))
        plot.addLine(x=global_median, pen=pg.mkPen("#999999", style=pg.QtCore.Qt.DashLine))
        plot.setTitle(f"BLOCK {block} · {rows}行×{cols}列 · {data.size} 点 · "
                      f"中位数 {block_median:.0f} · 极差 {data.max() - data.min():.0f} · SD {data.std():.1f}",
                      size="10pt")
        # 默认只按本块数据取横轴，个别坏点或跨块极值不会把点挤成一条竖线；
        # 纵轴为显示行号，第 1 行在最上方。
        lo, hi = (axis_low, axis_high) if shared_axis else block_axis_range(data)
        if show_labels:
            # 两侧留白：奇数列的标签落在点左侧，也需要一点边距才能完整显示。
            pad = (hi - lo) * 0.12
            lo -= pad * 0.4
            hi += pad
        plot.setXRange(lo, hi, padding=0)
        plot.setYRange(0.5, rows + 0.5, padding=0)
        plot.invertY(True)
        step = nice_step(hi - lo)
        plot.getAxis("bottom").setTickSpacing(major=step, minor=step / 5)
        plot.getAxis("left").setTicks([[(row, str(row)) for row in range(1, rows + 1)]])
        plot.setLabel("bottom", "270 帧中位数 (ADC)")
        plot.setLabel("left", "行号")
        plot.showGrid(x=True, y=True, alpha=0.2)
        stats_rows.append([block, data.size, f"{data.min():.0f}", f"{data.max():.0f}",
                           f"{block_median:.0f}", f"{data.max() - data.min():.0f}",
                           f"{data.std():.2f}"])
    stats_rows.append(["all", values.size, f"{values.min():.0f}", f"{values.max():.0f}",
                       f"{global_median:.0f}", f"{values.max() - values.min():.0f}",
                       f"{values.std():.2f}"])
    return stats_rows, values.size


def write_stats(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["block", "points", "min", "max", "median", "range", "sd"])
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", type=Path)
    default_layout = HERE.parents[1] / "dataset" / "skin_layout_v5.json"
    if not default_layout.exists():
        default_layout = HERE.parents[1] / "configs" / "collection_layouts" / "skin_layout_v5.json"
    parser.add_argument("--layout", type=Path, default=default_layout,
                        help="采集布局（默认数据集内的 skin_layout_v5）")
    parser.add_argument("--columns", type=int, default=2)
    parser.add_argument("--png", type=Path, help="只渲染为 PNG 后退出，不打开窗口")
    parser.add_argument("--no-labels", action="store_true", help="不显示点旁的行-列标签")
    parser.add_argument("--shared-x", action="store_true",
                        help="所有块共用一条横轴（默认各块按自身量程缩放）")
    parser.add_argument("--watch", type=float, default=5.,
                        help="窗口模式下每隔 N 秒检查新导出并刷新（0 = 不刷新）")
    args = parser.parse_args()

    app = QApplication([])
    app.setFont(QFont("Microsoft YaHei", 9))
    pg.setConfigOptions(antialias=True, background="w", foreground="#333333")

    display_layout = load_display_layout(args.layout)
    path = (args.csv or latest_csv(DATA_DIR)).resolve()
    medians = load_medians(path)
    if not medians:
        raise SystemExit(f"{path} 没有数据行")

    widget = pg.GraphicsLayoutWidget()
    blocks = len({key[0] for key in medians})
    grid_rows = (blocks + max(1, args.columns) - 1) // max(1, args.columns)
    widget.resize(1500, 250 * grid_rows + 70)

    stats, count = build(widget, medians, display_layout, args.layout.stem, args.columns,
                         show_labels=not args.no_labels, shared_axis=args.shared_x)
    write_stats(STATS_PATH, stats)
    print(f"{path.name} · {count} 点 · 统计 {STATS_PATH}")

    if args.png:
        app.processEvents()
        widget.grab().save(str(args.png))
        print(f"图像 {args.png}")
        return

    widget.setWindowTitle(f"基线中位数分布 · {path.name}")
    if args.watch > 0:
        state = {"key": (path, path.stat().st_mtime)}
        timer = QTimer()

        def refresh():
            newest = latest_csv(DATA_DIR)
            key = (newest, newest.stat().st_mtime)
            if key == state["key"]:
                return
            fresh = load_medians(newest)
            if not fresh:
                return
            state["key"] = key
            stats, count = build(widget, fresh, display_layout, args.layout.stem, args.columns,
                                 show_labels=not args.no_labels, shared_axis=args.shared_x)
            write_stats(STATS_PATH, stats)
            widget.setWindowTitle(f"基线中位数分布 · {newest.name}")
            print(f"已刷新：{newest.name} · {count} 点")

        timer.timeout.connect(refresh)
        timer.start(max(500, int(args.watch * 1000)))

    widget.show()
    raise SystemExit(app.exec())


if __name__ == "__main__":
    main()
