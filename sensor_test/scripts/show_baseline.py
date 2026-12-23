"""查看“导出基线校准”生成的 CSV：每块每点约 270 帧的原始/滤波波形。

用法（二选一）：
    双击同目录的 run_show_baseline.bat
    .venv\\Scripts\\python.exe sensor_test\\scripts\\show_baseline.py [csv路径]

不指定路径时，自动读取 `sensor_test/data/` 下最新的 baseline_*.csv。
每块一个子图，红粗线是该块 spread 最大的点，灰虚线是该点的批次中位数。
"""

import argparse
import csv
from collections import defaultdict
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SENSOR_DIR = HERE.parent
DATA_DIR = SENSOR_DIR / "data"

try:
    import numpy as np
    import pyqtgraph as pg
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication
except ModuleNotFoundError:
    # 双击 .py 时 Windows 可能用全局 Python（没有 pyqtgraph），自动换成本项目 .venv 重跑。
    venv = HERE.parents[1] / ".venv" / "Scripts" / "python.exe"
    if venv.exists() and Path(sys.executable).resolve() != venv.resolve():
        os.execv(str(venv), [str(venv), str(Path(__file__).resolve()), *sys.argv[1:]])
    raise SystemExit(
        "缺少 numpy/pyqtgraph/PySide6。请用项目环境运行：\n"
        r"  .venv\Scripts\python.exe sensor_test\scripts\show_baseline.py")


def latest_csv(folder):
    files = sorted(folder.glob("baseline_*.csv"))
    if not files:
        raise SystemExit(f"{folder} 下没有 baseline_*.csv，请先在界面点击“导出基线校准”")
    return files[-1]


def load(path):
    blocks = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = int(row["block_id"])
            point = (int(row["row"]), int(row["col"]))
            entry = blocks[key].setdefault(point, {"values": [], "median": 0.,
                                                   "attempt": "", "status": "",
                                                   "filter": ""})
            entry["values"].append(float(row["value"]))
            entry["median"] = float(row["batch_median"])
            entry["attempt"] = row.get("batch_attempt", "")
            entry["status"] = row.get("batch_status", "")
            entry["filter"] = row.get("m3_filter", "")
    return blocks


def point_stats(values):
    """逐点 spread（p95−p5）与首尾 1/3 中位数差，与闸门口径一致。"""
    array = np.asarray(values, dtype=float)
    spread = float(np.percentile(array, 95) - np.percentile(array, 5))
    third = max(1, array.size // 3)
    drift = float(abs(np.median(array[-third:]) - np.median(array[:third])))
    return spread, drift


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", type=Path)
    parser.add_argument("--columns", type=int, default=2)
    parser.add_argument("--max-points", type=int, default=60)
    parser.add_argument("--png", type=Path, help="只渲染为 PNG，不打开窗口")
    args = parser.parse_args()
    path = (args.csv or latest_csv(DATA_DIR)).resolve()
    blocks = load(path)
    if not blocks:
        raise SystemExit(f"{path} 没有数据行")

    app = QApplication([])
    # 中文字体必须在创建绘图控件前设置，否则标题会变成方块。
    app.setFont(QFont("Microsoft YaHei", 9))
    pg.setConfigOptions(antialias=True, background="w", foreground="#333333")

    widget = pg.GraphicsLayoutWidget()
    widget.resize(1500, 900)
    columns = max(1, args.columns)
    total = 0
    for index, key in enumerate(sorted(blocks)):
        points = blocks[key]
        stats = {point: point_stats(entry["values"]) for point, entry in points.items()}
        worst = max(stats, key=lambda point: stats[point][0])
        picked = list(points)[:max(1, args.max_points)]
        plot = widget.addPlot(row=index // columns, col=index % columns)
        for order, point in enumerate(picked):
            values = points[point]["values"]
            plot.plot(np.arange(len(values)), values,
                      pen=pg.mkPen(pg.intColor(order, hues=max(1, len(picked))), width=1))
            total += len(values)
        entry = points[worst]
        plot.plot(np.arange(len(entry["values"])), entry["values"],
                  pen=pg.mkPen("#b91c1c", width=2))
        plot.addLine(y=entry["median"], pen=pg.mkPen("#777777", style=pg.QtCore.Qt.DashLine))
        m3 = {"1": "M3 开", "0": "M3 关"}.get(entry["filter"], "M3 ?")
        plot.setTitle(f"BLOCK {key} · {len(points)} 点 · {len(entry['values'])} 帧 · {m3} · "
                      f"最差点 行{worst[0]}列{worst[1]} spread={stats[worst][0]:.1f} "
                      f"drift={stats[worst][1]:.1f} · {entry['status']}", size="10pt")
        plot.setLabel("bottom", "样本序号（每点约 270 帧）")
        plot.setLabel("left", "ADC")
        plot.showGrid(x=True, y=True, alpha=0.2)

    widget.setWindowTitle(f"基线校准波形 · {path.name}")
    print(f"{path} · {len(blocks)} 块 · {total} 个采样值")
    if args.png:
        app.processEvents()
        widget.grab().save(str(args.png))
        print(f"已保存 {args.png}")
        return
    widget.show()
    raise SystemExit(app.exec())


if __name__ == "__main__":
    main()
