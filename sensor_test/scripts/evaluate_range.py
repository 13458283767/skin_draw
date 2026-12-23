"""量程导出文件（range_*.csv）的传感器一致性评测：统计、指标与配图。

用法：
    .venv\\Scripts\\python.exe sensor_test\\scripts\\evaluate_range.py
    .venv\\Scripts\\python.exe sensor_test\\scripts\\evaluate_range.py <range_xxx.csv>
    ... --out-dir artifacts\\range-eval-xxxxxx   # 指定输出目录
    ... --layout configs\\collection_layouts\\skin_layout_v5.json

不指定 csv 时，自动读取 sensor_test/outputs/ 下最新的 range_*.csv。

输出（默认 artifacts/range-eval-<csv时间戳>/）：
    summary.json     全部统计量，供报告引用
    per_block.csv    每块皮肤的汇总
    per_point.csv    每个传感器点的 ±偏差
    fig1_block_means.png      块均值柱状图 + 相对全局均值偏差
    fig2_bias_heatmap.png     逐点相对块均值的 ±偏差热力图（按布局形状）
    fig3_block_distribution.png  各块点级 ±偏差分布
    fig4_global_hist.png      全局 ±偏差分布与累积分布

指标口径：
    span = no_contact_max - press_min（量程 D）
    逐点 ±值 = (span / 2) / 块均值（或全局均值）× 100%
    逐点偏差仅反映“单次测量的空间一致性”，不是重复性；重复性需多次测量。
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SENSOR_DIR = HERE.parent
PROJECT_ROOT = SENSOR_DIR.parent
OUTPUT_DIR = SENSOR_DIR / "outputs"
DEFAULT_LAYOUT = PROJECT_ROOT / "configs" / "collection_layouts" / "skin_layout_v5.json"


def ensure_deps():
    """缺依赖时自动切回项目 .venv 重跑（双击运行时常见）。"""
    try:
        import numpy  # noqa: F401
        import pyqtgraph  # noqa: F401
        import PySide6  # noqa: F401
    except ModuleNotFoundError:
        venv = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
        if venv.exists() and Path(sys.executable).resolve() != venv.resolve():
            os.execv(str(venv), [str(venv), str(Path(__file__).resolve()), *sys.argv[1:]])
        raise SystemExit("缺少 numpy/pyqtgraph/PySide6，请用项目 .venv 运行。")


def latest_csv(folder):
    files = sorted(folder.glob("range_*.csv"))
    if not files:
        raise SystemExit(f"{folder} 下没有 range_*.csv")
    return files[-1]


def load_points(path):
    """读取 CSV，返回 [(block,row,col,U,L,span,status)]。

    v1.1 之后的导出允许未知点把 U/L/span 写成空字符串（约定“未知不写 0”），
    这类点没有可统计的量，跳过而不是当 0 参与计算。
    """
    points = []
    skipped = 0
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if not row.get("block_id"):
                continue

            def number(name):
                text = (row.get(name) or "").strip()
                return float(text) if text else None

            u, l, span = (number("no_contact_max"), number("press_min"),
                          number("span"))
            if u is None or l is None or span is None:
                skipped += 1
                continue
            points.append({
                "block": int(row["block_id"]),
                "row": int(row["row"]),
                "col": int(row["col"]),
                "u": u,
                "l": l,
                "span": span,
                "status": (row.get("status") or "").strip(),
            })
    if skipped:
        print(f"跳过 {skipped} 个未知点（U/L/span 为空，不参与统计）")
    if not points:
        raise SystemExit(f"{path} 没有有效数据行")
    return points


def load_layout(path):
    """布局块形状：block -> (rows, cols, valid_mask)；文件缺失时返回空。"""
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    blocks = data.get("blocks") or {}
    shapes = {}
    for key, block in blocks.items():
        shapes[int(key)] = (int(block["rows"]), int(block["cols"]), block.get("valid_mask"))
    return shapes


def stats(values):
    """均值/样本SD/CV/极值等基础统计。"""
    import numpy as np

    arr = np.asarray(values, dtype=float)
    n = arr.size
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    q5, q95 = (float(v) for v in np.percentile(arr, [5, 95]))
    mad = float(np.median(np.abs(arr - np.median(arr))))
    return {
        "n": int(n),
        "mean": mean,
        "sd": sd,
        "cv_pct": sd / mean * 100 if mean else 0.0,
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "range": float(arr.max() - arr.min()),
        "p5": q5,
        "p95": q95,
        "mad": mad,
    }


def icc_permutation(groups, iters=3000, seed=20261202):
    """单因素方差分解的 ICC(1) 与块间差异的置换检验 p 值（不依赖 scipy）。"""
    import numpy as np

    rng = np.random.default_rng(seed)
    keys = sorted(groups)
    arrs = [np.asarray(groups[k], dtype=float) for k in keys]
    n_i = np.array([a.size for a in arrs], dtype=float)
    allv = np.concatenate(arrs)
    n_total = allv.size
    k = len(arrs)
    grand = allv.mean()

    def ms(assign):
        """按分组标签计算组间/组内均方。"""
        ssb = 0.0
        ssw = 0.0
        for i, a in enumerate(arrs):
            vals = allv[assign == i]
            ssb += vals.size * (vals.mean() - grand) ** 2
            ssw += float(((vals - vals.mean()) ** 2).sum())
        return ssb / (k - 1), ssw / (n_total - k)

    assign = np.concatenate([[i] * a.size for i, a in enumerate(arrs)])
    msb, msw = ms(assign)
    f_obs = msb / msw if msw > 0 else float("inf")
    n0 = (n_total - float((n_i ** 2).sum()) / n_total) / (k - 1)
    var_b = max(0.0, (msb - msw) / n0)
    icc = var_b / (var_b + msw) if (var_b + msw) > 0 else 0.0

    hits = 0
    for _ in range(iters):
        # 打乱整组标签（保持各组样本量不变），看重抽样能否复现观测到的 F
        b, w = ms(rng.permutation(assign))
        if w > 0 and b / w >= f_obs:
            hits += 1
    return {
        "icc": icc,
        "msb": float(msb),
        "msw": float(msw),
        "f": float(f_obs),
        "p_perm": (hits + 1) / (iters + 1),
        "n0": float(n0),
        "pooled_within_sd": float(math.sqrt(msw)),
    }


def build_stats(points):
    """逐块、逐点与全局统计，全部写入一个 dict。"""
    import numpy as np

    by_block = {}
    for p in points:
        by_block.setdefault(p["block"], []).append(p)

    all_spans = [p["span"] for p in points]
    global_stats = stats(all_spans)
    gmean = global_stats["mean"]
    gu = float(sum(p["u"] for p in points) / len(points))

    blocks = {}
    for block, pts in sorted(by_block.items()):
        spans = [p["span"] for p in pts]
        s = stats(spans)
        s["half_mean"] = s["mean"] / 2
        s["u_mean"] = float(sum(p["u"] for p in pts) / len(pts))
        s["l_mean"] = float(sum(p["l"] for p in pts) / len(pts))
        s["dev_vs_global_pct"] = (s["mean"] - gmean) / gmean * 100
        # 块内最坏情况：半极差占本块均值的百分比（min–max 与 P5–P95 两种口径）
        s["half_range_pct"] = (s["max"] - s["min"]) / 2 / s["mean"] * 100
        s["half_p95_pct"] = (s["p95"] - s["p5"]) / 2 / s["mean"] * 100
        s["rel_range_pct"] = (s["max"] - s["min"]) / s["mean"] * 100
        s["rows"] = sorted({p["row"] for p in pts})
        s["cols"] = sorted({p["col"] for p in pts})
        blocks[block] = s

    # 逐点偏差 δ=(span-块均值)/块均值，以及半量程占本块无接触读数均值 U 的比例
    # （块级的最坏情况 ±值不在逐点上算，它只由每块的 max/min 决定，见 blocks 里的 half_range_pct）
    per_point = []
    for p in points:
        half = p["span"] / 2
        bmean = blocks[p["block"]]["mean"]
        dev_b = (p["span"] - bmean) / bmean * 100
        dev_g = (p["span"] - gmean) / gmean * 100
        u_ref = blocks[p["block"]]["u_mean"]
        per_point.append({
            "block": p["block"],
            "row": p["row"],
            "col": p["col"],
            "u": p["u"],
            "l": p["l"],
            "span": p["span"],
            "half": half,
            "pct_u_block": half / u_ref * 100,
            "pct_u_signed": math.copysign(half / u_ref * 100, dev_b),
            "dev_block_pct": dev_b,
            "dev_global_pct": dev_g,
        })

    groups = {b: [p["span"] for p in pts] for b, pts in sorted(by_block.items())}
    anova = icc_permutation(groups)

    block_means = [blocks[b]["mean"] for b in blocks]
    between = stats(block_means)
    # 块与块之间的最坏情况：块均值极差的一半占全皮肤均值的百分比
    between["half_range_pct"] = (between["max"] - between["min"]) / 2 / gmean * 100

    # 全皮肤整体（所有点当成一个集合）的最坏情况
    global_range = {
        "min": global_stats["min"],
        "max": global_stats["max"],
        "half_range_pct": (global_stats["max"] - global_stats["min"]) / 2 / gmean * 100,
        "half_p95_pct": (global_stats["p95"] - global_stats["p5"]) / 2 / gmean * 100,
        "rel_range_pct": (global_stats["max"] - global_stats["min"]) / gmean * 100,
    }
    worst_block = max(blocks, key=lambda b: blocks[b]["half_range_pct"])

    # 逐点相对本块均值的偏差分布：落在 ±5/±10/±15/±20% 内的点数占比
    devs = np.abs([pp["dev_block_pct"] for pp in per_point])
    within = {f"within_{t}pct": float((devs <= t).mean() * 100) for t in (5, 10, 15, 20, 25)}
    global_devs = np.abs([pp["dev_global_pct"] for pp in per_point])

    worst = sorted(per_point, key=lambda x: -abs(x["dev_block_pct"]))[:12]

    # 行/列结构：同一行号（或列号）在各块内的平均偏差，用来看是否成片偏高/偏低
    def profile(values):
        """偏差 δ 的简单描述：带符号，不算 CV（δ 可正可负，CV 无意义）。"""
        arr = np.asarray(values, dtype=float)
        return {"n": int(arr.size), "mean": float(arr.mean()),
                "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
                "min": float(arr.min()), "max": float(arr.max())}

    row_profile = {}
    col_profile = {}
    for pp in per_point:
        row_profile.setdefault(pp["row"], []).append(pp["dev_block_pct"])
        col_profile.setdefault(pp["col"], []).append(pp["dev_block_pct"])

    return {
        "global": global_stats,
        "global_u_mean": gu,
        "blocks": blocks,
        "per_point": per_point,
        "block_mean_spread": between,
        "global_range": global_range,
        "worst_block": {"block": worst_block,
                        "half_range_pct": blocks[worst_block]["half_range_pct"],
                        "half_p95_pct": blocks[worst_block]["half_p95_pct"],
                        "min": blocks[worst_block]["min"],
                        "max": blocks[worst_block]["max"],
                        "mean": blocks[worst_block]["mean"],
                        "n": blocks[worst_block]["n"]},
        "anova": anova,
        "row_profile": {k: profile(v) for k, v in sorted(row_profile.items())},
        "col_profile": {k: profile(v) for k, v in sorted(col_profile.items())},
        "within_block_dev_share_pct": within,
        "global_dev_abs_mean_pct": float(global_devs.mean()),
        "global_dev_p95_abs_pct": float(np.percentile(global_devs, 95)),
        "worst_points": [
            {"block": w["block"], "row": w["row"], "col": w["col"], "span": w["span"],
             "dev_block_pct": w["dev_block_pct"]} for w in worst
        ],
    }


def setup_qt():
    """离屏渲染 + 中文字体（必须显式加载字体文件，否则中文变方块）。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import pyqtgraph as pg
    from PySide6.QtGui import QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    # 离屏模式下 Qt 不去找系统字体目录，这里直接把微软雅黑注册进字体库
    font_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for name in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf"):
        cand = font_dir / name
        if cand.exists():
            QFontDatabase.addApplicationFont(str(cand))
    app.setFont(QFont("Microsoft YaHei", 9))
    pg.setConfigOptions(antialias=True, background="w", foreground="#333333")
    return pg, app


def save_png(pg, widget, path, width=1600, height=1000):
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QPixmap

    widget.resize(QSize(width, height))
    widget.grab().save(str(path))
    print(f"  写出 {path}")


def fig_block_means(pg, st, path):
    """图1：各块量程均值（误差棒=块内SD）与相对全局均值的偏差。"""
    import numpy as np

    x = np.array(sorted(st["blocks"]))
    means = np.array([st["blocks"][b]["mean"] for b in x])
    sds = np.array([st["blocks"][b]["sd"] for b in x])
    cvs = np.array([st["blocks"][b]["cv_pct"] for b in x])
    devs = np.array([st["blocks"][b]["dev_vs_global_pct"] for b in x])
    gmean = st["global"]["mean"]

    win = pg.GraphicsLayoutWidget()
    win.ci.setContentsMargins(10, 10, 10, 10)

    p1 = win.addPlot(row=0, col=0, title="各块皮肤量程均值（误差棒为块内标准差 SD）")
    p1.addItem(pg.BarGraphItem(x=x, height=means, width=0.6,
                               brush="#7fb3d5", pen=pg.mkPen("#2c3e50")))
    # 误差棒手动画：竖线 + 上下横帽，避免 ErrorBarItem 在离屏下越界
    for xi, m, sd in zip(x, means, sds):
        p1.plot([xi, xi], [m - sd, m + sd], pen=pg.mkPen("#2c3e50", width=1.5))
        for yy in (m - sd, m + sd):
            p1.plot([xi - 0.16, xi + 0.16], [yy, yy], pen=pg.mkPen("#2c3e50", width=1.5))
    p1.addItem(pg.InfiniteLine(pos=gmean, angle=0,
                               pen=pg.mkPen("#c0392b", width=1.5, style=pg.QtCore.Qt.DashLine)))
    glab = pg.TextItem(f"全局均值 {gmean:.1f}", color="#c0392b", anchor=(1, 1))
    glab.setPos(x.max() + 0.55, gmean - 10)
    p1.addItem(glab)
    p1.setLabel("bottom", "皮肤块编号")
    p1.setLabel("left", "量程均值 span（LSB）")
    p1.setXRange(0.4, x.max() + 0.6)
    p1.setYRange(0, max(means + sds) * 1.2)
    for xi, m, sd, cv in zip(x, means, sds, cvs):
        t = pg.TextItem(f"{m:.0f}\nCV {cv:.1f}%", color="#2c3e50", anchor=(0.5, 0))
        t.setPos(xi, m + sd + 12)
        p1.addItem(t)
    p1.showGrid(y=True, alpha=0.25)

    p2 = win.addPlot(row=0, col=1, title="各块均值相对全局均值的偏差")
    colors = ["#c0392b" if d > 0 else "#2471a3" for d in devs]
    p2.addItem(pg.BarGraphItem(x=x, height=devs, width=0.6,
                               brushes=colors, pen=pg.mkPen("#2c3e50")))
    p2.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen("#555555", width=1)))
    p2.setLabel("bottom", "皮肤块编号")
    p2.setLabel("left", "偏差 (%)")
    p2.setXRange(0.4, x.max() + 0.6)
    span = max(abs(devs).max(), 1.0) * 1.22
    p2.setYRange(-span, span)
    for xi, d in zip(x, devs):
        txt = "0.0%" if abs(d) < 0.05 else f"{d:+.1f}%"
        # 标签放在柱体端点外侧，避开柱内文字遮挡
        t = pg.TextItem(txt, color="#333333", anchor=(0.5, 0 if d > 0 else 1))
        t.setPos(xi, d + (span * 0.12 if d > 0 else -span * 0.12))
        p2.addItem(t)
    p2.showGrid(y=True, alpha=0.25)

    save_png(pg, win, path, 1700, 780)


def fig_bias_heatmap(pg, st, shapes, path):
    """图2：按布局形状绘制逐点相对本块均值的偏差 δ 热力图。"""
    import numpy as np
    from PySide6.QtGui import QBrush
    from PySide6.QtWidgets import QGraphicsRectItem

    cmap = pg.ColorMap([0.0, 0.5, 1.0],
                       [(36, 113, 163), (255, 255, 255), (192, 57, 43)])
    # 色标上下限取逐点偏差绝对值的 97% 分位并取整到 5%，避免单点极值把色阶拉平
    absd = np.abs([p["dev_block_pct"] for p in st["per_point"]])
    vmax = max(10.0, math.ceil(float(np.percentile(absd, 97)) / 5) * 5)

    by_block = {}
    for p in st["per_point"]:
        by_block.setdefault(p["block"], {})[(p["row"], p["col"])] = p

    win = pg.GraphicsLayoutWidget()
    win.ci.setContentsMargins(8, 8, 8, 8)
    blocks = sorted(by_block)
    for idx, block in enumerate(blocks):
        r, c = divmod(idx, 5)
        rows = max(k[0] for k in by_block[block])
        cols = max(k[1] for k in by_block[block])
        if block in shapes:
            rows = max(rows, shapes[block][0])
            cols = max(cols, shapes[block][1])
        plot = win.addPlot(row=r, col=c,
                           title=f"块 {block} 均值 {st['blocks'][block]['mean']:.0f}")
        plot.setAspectLocked(True)
        plot.invertY(False)
        plot.showAxes(False)
        plot.setXRange(0, cols, padding=0)
        plot.setYRange(-rows, 0, padding=0)
        for (row, col), p in sorted(by_block[block].items()):
            v = p["dev_block_pct"]
            frac = (v + vmax) / (2 * vmax)
            color = cmap.map(min(max(frac, 0.0), 1.0), "qcolor")
            rect = QGraphicsRectItem(col - 1, -row, 1, 1)
            rect.setBrush(QBrush(color))
            rect.setPen(pg.mkPen("#ffffff", width=1.2))
            plot.addItem(rect)
            lum = 0.299 * color.red() + 0.587 * color.green() + 0.114 * color.blue()
            txt = "0" if abs(v) < 0.5 else f"{v:+.0f}"
            lab = pg.TextItem(txt, color="#ffffff" if lum < 140 else "#222222",
                              anchor=(0.5, 0.5))
            lab.setPos(col - 0.5, -row + 0.5)
            plot.addItem(lab)

    # 手工色标：避免依赖 ImageItem 的 ColorBar
    cb = win.addPlot(row=2, col=0, colspan=5)
    cb.setFixedHeight(70)
    cb.showAxes(False)
    n = 60
    for i in range(n):
        frac = i / (n - 1)
        rect = QGraphicsRectItem(i, 0, 1, 1)
        rect.setBrush(QBrush(cmap.map(frac, "qcolor")))
        rect.setPen(pg.mkPen(None))
        cb.addItem(rect)
    cb.setXRange(0, n, padding=0)
    cb.setYRange(0, 1, padding=0)
    for frac in np.linspace(0, 1, 5):
        val = -vmax + frac * 2 * vmax
        t = pg.TextItem(f"{val:+.0f}%", color="#333333", anchor=(0.5, 0))
        t.setPos(min(max(frac * (n - 1), n * 0.05), n * 0.95), 1.05)
        cb.addItem(t)
    cb.setTitle("色标：逐点相对本块均值的偏差 δ=(span−均值)/均值（负=量程偏低，正=量程偏高）")

    save_png(pg, win, path, 1900, 1100)


def fig_block_distribution(pg, st, path):
    """图3：各块点级偏差 δ 散点（相对本块均值），横线为块中位数。"""
    import numpy as np

    rng = np.random.default_rng(7)
    win = pg.GraphicsLayoutWidget()
    plot = win.addPlot(title="各块皮肤逐点量程偏差 δ 分布（相对本块均值，抖动散点）")
    blocks = sorted(st["blocks"])
    for i, block in enumerate(blocks, start=1):
        pts = [p for p in st["per_point"] if p["block"] == block]
        xs = i + rng.uniform(-0.28, 0.28, len(pts))
        ys = [p["dev_block_pct"] for p in pts]
        plot.addItem(pg.ScatterPlotItem(x=xs, y=ys, size=7, brush="#2e86c1",
                                        pen=pg.mkPen("#1b4f72")))
        med = float(np.median(ys))
        plot.addItem(pg.ScatterPlotItem(x=[i], y=[med], size=15, symbol="d",
                                        brush="#f39c12", pen=pg.mkPen("#7e5109")))
        plot.plot([i - 0.42, i + 0.42], [med, med], pen=pg.mkPen("#7e5109", width=2))
    plot.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen("#c0392b", width=1)))
    for lim in (-10, 10):
        plot.addItem(pg.InfiniteLine(pos=lim, angle=0,
                                     pen=pg.mkPen("#aaaaaa", width=1, style=pg.QtCore.Qt.DotLine)))
    plot.setLabel("bottom", "皮肤块编号")
    plot.setLabel("left", "偏差 (%)")
    plot.setXRange(0.4, len(blocks) + 0.6)
    plot.showGrid(y=True, alpha=0.25)

    save_png(pg, win, path, 1500, 800)


def fig_global_hist(pg, st, path):
    """图4：全局 ±值分布（直方图）与累积分布。"""
    import numpy as np

    vals = np.array([p["dev_block_pct"] for p in st["per_point"]])
    lo, hi = float(vals.min()), float(vals.max())
    bins = np.linspace(math.floor(lo / 5) * 5, math.ceil(hi / 5) * 5, 25)
    counts, edges = np.histogram(vals, bins=bins)

    win = pg.GraphicsLayoutWidget()
    p1 = win.addPlot(row=0, col=0, title="逐点量程偏差 δ（相对本块均值）直方图")
    p1.addItem(pg.BarGraphItem(x=(edges[:-1] + edges[1:]) / 2, height=counts,
                               width=(edges[1] - edges[0]) * 0.92,
                               brush="#85c1e9", pen=pg.mkPen("#1b4f72")))
    p1.addItem(pg.InfiniteLine(pos=vals.mean(), angle=90,
                               pen=pg.mkPen("#c0392b", width=1.5, style=pg.QtCore.Qt.DashLine)))
    mlabel = pg.TextItem(f"均值 {vals.mean():+.1f}%", color="#c0392b", anchor=(0, 0))
    mlabel.setPos(vals.mean() + 1, counts.max() * 0.55)
    p1.addItem(mlabel)
    p1.setLabel("bottom", "偏差 (%)")
    p1.setLabel("left", "点数")
    p1.showGrid(y=True, alpha=0.25)

    p2 = win.addPlot(row=0, col=1, title="逐点偏差绝对值累积分布")
    ordered = np.sort(np.abs(vals))
    cum = np.arange(1, ordered.size + 1) / ordered.size * 100
    p2.plot(ordered, cum, pen=pg.mkPen("#2e86c1", width=2))
    for t in (5, 10, 15, 20, 25):
        share = float((np.abs(vals) <= t).mean() * 100)
        p2.addItem(pg.ScatterPlotItem(x=[t], y=[share], size=8, brush="#f39c12",
                                      pen=pg.mkPen("#7e5109")))
        lab = pg.TextItem(f"{t}%: {share:.0f}%", color="#7e5109", anchor=(0.05, 1))
        lab.setPos(t, share)
        p2.addItem(lab)
    p2.setLabel("bottom", "绝对值阈值 |δ| (%)")
    p2.setLabel("left", "覆盖点数占比 (%)")
    p2.setYRange(0, 105)
    p2.showGrid(y=True, alpha=0.25)

    save_png(pg, win, path, 1700, 720)


def fig_block_range(pg, st, path):
    """图5：每块量程的半极差占比（最坏情况）与 P5–P95 稳健版，附全皮肤参考线。"""
    import numpy as np

    blocks = sorted(st["blocks"])
    full = np.array([st["blocks"][b]["half_range_pct"] for b in blocks])
    robust = np.array([st["blocks"][b]["half_p95_pct"] for b in blocks])
    x = np.arange(1, len(blocks) + 1)

    win = pg.GraphicsLayoutWidget()
    plot = win.addPlot(title="每块皮肤量程的半相对极差 ±(max−min)/2÷块均值（最坏情况）")
    plot.addItem(pg.BarGraphItem(x=x - 0.19, height=full, width=0.36,
                                 brush="#e59866", pen=pg.mkPen("#7e5109"),
                                 name="min–max 口径"))
    plot.addItem(pg.BarGraphItem(x=x + 0.19, height=robust, width=0.36,
                                 brush="#7fb3d5", pen=pg.mkPen("#1b4f72"),
                                 name="P5–P95 稳健口径"))

    gr = st["global_range"]
    plot.addItem(pg.InfiniteLine(pos=gr["half_range_pct"], angle=0,
                                 pen=pg.mkPen("#c0392b", width=1.5, style=pg.QtCore.Qt.DashLine)))
    plot.addItem(pg.InfiniteLine(pos=gr["half_p95_pct"], angle=0,
                                 pen=pg.mkPen("#2471a3", width=1.5, style=pg.QtCore.Qt.DotLine)))
    top = gr["half_range_pct"]
    # 参考线含义写进图注，图上只留线，避免与柱顶数值重叠

    # 数值标在柱内底部，避开横贯的参考线
    for xi, v in zip(x, full):
        t = pg.TextItem(f"{v:.1f}%", color="#4a2c07", anchor=(0.5, 0))
        t.setPos(xi - 0.19, top * 0.015)
        plot.addItem(t)
    for xi, v in zip(x, robust):
        t = pg.TextItem(f"{v:.1f}%", color="#0d2f45", anchor=(0.5, 0))
        t.setPos(xi + 0.19, top * 0.015)
        plot.addItem(t)

    plot.setLabel("bottom", "皮肤块编号")
    plot.setLabel("left", "半相对极差 ±(%)，越小越整齐")
    plot.setXRange(0.55, len(blocks) + 0.45)
    plot.setYRange(0, top * 1.15)
    plot.showGrid(y=True, alpha=0.25)

    legend = pg.LegendItem(offset=(-10, 8), horSpacing=18, verSpacing=4)
    legend.setParentItem(plot.graphicsItem())
    legend.addItem(pg.BarGraphItem(x=[0], height=[0], width=0.01, brush="#e59866",
                                   pen=pg.mkPen("#7e5109")), "min–max 口径（含极端点）")
    legend.addItem(pg.BarGraphItem(x=[0], height=[0], width=0.01, brush="#7fb3d5",
                                   pen=pg.mkPen("#1b4f72")), "P5–P95 稳健口径")
    legend.setPos(len(blocks) - 1.9, top * 0.9)

    save_png(pg, win, path, 1700, 780)


def write_csvs(st, out_dir):
    """导出逐块、逐点明细。"""
    with (out_dir / "per_block.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block_id", "n_points", "mean_span", "sd", "cv_pct", "median",
                    "min", "max", "range", "p5", "p95", "half_mean",
                    "u_mean", "l_mean", "dev_vs_global_pct",
                    "half_range_pct", "half_p95_pct", "rel_range_pct"])
        for b, s in sorted(st["blocks"].items()):
            w.writerow([b, s["n"], f"{s['mean']:.2f}", f"{s['sd']:.2f}", f"{s['cv_pct']:.2f}",
                        f"{s['median']:.2f}", f"{s['min']:.0f}", f"{s['max']:.0f}",
                        f"{s['range']:.0f}", f"{s['p5']:.1f}", f"{s['p95']:.1f}",
                        f"{s['half_mean']:.2f}", f"{s['u_mean']:.1f}", f"{s['l_mean']:.1f}",
                        f"{s['dev_vs_global_pct']:+.2f}", f"{s['half_range_pct']:.2f}",
                        f"{s['half_p95_pct']:.2f}", f"{s['rel_range_pct']:.2f}"])
    with (out_dir / "per_point.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block_id", "row", "col", "no_contact_max", "press_min", "span",
                    "half_span", "pct_u_block", "pct_u_signed",
                    "dev_block_pct", "dev_global_pct"])
        for p in st["per_point"]:
            w.writerow([p["block"], p["row"], p["col"], f"{p['u']:.0f}", f"{p['l']:.0f}",
                        f"{p['span']:.0f}", f"{p['half']:.1f}", f"{p['pct_u_block']:.2f}",
                        f"{p['pct_u_signed']:+.2f}", f"{p['dev_block_pct']:+.2f}",
                        f"{p['dev_global_pct']:+.2f}"])


def main():
    parser = argparse.ArgumentParser(description="量程导出文件一致性评测")
    parser.add_argument("csv", nargs="?", help="range_*.csv 路径")
    parser.add_argument("--out-dir", help="输出目录")
    parser.add_argument("--layout", default=str(DEFAULT_LAYOUT), help="布局配置 JSON")
    parser.add_argument("--no-figures", action="store_true", help="只算指标不出图")
    args = parser.parse_args()

    data_path = (Path(args.csv) if args.csv else latest_csv(OUTPUT_DIR)).resolve()
    meta_path = data_path.with_suffix(".json")
    out_dir = Path(args.out_dir) if args.out_dir else \
        PROJECT_ROOT / "artifacts" / f"range-eval-{data_path.stem.split('_', 1)[1]}"
    out_dir.mkdir(parents=True, exist_ok=True)

    points = load_points(data_path)
    shapes = load_layout(Path(args.layout))
    st = build_stats(points)

    sid = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    summary = {
        "source_csv": str(data_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "layout_id": sid.get("layout_id"),
        "subject_id": sid.get("subject_id"),
        "session_id": sid.get("session_id"),
        "exported_at": sid.get("generated_at"),
        "n_points": len(points),
        "n_blocks": len(st["blocks"]),
        "status_counts": {s: sum(1 for p in points if p["status"] == s)
                          for s in {p["status"] for p in points}},
        "global": st["global"],
        "global_u_mean": st["global_u_mean"],
        "blocks": {str(k): v for k, v in st["blocks"].items()},
        "block_mean_spread": st["block_mean_spread"],
        "global_range": st["global_range"],
        "worst_block": st["worst_block"],
        "anova": st["anova"],
        "row_profile": {str(k): v for k, v in st["row_profile"].items()},
        "col_profile": {str(k): v for k, v in st["col_profile"].items()},
        "within_block_dev_share_pct": st["within_block_dev_share_pct"],
        "global_dev_abs_mean_pct": st["global_dev_abs_mean_pct"],
        "global_dev_p95_abs_pct": st["global_dev_p95_abs_pct"],
        "worst_points": st["worst_points"],
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csvs(st, out_dir)
    print(f"数据：{data_path}（{len(points)} 点 / {len(st['blocks'])} 块）")
    print(f"全局均值 {st['global']['mean']:.2f} LSB，CV {st['global']['cv_pct']:.2f}%")

    if not args.no_figures:
        pg, _app = setup_qt()
        fig_block_means(pg, st, out_dir / "fig1_block_means.png")
        fig_bias_heatmap(pg, st, shapes, out_dir / "fig2_bias_heatmap.png")
        fig_block_distribution(pg, st, out_dir / "fig3_block_distribution.png")
        fig_global_hist(pg, st, out_dir / "fig4_global_hist.png")
        fig_block_range(pg, st, out_dir / "fig5_block_range.png")

    print(f"输出目录：{out_dir}")


if __name__ == "__main__":
    ensure_deps()
    main()
