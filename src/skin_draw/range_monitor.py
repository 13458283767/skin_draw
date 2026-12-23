"""传感器量程记录：无接触最大值、全压最小值、量程。

只在内存中做 running max/min 与整数计数，不做任何磁盘 I/O；统计始终使用原始 ADC，
与 M3 滤波、归一化方式无关。每个有效点初始为 None（未知），
只有真正观测到无接触/触碰帧后才写入数值，绝不用 0 代替“未知”。

除历史极值外，这里还维护三类“可信度”状态，用来区分“这个点量程小”和
“这个点没压到底”——后者是单次极值估计最大的误差来源：

- **按压事件**：Δ 上穿 onset 记一次，能把“压了几次”和“压了多少帧”分开；
- **平台**：连续若干帧 Δ 变化小于容差，说明压稳了；峰值持续太短则是擦过；
- **轮次**：一轮 = 一次完整的“静息 → 按压 → 松开”，每点保留最近 ``rounds`` 轮，
  量程取各轮中位数，重复性用极差/变异系数衡量。

所有数组都是标量级（每点每轮两个 float），不缓存历史帧，开销仍与点数成正比。
"""

from dataclasses import dataclass
import math

import numpy as np


STATUS_UNKNOWN = "unknown"
STATUS_OBSERVING = "observing"
STATUS_OK = "ok"
STATUS_NEVER_PRESSED = "never_pressed"
STATUS_SATURATED = "saturated"
STATUS_INVALID = "invalid"
STATUS_GLANCING = "glancing"

# 重置撤销要整体保存的数组；新增状态字段时同步加进来，否则撤销会漏恢复。
_SAVED_ARRAYS = ("valid", "u", "l", "baseline", "rest", "press", "confirmed", "imported",
                 "ru", "rl", "round_count", "cur_u", "cur_l", "cur_rest", "cur_press",
                 "events", "round_peak", "round_hold", "round_plateau_run", "round_plateau",
                 "peak_delta", "contact_prev")


@dataclass(frozen=True)
class RangeCell:
    """一个传感器单元的量程记录；行列使用硬件原始坐标（从 1 开始）。"""

    block_id: int
    row: int
    col: int
    no_contact_max: float | None = None
    press_min: float | None = None
    span: float | None = None
    rest_frames: int = 0
    press_frames: int = 0
    status: str = STATUS_UNKNOWN
    source: str = "observed"      # observed / confirmed / imported
    locked: bool = False          # 该块已锁定，后续帧不再改变量程
    # ---- 可信度字段：只能追加在 locked 之后，保持旧的位置参数兼容 ----
    baseline: float | None = None       # 该点固定的无接触基线
    peak_delta: float | None = None     # 观测到的最大 Δ（覆盖度判据）
    peak_hold_frames: int = 0           # 峰值附近的累计停留帧数（擦过判据）
    press_events: int = 0               # Δ 上穿 onset 的次数
    plateau_frames: int = 0             # 最长连续平台帧数
    rounds: int = 0                     # 已记录的完整轮次（最多 rounds 上限）
    span_median: float | None = None    # 多轮量程中位数
    span_range: float | None = None     # 多轮极差（≥2 轮才有）
    span_cv_pct: float | None = None    # 多轮变异系数（≥2 轮才有）
    coverage: float | None = None       # 相对块内中位峰值的覆盖度
    flags: str = ""                     # 复核标记，'|' 分隔：glancing|edge|...


@dataclass(frozen=True)
class RangeSnapshot:
    """不可变快照，供界面和导出使用。"""

    cells: tuple[RangeCell, ...]
    revision: int
    confirmed: bool
    undo: str | None = None      # 最近一次可撤销的重置描述；None 表示没有
    quality: dict | None = None  # 生成这批数据所用的判据，随报告落盘便于复算


class _BlockState:
    def __init__(self, rows: int, cols: int, valid: np.ndarray, rounds: int):
        self.rows, self.cols = rows, cols
        self.valid = valid
        self.u = np.full((rows, cols), np.nan, dtype=float)
        self.l = np.full((rows, cols), np.nan, dtype=float)
        self.baseline = np.full((rows, cols), np.nan, dtype=float)
        self.rest = np.zeros((rows, cols), dtype=np.int32)
        self.press = np.zeros((rows, cols), dtype=np.int32)
        self.confirmed = np.zeros((rows, cols), dtype=bool)
        # 旧表回填的点单独标记，避免和本次实测、确认测试混淆。
        self.imported = np.zeros((rows, cols), dtype=bool)
        # 整块锁定：采集完成后锁死，防止误触改变量程。
        self.locked = False
        # ---- 多轮：每点最近 rounds 轮的 U/L，cur_* 是当前轮累积 ----
        self.rounds = rounds
        self.ru = np.full((rows, cols, rounds), np.nan, dtype=float)
        self.rl = np.full((rows, cols, rounds), np.nan, dtype=float)
        self.round_count = np.zeros((rows, cols), dtype=np.int32)
        self.cur_u = np.full((rows, cols), np.nan, dtype=float)
        self.cur_l = np.full((rows, cols), np.nan, dtype=float)
        self.cur_rest = np.zeros((rows, cols), dtype=np.int32)
        self.cur_press = np.zeros((rows, cols), dtype=np.int32)
        self.round_open = False
        self.round_frames = 0
        self.round_idle = 0
        # ---- 可信度：事件与峰值停留（每轮重新开始） ----
        self.events = np.zeros((rows, cols), dtype=np.int32)
        self.round_peak = np.full((rows, cols), np.nan, dtype=float)     # 本轮峰值 Δ
        self.round_hold = np.zeros((rows, cols), dtype=np.int32)         # 本轮累计近峰帧数
        self.round_plateau_run = np.zeros((rows, cols), dtype=np.int32)  # 当前连续近峰帧数
        self.round_plateau = np.zeros((rows, cols), dtype=np.int32)      # 本轮最长连续近峰帧数
        self.peak_delta = np.full((rows, cols), np.nan, dtype=float)     # 整批最大 Δ（覆盖度）
        self.contact_prev = np.zeros((rows, cols), dtype=bool)


class RangeMonitor:
    """逐点 running max/min 量程记录器。

    - 无接触帧（Δ < onset）只更新最大值；
    - 触碰帧（Δ ≥ onset）只更新最小值；
    - 两侧都有值后才计算量程；
    - 一轮完整按压结束后把本轮 U/L 存进轮次表，量程取多轮中位数；
    - 只保存标量状态，不缓存历史帧，开销与点数成正比。
    """

    def __init__(self, onset_counts: float = 20., min_contact_frames: int = 3,
                 saturation_floor: float = 5., *, rounds: int = 3,
                 round_gap_frames: int = 30, round_max_frames: int = 600,
                 hold_tol_counts: float = 10., hold_ratio: float = .15,
                 plateau_frames: int = 12, glancing_frames: int = 0,
                 coverage_ratio: float = .6, repeat_cv_pct: float = 5.):
        if onset_counts <= 0 or min_contact_frames < 1 or saturation_floor < 0:
            raise ValueError("量程参数无效")
        if rounds < 1 or round_gap_frames < 1 or round_max_frames < 1:
            raise ValueError("量程轮次参数无效")
        if hold_tol_counts < 0 or not 0 <= hold_ratio < 1:
            raise ValueError("量程停留参数无效")
        if plateau_frames < 1 or glancing_frames < 0:
            raise ValueError("量程平台参数无效")
        self.onset_counts = float(onset_counts)
        self.min_contact_frames = int(min_contact_frames)
        self.saturation_floor = float(saturation_floor)
        self.rounds = int(rounds)
        self.round_gap_frames = int(round_gap_frames)
        self.round_max_frames = int(round_max_frames)
        self.hold_tol = float(hold_tol_counts)
        self.hold_ratio = float(hold_ratio)
        self.plateau_frames = int(plateau_frames)
        # 0 表示关闭“擦过”判定：默认关闭可以保证历史单测与离线复算口径不变。
        self.glancing_frames = int(glancing_frames)
        self.coverage_ratio = float(coverage_ratio)
        self.repeat_cv_pct = float(repeat_cv_pct)
        self._blocks: dict[int, _BlockState] = {}
        self._revision = 0
        self._confirmed = False
        # 只保留一步撤销：记录上一次“重置量程”前的块状态。
        self._undo: dict | None = None

    @classmethod
    def from_quality(cls, quality):
        """按 ``RangeQuality`` 构造；判据同时进快照，随报告一起落盘。"""
        monitor = cls(quality.onset_counts, quality.min_contact_frames,
                      quality.saturation_floor, rounds=quality.rounds,
                      round_gap_frames=quality.round_gap_frames,
                      round_max_frames=quality.round_max_frames,
                      hold_tol_counts=quality.hold_tol_counts,
                      hold_ratio=quality.hold_ratio,
                      plateau_frames=quality.plateau_frames,
                      glancing_frames=quality.glancing_frames,
                      coverage_ratio=quality.coverage_ratio,
                      repeat_cv_pct=quality.repeat_cv_pct)
        monitor.quality = {
            "onset_counts": quality.onset_counts,
            "min_contact_frames": quality.min_contact_frames,
            "saturation_floor": quality.saturation_floor,
            "rounds": quality.rounds,
            "round_gap_frames": quality.round_gap_frames,
            "round_max_frames": quality.round_max_frames,
            "hold_tol_counts": quality.hold_tol_counts,
            "hold_ratio": quality.hold_ratio,
            "plateau_frames": quality.plateau_frames,
            "glancing_frames": quality.glancing_frames,
            "coverage_ratio": quality.coverage_ratio,
            "repeat_cv_pct": quality.repeat_cv_pct,
        }
        return monitor

    # ------------------------------------------------------------------ 配置
    def configure(self, block_id: int, shape, valid_mask):
        """按块建立/重建表格；尺寸或掩码变化时清空该块记录。"""
        rows, cols = int(shape[0]), int(shape[1])
        valid = np.array(valid_mask, dtype=bool, copy=True)
        if valid.shape != (rows, cols):
            raise ValueError("有效点位尺寸与数据不一致")
        current = self._blocks.get(block_id)
        if current is not None and current.rows == rows and current.cols == cols \
                and current.rounds == self.rounds and np.array_equal(current.valid, valid):
            return
        self._blocks[block_id] = _BlockState(rows, cols, valid, self.rounds)
        self._revision += 1

    # ------------------------------------------------------------------ 更新
    def observe(self, block_id: int, raw, baseline):
        """记录一帧原始 ADC；调用方需保证基线已固定且形状一致。"""
        block = self._blocks.get(block_id)
        if block is None or block.locked:
            return
        raw = np.asarray(raw, dtype=float)
        baseline = np.asarray(baseline, dtype=float)
        if raw.shape != (block.rows, block.cols) or baseline.shape != raw.shape:
            return
        valid = block.valid & np.isfinite(raw) & np.isfinite(baseline)
        if not valid.any():
            return
        # 保留最新基线，重置点时用无接触参考重新填最大值的起点。
        block.baseline = np.array(baseline, dtype=float, copy=True)
        delta = baseline - raw
        contact = valid & (delta >= self.onset_counts)
        rest = valid & (delta < self.onset_counts)
        # np.fmax/fmin 对 NaN 的处理正好是“用观测值填充未知”，不会把 None 当 0。
        np.fmax(block.u, raw, out=block.u, where=rest)
        np.fmin(block.l, raw, out=block.l, where=contact)
        block.rest += rest
        block.press += contact
        if self._confirmed:
            block.confirmed |= valid
        self._observe_rounds(block, raw, contact, rest)
        self._observe_peak(block, delta, contact)
        self._revision += 1

    def _observe_peak(self, block: _BlockState, delta, contact):
        """峰值附近的停留帧数：只看 Δ 还在不在峰值附近，不看相邻帧是否静止。

        早期版本用“相邻帧差 < 2 LSB”算稳定，但皮肤静止噪声就有几 LSB，手一抖计数
        就归零，压到底也会被判成擦过。这里改成两个量：

        - **容差窗**：`tol = max(hold_tol, hold_ratio × 本轮峰值)`，Δ 掉出窗才算离开峰；
        - **加压死区**：`deadband = tol × 0.2`，只有 Δ 比本轮峰值高出死区才算“还在加压”。

        死区是必需的：没有它，爬坡的每一帧都会被当成“新峰值”而误计入停留；反过来若按
        “新峰不计入”一刀切，压到底后的微小加力又会被当成没停住。死区把两者分开了。
        """
        # 按压事件：Δ 上穿 onset 的次数（边沿计数，与停留时长无关）。
        block.events += contact & ~block.contact_prev
        block.contact_prev = contact
        known = np.isfinite(block.round_peak)
        safe_peak = np.where(known, block.round_peak, 0.)
        tolerance = np.maximum(self.hold_tol, self.hold_ratio * safe_peak)
        deadband = np.maximum(2., tolerance * .2)
        # 明显更高才算“还在加压”：首帧没有已知峰值，同样不算停留。
        rising = contact & (~known | (delta > safe_peak + deadband))
        peak = np.where(rising, delta, block.round_peak)
        block.round_peak = peak
        near = contact & ~rising & (delta >= np.where(np.isfinite(peak), peak, 0.) - tolerance)
        # 累计帧不因短暂超出容差而清零，只有真正离开才停止累加。
        block.round_hold = np.where(near, block.round_hold + 1, block.round_hold)
        block.round_plateau_run = np.where(near, block.round_plateau_run + 1, 0)
        np.maximum(block.round_plateau, block.round_plateau_run, out=block.round_plateau)
        # 整批最大 Δ 只给覆盖度用，不参与擦过判定。
        np.fmax(block.peak_delta, delta, out=block.peak_delta, where=contact)

    def _observe_rounds(self, block: _BlockState, raw, contact, rest):
        """按块级“全静息”切分轮次；块内任一点仍被压着都不算结束。"""
        active = bool(contact.any())
        if not block.round_open and not active:
            return
        if not block.round_open:
            # 新一轮从第一帧接触开始，先清空本轮累积再计入本帧。
            block.round_open = True
            block.round_frames = 0
            block.round_idle = 0
            block.cur_u.fill(np.nan)
            block.cur_l.fill(np.nan)
            block.cur_rest.fill(0)
            block.cur_press.fill(0)
            # 峰值停留也是按轮统计的：上一轮压得好，不能给这一轮洗白。
            block.round_peak.fill(np.nan)
            block.round_hold.fill(0)
            block.round_plateau_run.fill(0)
            block.round_plateau.fill(0)
        block.round_frames += 1
        np.fmax(block.cur_u, raw, out=block.cur_u, where=rest)
        np.fmin(block.cur_l, raw, out=block.cur_l, where=contact)
        block.cur_rest += rest
        block.cur_press += contact
        block.round_idle = 0 if active else block.round_idle + 1
        if block.round_idle >= self.round_gap_frames \
                or block.round_frames >= self.round_max_frames:
            self._commit_round(block)

    def _commit_round(self, block: _BlockState):
        """把本轮 U/L 存进轮次环形表；静息帧或按压帧不足的点不参与。"""
        block.round_open = False
        block.round_frames = 0
        block.round_idle = 0
        done = block.valid & np.isfinite(block.cur_u) & np.isfinite(block.cur_l) \
            & (block.cur_press >= self.min_contact_frames) & (block.cur_rest > 0) \
            & (block.cur_l <= block.cur_u)
        if not done.any():
            return
        # 只遍历本轮真正压到的点，且每轮一次，不在帧路径上做 Python 循环。
        for row, col in np.argwhere(done):
            slot = int(block.round_count[row, col]) % self.rounds
            block.ru[row, col, slot] = block.cur_u[row, col]
            block.rl[row, col, slot] = block.cur_l[row, col]
            block.round_count[row, col] += 1

    def set_confirmed(self, enabled: bool):
        """进入/退出量程测试模式；测试期间更新的点会标记为 confirmed。"""
        self._confirmed = bool(enabled)
        self._revision += 1

    @property
    def confirmed(self) -> bool:
        return self._confirmed

    # ------------------------------------------------------------------ 读取
    def _status(self, u: float, l: float, rest: int, press: int, glancing: bool) -> str:
        if rest == 0 and press == 0:
            # 重置后从基线重新给一个参考最大值，避免界面一直空白。
            return STATUS_OBSERVING if np.isfinite(u) else STATUS_UNKNOWN
        if press == 0:
            return STATUS_NEVER_PRESSED
        if not np.isfinite(u) or not np.isfinite(l) or press < self.min_contact_frames:
            return STATUS_OBSERVING
        if l > u:
            return STATUS_INVALID
        # 擦过是“有接触但没压住”，比“观测中”更具体，也比“正常”更安全。
        if glancing:
            return STATUS_GLANCING
        if l <= self.saturation_floor:
            return STATUS_SATURATED
        return STATUS_OK

    def _round_stats(self, block: _BlockState, row: int, col: int):
        """返回 (轮数, 中位量程, 极差, 变异系数)；轮数不足时后三项为 None。"""
        count = int(block.round_count[row, col])
        used = min(count, self.rounds)
        if used <= 0:
            return 0, None, None, None
        spans = block.ru[row, col, :used] - block.rl[row, col, :used]
        spans = spans[np.isfinite(spans)]
        if spans.size == 0:
            return 0, None, None, None
        median = float(np.median(spans))
        if spans.size < 2:
            return int(spans.size), median, None, None
        mean = float(spans.mean())
        spread = float(spans.max() - spans.min())
        cv = float(spans.std(ddof=1) / mean * 100.) if mean > 0 else None
        return int(spans.size), median, spread, cv

    def _best_span(self, block: _BlockState, row: int, col: int) -> float | None:
        """单点量程优先用多轮中位数，没有轮次时退回历史极值。"""
        _, median, _, _ = self._round_stats(block, row, col)
        if median is not None:
            return median
        u, l = block.u[row, col], block.l[row, col]
        if np.isfinite(u) and np.isfinite(l) and l <= u:
            return float(u - l)
        return None

    def _flags(self, block: _BlockState, row: int, col: int, press: int,
               glancing: bool, coverage: float | None, cv: float | None) -> str:
        flags = []
        imported = bool(block.imported[row, col])
        # 旧表回填的点没经过本轮观测，平台/擦过/覆盖度对它都不适用。
        if not imported:
            if glancing:
                flags.append("glancing")
            if press > 0 and int(block.round_hold[row, col]) < self.plateau_frames:
                flags.append("no_plateau")
            if coverage is not None and coverage < self.coverage_ratio:
                flags.append("under_pressed")
            if cv is not None and cv > self.repeat_cv_pct:
                flags.append("repeat_suspect")
        if row in (0, block.rows - 1) or col in (0, block.cols - 1):
            flags.append("edge")
        return "|".join(flags)

    def snapshot(self) -> RangeSnapshot:
        cells = []
        for block_id in sorted(self._blocks):
            block = self._blocks[block_id]
            # 覆盖度以块内中位峰值为基准：整块都没压满时不会互相“抵消”成正常。
            peaks = block.peak_delta[block.valid]
            peaks = peaks[np.isfinite(peaks)]
            reference = float(np.median(peaks)) if peaks.size else None
            for raw_row, raw_col in np.argwhere(block.valid):
                row, col = int(raw_row), int(raw_col)
                u = float(block.u[row, col])
                l = float(block.l[row, col])
                rest = int(block.rest[row, col])
                press = int(block.press[row, col])
                known_u = u if np.isfinite(u) else None
                known_l = l if np.isfinite(l) else None
                span = (u - l) if known_u is not None and known_l is not None else None
                baseline = float(block.baseline[row, col])
                peak = float(block.peak_delta[row, col])
                peak_hold = int(block.round_hold[row, col])
                plateau = int(block.round_plateau[row, col])
                rounds, median, spread, cv = self._round_stats(block, row, col)
                coverage = None
                if reference and np.isfinite(peak) and reference > 0:
                    coverage = float(peak / reference)
                glancing = (self.glancing_frames > 0 and press > 0
                            and not block.imported[row, col]
                            and peak_hold < self.glancing_frames)
                cells.append(RangeCell(
                    block_id=block_id,
                    row=row + 1,
                    col=col + 1,
                    no_contact_max=known_u,
                    press_min=known_l,
                    span=span,
                    rest_frames=rest,
                    press_frames=press,
                    status=self._status(u, l, rest, press, glancing),
                    source=("imported" if block.imported[row, col]
                            else "confirmed" if block.confirmed[row, col]
                            else "observed"),
                    locked=block.locked,
                    baseline=baseline if np.isfinite(baseline) else None,
                    peak_delta=peak if np.isfinite(peak) else None,
                    peak_hold_frames=peak_hold,
                    press_events=int(block.events[row, col]),
                    plateau_frames=plateau,
                    rounds=rounds,
                    span_median=median,
                    span_range=spread,
                    span_cv_pct=cv,
                    coverage=coverage,
                    flags=self._flags(block, row, col, press, glancing, coverage, cv),
                ))
        return RangeSnapshot(tuple(cells), self._revision, self._confirmed,
                             undo=self.undo_label, quality=getattr(self, "quality", None))

    @property
    def revision(self) -> int:
        return self._revision

    def block_reference(self, block_id: int, quantile: float = 95.,
                        min_points: int = 5) -> float | None:
        """块量程的分位数，供“按量程设 r_ref”使用；点数不足返回 None。

        用多轮中位数而不是历史极值，避免把一次尖峰放大成整块的归一化上限。
        """
        block = self._blocks.get(block_id)
        if block is None:
            return None
        spans = []
        for row, col in np.argwhere(block.valid):
            span = self._best_span(block, int(row), int(col))
            if span is not None and span > 0:
                spans.append(span)
        if len(spans) < max(1, int(min_points)):
            return None
        value = float(np.percentile(np.asarray(spans, dtype=float), float(quantile)))
        return value if math.isfinite(value) and value > 0 else None

    def digest(self) -> dict[int, dict]:
        """量程诊断摘要：每块的最大 Δ 与接触点数。

        用来区分两种看起来一样的结果：
        - `max_delta < onset`：ADC 根本没动，皮肤没贴上/没压到位置；
        - `max_delta` 很大但 `contact_points` 为 0：判定参数或方向反了。
        只在没测到接触时由主窗口写一条日志，不参与任何统计。
        """
        result = {}
        for block_id in sorted(self._blocks):
            block = self._blocks[block_id]
            if block.locked:
                continue
            peaks = block.peak_delta[block.valid]
            peaks = peaks[np.isfinite(peaks)]
            result[block_id] = {
                "max_delta": float(peaks.max()) if peaks.size else 0.,
                "contact_points": int((block.press[block.valid] > 0).sum()),
                "points": int(block.valid.sum()),
            }
        return result

    # ------------------------------------------------------------------ 锁定
    def set_locked(self, block_id: int, enabled: bool):
        """锁定/解锁一块：锁定后忽略后续帧，量程停在当前值。"""
        block = self._blocks.get(block_id)
        if block is None or block.locked == bool(enabled):
            return
        block.locked = bool(enabled)
        self._revision += 1

    def is_locked(self, block_id: int) -> bool:
        block = self._blocks.get(block_id)
        return bool(block.locked) if block is not None else False

    # ------------------------------------------------------------------ 合并
    def measured(self, block_id: int, row: int, col: int) -> bool:
        """该点是否已有本次实测的最小值（已有则不让旧表覆盖）。"""
        block = self._blocks.get(block_id)
        if block is None:
            return False
        r, c = int(row) - 1, int(col) - 1
        if not (0 <= r < block.rows and 0 <= c < block.cols):
            return False
        return bool(np.isfinite(block.l[r, c]))

    def restore_point(self, block_id: int, row: int, col: int,
                      no_contact_max: float, press_min: float) -> bool:
        """用旧表记录回填一个尚未实测的点，返回是否写入。

        只填补空白：本次已经压过的点保留实测值；旧值必须 U/L 都合理才接受。
        """
        block = self._blocks.get(block_id)
        if block is None:
            return False
        r, c = int(row) - 1, int(col) - 1
        if not (0 <= r < block.rows and 0 <= c < block.cols) or not block.valid[r, c]:
            return False
        u, l = float(no_contact_max), float(press_min)
        if not (np.isfinite(u) and np.isfinite(l)) or l > u:
            return False
        if np.isfinite(block.l[r, c]):
            return False
        block.u[r, c] = u
        block.l[r, c] = l
        # 帧数补到刚好满足状态机，让回填点显示“正常”而不是“观测中”。
        block.rest[r, c] = max(int(block.rest[r, c]), 1)
        block.press[r, c] = max(int(block.press[r, c]), self.min_contact_frames)
        block.imported[r, c] = True
        self._revision += 1
        return True

    # ------------------------------------------------------------------ 重置
    def _capture_undo(self, keys, label: str):
        """重置前把受影响块的当前状态整体拷一份，供一步撤销。"""
        state = {}
        for key in keys:
            block = self._blocks.get(key)
            if block is None:
                continue
            saved = {name: getattr(block, name).copy() for name in _SAVED_ARRAYS}
            saved["shape"] = (block.rows, block.cols)
            saved["rounds_limit"] = block.rounds
            saved["round"] = (block.round_open, block.round_frames, block.round_idle)
            state[key] = saved
        self._undo = {"label": label, "blocks": state} if state else None

    @property
    def undo_label(self) -> str | None:
        return self._undo["label"] if self._undo else None

    def undo_reset(self) -> str | None:
        """撤销最近一次重置，返回被撤销操作的描述；只能退一步。"""
        entry = self._undo
        self._undo = None
        if not entry:
            return None
        restored = 0
        for key, saved in entry["blocks"].items():
            block = self._blocks.get(key)
            if block is None or (block.rows, block.cols) != saved["shape"]:
                continue  # 块已移除或重建，旧值不再对应
            if block.rounds != saved["rounds_limit"]:
                continue  # 轮次配置变了，环形表对不上
            if not np.array_equal(block.valid, saved["valid"]):
                continue  # 有效点位变了，不能把旧值套到新掩码上
            for name in _SAVED_ARRAYS:
                setattr(block, name, saved[name].copy())
            block.round_open, block.round_frames, block.round_idle = saved["round"]
            restored += 1
        if restored == 0:
            return None
        self._revision += 1
        return entry["label"]

    def discard(self, block_id: int):
        """块被移除时删掉整行，避免快照里残留已经不存在的块。"""
        if self._undo is not None:
            self._undo["blocks"].pop(block_id, None)
        if self._blocks.pop(block_id, None) is not None:
            self._revision += 1

    def _clear_point(self, block: _BlockState, r: int, c: int):
        """单点回到未知：U/L、帧数、轮次与可信度状态一起清空。"""
        block.u[r, c] = np.nan
        block.l[r, c] = np.nan
        block.rest[r, c] = 0
        block.press[r, c] = 0
        block.confirmed[r, c] = False
        block.imported[r, c] = False
        block.ru[r, c, :] = np.nan
        block.rl[r, c, :] = np.nan
        block.round_count[r, c] = 0
        block.cur_u[r, c] = np.nan
        block.cur_l[r, c] = np.nan
        block.cur_rest[r, c] = 0
        block.cur_press[r, c] = 0
        block.events[r, c] = 0
        block.round_peak[r, c] = np.nan
        block.round_hold[r, c] = 0
        block.round_plateau_run[r, c] = 0
        block.round_plateau[r, c] = 0
        block.peak_delta[r, c] = np.nan
        block.contact_prev[r, c] = False

    def reset_points(self, block_id: int, points, *, record_undo: bool = True) -> int:
        """批量重置同一块内的多个点，返回实际重置的点数。

        ``points`` 为 ``(row, col)`` 硬件原始坐标序列，越界项跳过。整批只捕获一次
        撤销快照：点错多选再“撤销重置”能一次全部退回来，不会只恢复最后一个点。
        """
        block = self._blocks.get(block_id)
        if block is None:
            return 0
        targets = []
        for row, col in points:
            r, c = int(row) - 1, int(col) - 1
            if 0 <= r < block.rows and 0 <= c < block.cols:
                targets.append((r, c))
        if not targets:
            return 0
        if record_undo:
            label = (f"重置 BLOCK {block_id:02d} 的选中点" if len(targets) == 1
                     else f"重置 BLOCK {block_id:02d} 的 {len(targets)} 个选中点")
            self._capture_undo([block_id], label)
        else:
            self._undo = None
        for r, c in targets:
            self._clear_point(block, r, c)
        self._revision += 1
        return len(targets)

    def reset_point(self, block_id: int, row: int, col: int, *, record_undo: bool = True):
        """只重置一个点；U/L/帧数全部回到未知，不再用基线当参考值。"""
        return self.reset_points(block_id, [(row, col)], record_undo=record_undo)

    def reset(self, block_id: int | None = None, *, keep_baseline: bool = True,
              record_undo: bool = True):
        """清空指定块或全部；U/L 都回到未知，keep_baseline=False 表示基线重采。"""
        targets = [block_id] if block_id is not None else list(self._blocks)
        if record_undo:
            label = (f"重置 BLOCK {block_id:02d} 的整块" if block_id is not None
                     else "重置全部量程")
            self._capture_undo(targets, label)
        else:
            # 基线/掩码/方向变化会让旧量程失效，这类重置不允许撤销。
            self._undo = None
        for key in targets:
            block = self._blocks.get(key)
            if block is None:
                continue
            block.u.fill(np.nan)
            block.l.fill(np.nan)
            block.rest.fill(0)
            block.press.fill(0)
            block.confirmed.fill(False)
            block.imported.fill(False)
            block.ru.fill(np.nan)
            block.rl.fill(np.nan)
            block.round_count.fill(0)
            block.cur_u.fill(np.nan)
            block.cur_l.fill(np.nan)
            block.cur_rest.fill(0)
            block.cur_press.fill(0)
            block.round_open = False
            block.round_frames = 0
            block.round_idle = 0
            block.events.fill(0)
            block.round_peak.fill(np.nan)
            block.round_hold.fill(0)
            block.round_plateau_run.fill(0)
            block.round_plateau.fill(0)
            block.peak_delta.fill(np.nan)
            block.contact_prev.fill(False)
            if not keep_baseline:
                # 基线即将重新采集，旧基线不能再作为参考。
                block.baseline.fill(np.nan)
        self._revision += 1
