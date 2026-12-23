"""量程质量规则：按压事件、平台、覆盖度与多轮重复性的阈值。

与 ``configs/collection_baseline.json`` 保持同一口径：只读 JSON，缺文件用默认值
并在日志里留痕，坏配置直接报错。阈值之所以外置，是因为"压到底""擦过""压不满"
这三类判据会直接改变量程数值，必须能随采集规程一起调整并且可追溯。

**默认值刻意保守**：``glancing_frames=0`` 表示关闭"擦过"判定，保证既有的单测、
离线复算与历史报告口径不变；实际运行时由 ``configs/range_quality.json`` 打开。
"""

from dataclasses import dataclass, fields
import json
import logging
import math
from pathlib import Path

from .diagnostics import event


logger = logging.getLogger(__name__)

R_REF_MODES = ("fixed", "block_p95")


@dataclass(frozen=True)
class RangeQuality:
    """量程判据；``r_ref_mode`` 决定是否允许用块量程覆盖归一化参考值。"""

    # 接触判定：Δ ≥ onset 视为触碰帧
    onset_counts: float = 20.
    min_contact_frames: int = 3
    saturation_floor: float = 5.
    # 多轮：每块一轮完整"静息 + 按压 + 松开"，保留最近 rounds 轮
    rounds: int = 3
    round_gap_frames: int = 30      # 全块静息持续这么多帧算一轮结束（≈0.4 s）
    round_max_frames: int = 600     # 单轮上限（≈8 s），防止误触一直不松开
    # 峰值停留：Δ 仍在峰值附近（容差 = max(hold_tol_counts, hold_ratio × 峰值)）的帧数。
    # 不能看“相邻帧是否完全静止”：皮肤静止噪声就有几 LSB，手一抖计数就归零。
    hold_tol_counts: float = 10.
    hold_ratio: float = .15
    plateau_frames: int = 12
    # 擦过：累计停留在峰值附近的帧数少于 glancing_frames（≈70 ms）；0 = 关闭
    glancing_frames: int = 0
    # 覆盖度：该点最大 Δ 低于块内中位数的这个比例算"没压到"
    coverage_ratio: float = .6
    # 多轮量程的变异系数超过该值提示复测
    repeat_cv_pct: float = 5.
    # 归一化参考值：fixed 保持 600 常量；block_p95 允许按块量程 P95 覆盖
    r_ref_mode: str = "fixed"
    r_ref_quantile: float = 95.
    r_ref_min_points: int = 5

    def __post_init__(self):
        for name in ("onset_counts", "saturation_floor", "hold_tol_counts",
                     "coverage_ratio", "r_ref_quantile"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"量程判据 {name} 必须为有限非负数")
        if self.onset_counts <= 0:
            raise ValueError("量程判据 onset_counts 必须为正数")
        for name in ("min_contact_frames", "rounds", "round_gap_frames", "round_max_frames",
                     "plateau_frames", "glancing_frames", "r_ref_min_points"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"量程判据 {name} 必须为非负整数")
        if self.rounds < 1 or self.round_gap_frames < 1 or self.round_max_frames < 1:
            raise ValueError("量程轮次与分轮帧数必须为正整数")
        if self.plateau_frames < 1:
            raise ValueError("量程判据 plateau_frames 必须为正整数")
        if self.min_contact_frames < 1 or self.r_ref_min_points < 1:
            raise ValueError("量程判据 min_contact_frames 与 r_ref_min_points 必须为正整数")
        if not 0 < self.coverage_ratio <= 1:
            raise ValueError("量程判据 coverage_ratio 必须在 (0, 1] 内")
        if not 0 <= self.hold_ratio < 1:
            raise ValueError("量程判据 hold_ratio 必须在 [0, 1) 内")
        if not 0 < self.repeat_cv_pct <= 100:
            raise ValueError("量程判据 repeat_cv_pct 必须在 (0, 100] 内")
        if not 0 < self.r_ref_quantile <= 100:
            raise ValueError("量程判据 r_ref_quantile 必须在 (0, 100] 内")
        if self.r_ref_mode not in R_REF_MODES:
            raise ValueError("量程判据 r_ref_mode 必须为 fixed 或 block_p95")

    @property
    def uses_block_reference(self) -> bool:
        return self.r_ref_mode == "block_p95"


def default_range_quality_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "range_quality.json"


# 缓存按 (路径, 修改时间) 命中：LiveBuffer 每个连接都会重建，不能每次都读盘。
_CACHE: dict[tuple[str, float], RangeQuality] = {}


def load_range_quality(path=None, *, cache=True) -> RangeQuality:
    """读取量程判据；缺文件用默认值，坏配置报错而不是悄悄回退。"""
    target = Path(path) if path is not None else default_range_quality_path()
    if not target.exists():
        policy = RangeQuality()
        event(logger, logging.INFO, "量程判据配置缺失，使用默认值", path=str(target),
              onset_counts=policy.onset_counts, rounds=policy.rounds)
        return policy
    try:
        stamp = target.stat().st_mtime
    except OSError:
        stamp = 0.
    key = (str(target), stamp)
    if cache and key in _CACHE:
        return _CACHE[key]
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
        known = {field.name for field in fields(RangeQuality)}
        unknown = sorted(set(payload) - known)
        if unknown:
            raise ValueError(f"未知字段 {', '.join(unknown)}")
        policy = RangeQuality(**payload)
    except (TypeError, ValueError) as error:
        raise ValueError(f"量程判据配置无效：{error}") from error
    if cache:
        _CACHE.clear()
        _CACHE[key] = policy
    event(logger, logging.INFO, "量程判据配置已加载", path=str(target),
          onset_counts=policy.onset_counts, rounds=policy.rounds,
          plateau_frames=policy.plateau_frames, glancing_frames=policy.glancing_frames,
          coverage_ratio=policy.coverage_ratio, r_ref_mode=policy.r_ref_mode)
    return policy
