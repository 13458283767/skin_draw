"""配置文件来源日志与仓库配置一致性。"""

import json
import logging
from pathlib import Path

from skin_draw.collection_activation import ActivationPolicy, load_activation_policy
from skin_draw.collection_baseline import TrialBaselinePolicy, load_trial_baseline_policy
from skin_draw.collection_quality import QualityPolicy, load_quality_policy

ROOT = Path(__file__).resolve().parents[1]


def test_policy_loaders_log_file_source(tmp_path, caplog):
    """读文件时必须留下路径，事后能分清用的是哪一份口径。"""
    caplog.set_level(logging.INFO)
    activation = tmp_path / "collection_activation.json"
    baseline = tmp_path / "collection_baseline.json"
    quality = tmp_path / "collection_quality.json"
    activation.write_text('{"threshold_counts": 80}', encoding="utf-8")
    baseline.write_text('{"duration_s": 2.0}', encoding="utf-8")
    quality.write_text('{"warning_floor_s": 0.3}', encoding="utf-8")

    assert load_activation_policy(activation).threshold_counts == 80
    assert load_trial_baseline_policy(baseline).duration_s == 2.0
    assert load_quality_policy(quality).warning_floor_s == 0.3

    for title in ("接触判定配置已加载", "逐条基线配置已加载", "采集完整性配置已加载"):
        assert title in caplog.text
    # 路径在日志里是 JSON 转义形式，只校验文件名足以定位到具体文件。
    assert "collection_activation.json" in caplog.text


def test_policy_loaders_log_defaults_when_missing(tmp_path, caplog):
    """缺文件是静默回退，日志必须说明“用的是默认值”。"""
    caplog.set_level(logging.INFO)
    assert load_activation_policy(tmp_path / "a.json") == ActivationPolicy()
    assert load_trial_baseline_policy(tmp_path / "b.json") == TrialBaselinePolicy()
    assert load_quality_policy(tmp_path / "c.json") == QualityPolicy()
    assert caplog.text.count("使用默认值") == 3


def test_project_sensor_masks_match_active_layout():
    """运行时掩码与活动布局必须逐块一致，避免两处副本悄悄分叉。"""
    masks = json.loads((ROOT / "configs" / "sensor_masks.json").read_text(encoding="utf-8"))
    active = json.loads((ROOT / "configs" / "collection_layouts" / "active.json").read_text(encoding="utf-8"))
    layout = json.loads((ROOT / "configs" / "collection_layouts" / f"{active['layout_id']}.json")
                        .read_text(encoding="utf-8"))
    for key, block in layout["blocks"].items():
        assert key in masks["blocks"], f"BLOCK {key} 缺少有效点位配置"
        assert masks["blocks"][key]["valid"] == block["raw_valid_mask"]
