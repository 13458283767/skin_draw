"""Hardware samples calibrate in the worker; the GUI paints the latest state."""

from pathlib import Path
from collections import deque
from dataclasses import replace
from datetime import datetime
from math import ceil
import logging
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
from time import perf_counter
from PySide6.QtCore import QSignalBlocker, QTimer, Qt, Slot, QUrl
from PySide6.QtGui import QAction, QKeySequence, QDesktopServices
from PySide6.QtWidgets import (QDialog, QFileDialog, QFrame, QHBoxLayout, QInputDialog, QLabel, QMainWindow,
                               QMessageBox, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from ..colors import ColorScale
from ..baseline_export import default_export_dir, write_baseline_csv
from ..acquisition import Scan
from ..models import Frame
from ..mapping import BlockOrientation
from ..sensor_masks import SensorMasks, default_mask_path
from ..collection_activation import load_activation_policy
from ..collection_baseline import load_trial_baseline_policy
from ..collection_layout import CollectionLayoutStore
from ..collection_quality import LEVELS, QUALITY_NAMES, load_quality_policy
from ..collection_waveform import LiveWaveform, load_waveform
from ..range_export import (default_range_data_dir, default_range_output_dir,
                            new_range_table_path, display_mapping_from_specs,
                            invert_mapping, read_range_rows, update_range_file,
                            write_range_report, write_range_table)
from ..range_quality import load_range_quality
from ..dataset import (MAX_ADC_COLUMNS, CalibrationSnapshot, DatasetStore, RawSampleRecorder,
                       RecordingPlan, default_labels, layout_adc_columns, load_labels_config)
from ..transport import available_ports
from ..simulator import demo_specs, generate_frame
from .control_panel import ControlPanel, label
from .collection_bar import CollectionBar
from .collection_waveform import CollectionWaveform
from .range_panel import RangePanel
from .heatmap_view import HeatmapView, SensorReading
from .serial_worker import SerialWorker
from .reception_rate_bar import ReceptionRateBar
from .sensor_mask_dialog import SensorMaskDialog
from ..diagnostics import log_directory, event

logger = logging.getLogger(__name__)
# Minimum interval between live display commits. It only delays a commit while
# new data keeps arriving faster than this, so it bounds burst work instead of
# adding steady-state latency: after any quiet gap the next block commits at
# once. Every clock below the throttle must stay high resolution -- Windows'
# time.monotonic() is GetTickCount64 with ~15.6 ms granularity, which would
# quantize the remaining-budget arithmetic to whole 15.6 ms ticks and silently
# turn this value into a much coarser throttle.
DISPLAY_INTERVAL_MS = 4


def default_dataset_root() -> Path:
    """Dataset folder next to logs/, outside the package so it can be copied as a whole."""
    return Path(__file__).resolve().parents[3] / "dataset"


def _default_session_id() -> str:
    return f"session_{datetime.now():%Y%m%d}_01"


class MainWindow(QMainWindow):
    def __init__(self, demo: bool = False, *, mask_path=None, raw_adc=False, collection_layout_dir=None,
                 dataset_dir=None, labels_path=None):
        super().__init__()
        self.raw_adc = raw_adc
        self.mask_path = Path(mask_path) if mask_path is not None else default_mask_path()
        self.mask_load_error = ""
        try:
            self.sensor_masks = SensorMasks.load(self.mask_path)
        except (OSError, ValueError) as error:
            self.sensor_masks = SensorMasks()
            self.mask_load_error = str(error)
            logger.exception("有效点位配置加载失败：%s", self.mask_path)
        directory = Path(collection_layout_dir) if collection_layout_dir is not None else self.mask_path.parent / "collection_layouts"
        self.collection_store = CollectionLayoutStore(directory)
        self.collection_layout = None
        self.collection_load_error = ""
        try:
            self.collection_layout = self.collection_store.load()
        except (OSError, ValueError) as error:
            self.collection_load_error = str(error)
            logger.exception("采集布局加载失败：%s", directory)
        self.collection_locked = self.collection_layout is not None
        if self.collection_layout is not None:
            self.sensor_masks = self.collection_layout.with_masks(self.sensor_masks)
        # Training dataset. Startup only READS labels.json: neither the dataset
        # folder nor any sample is created until the first recording starts.
        self.dataset_store = DatasetStore(Path(dataset_dir) if dataset_dir is not None
                                          else default_dataset_root())
        # 动作表编辑入口是 configs/labels.json；数据集内 labels.json 只是首次采集时的快照。
        self.labels_path = (Path(labels_path) if labels_path is not None
                            else self.mask_path.parent / "labels.json")
        self.dataset_labels = default_labels()
        self.labels_source = "内置默认值"
        self.labels_error = ""
        try:
            if self.labels_path.exists():
                self.dataset_labels = load_labels_config(self.labels_path)
                self.labels_source = str(self.labels_path)
            elif self.dataset_store.labels_path.exists():
                self.dataset_labels = self.dataset_store.load_labels()
                self.labels_source = str(self.dataset_store.labels_path)
            event(logger, logging.INFO, "动作表已加载", source=self.labels_source,
                  labels_id=self.dataset_labels.labels_id,
                  actions=[item.name for item in self.dataset_labels.classes])
        except (OSError, ValueError) as error:
            self.labels_error = str(error)
            logger.exception("动作类别表加载失败：%s", self.labels_path)
        self.recorder = RawSampleRecorder()
        self.recording_plan: RecordingPlan | None = None
        self.last_sample = None
        self._collection_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="skin-collection-review")
        self._collection_job = None
        self._preview = None
        self._review_pending = False
        self._replay_cancel = Event()
        self._close_after_collection = False
        self.setWindowTitle("SkinDraw · 原始 ADC 测试" if raw_adc else "SkinDraw · 电子皮肤热力图")
        self.resize(1250, 860)
        self.setMinimumSize(1000, 720)
        self.sequence = 0
        self.current_frame: Frame | None = None
        self.source_specs = demo_specs()
        self.input_source = "idle"
        self.preprocess = None  # latest PreprocessState from the worker
        self.worker: SerialWorker | None = None
        self.accept_scans = False
        self.close_when_stopped = False
        self.last_scan: Scan | None = None
        self.last_gui_tick = None
        self.last_gui_log = 0.
        self.gui_refreshes = 0
        self.gui_update_times = deque(maxlen=1024)
        self.gui_sample_ages = deque(maxlen=1024)
        self.display_values = None
        self.live_blocks = {}  # observed shapes for this connection, not fresh measurements
        self.live_missing_counts = None
        self.pending_live_info = None
        self.live_info_state = None
        self._range_saved_revision = -1
        self._range_file_path = None
        self._range_file_key = None
        # 合并过旧表后，导出量程就覆写这张表，不再新建报告；没合并过才新建。
        self._range_merge_target = None
        # 量程判据（按压事件/平台/轮次/覆盖度），由 configs/range_quality.json 提供。
        self.range_quality = load_range_quality()
        # “一直没检测到接触”只记一次日志，避免每 30 秒刷一行。
        self._range_gap_logged = False
        self.unit = "ADC"
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(24, 18, 24, 16)
        outer.setSpacing(16)
        header = QHBoxLayout()
        brand = QVBoxLayout()
        brand.setSpacing(1)
        brand.addWidget(label("SkinDraw", "brand"))
        self.layout_title = label("电子皮肤 · 传感器阵列可视化")
        brand.addWidget(self.layout_title)
        header.addLayout(brand)
        header.addStretch()
        self.source_badge = label("等待连接硬件", "badge")
        header.addWidget(self.source_badge)
        self.logs_button = QPushButton("打开日志目录")
        self.logs_button.setToolTip("查看连接、超时、解析异常、数据中断与恢复记录。")
        self.logs_button.clicked.connect(self._open_logs)
        header.addWidget(self.logs_button)
        outer.addLayout(header)
        # Recording UI sits above the heatmap frame: identity, boundary buttons and
        # the counters required by the CSV plan.
        self.collection_bar = CollectionBar()
        self.collection_bar.set_actions(self.dataset_labels.classes)
        outer.addWidget(self.collection_bar)
        # 量程面板放在独立窗口里，避免改变主界面几何尺寸；只在可见时刷新。
        self.range_panel = RangePanel()
        self.range_panel.setChecked(True)
        self.range_panel.export_requested.connect(self._export_range)
        self.range_panel.merge_requested.connect(self._merge_range_table)
        self.range_panel.lock_requested.connect(self._toggle_range_lock)
        self.range_panel.r_ref_requested.connect(self._apply_range_r_ref)
        self.range_panel.undo_requested.connect(self._undo_range_reset)
        self.range_panel.reset_points_requested.connect(self._reset_range_points)
        self.range_panel.reset_block_requested.connect(self._reset_range_block)
        self.range_panel.reset_all_requested.connect(self._reset_range)
        self.range_panel.test_toggled.connect(self._toggle_range_test)
        self.range_dialog = QDialog(self)
        self.range_dialog.setWindowTitle("传感器量程")
        range_layout = QVBoxLayout(self.range_dialog)
        range_layout.setContentsMargins(8, 8, 8, 8)
        range_layout.addWidget(self.range_panel)
        self.range_dialog.resize(960, 520)
        body = QHBoxLayout()
        body.setSpacing(16)
        self.controls = ControlPanel(raw_adc=raw_adc)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.controls)
        scroll.setFixedWidth(265)
        body.addWidget(scroll)
        right = QVBoxLayout()
        right.setSpacing(12)
        card = QFrame()
        card.setObjectName("card")
        card_box = QVBoxLayout(card)
        card_box.setContentsMargins(16, 12, 12, 12)
        toolbar = QHBoxLayout()
        self.reception_bar = ReceptionRateBar()
        toolbar.addWidget(self.reception_bar, 1)
        self.fit_button = QPushButton("适应窗口")
        self.export_button = QPushButton("导出 PNG")
        toolbar.addWidget(self.fit_button)
        toolbar.addWidget(self.export_button)
        card_box.addLayout(toolbar)
        self.heatmap = HeatmapView()
        self.heatmap.sensor_masks = self.sensor_masks
        if self.collection_layout is not None:
            self._apply_collection_view()
        card_box.addWidget(self.heatmap, 1)
        self.hover_label = label("移动鼠标查看传感器读数；单击锁定选点。")
        self.hover_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.hover_label.setFixedHeight(22)
        card_box.addWidget(self.hover_label)
        right.addWidget(card, 1)
        self.waveform = CollectionWaveform()
        right.addWidget(self.waveform)
        self.waveform.confirmed.connect(self._confirm_boundaries)
        self.waveform.deferred.connect(self._defer_boundaries)
        self.waveform.live_enabled.toggled.connect(self._set_live_preview_enabled)
        stats = QHBoxLayout()
        stats.setSpacing(12)
        self.min_title, self.min_label = self._stat(stats, "最小值 / ADC")
        self.max_title, self.max_label = self._stat(stats, "最大值 / ADC")
        self.mean_title, self.mean_label = self._stat(stats, "平均值 / ADC")
        self.selected_title, self.selected_label = self._stat(stats, "选中传感器 / ADC")
        right.addLayout(stats)
        self.selected_detail = label("尚未选点    ·    拖动皮肤块移动 / 拖动空白平移 / 滚轮缩放 / F 适应窗口")
        self.selected_detail.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.selected_detail.setFixedHeight(22)
        right.addWidget(self.selected_detail)
        body.addLayout(right, 1)
        outer.addLayout(body, 1)
        self.status = QLabel()
        self.statusBar().addWidget(self.status, 1)
        self.timer = QTimer(self)
        self.timer.setInterval(50)
        self.timer.timeout.connect(self.advance_demo)
        self.display_timer = QTimer(self)
        self.display_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.display_timer.setInterval(DISPLAY_INTERVAL_MS)
        self.display_timer.setSingleShot(True)
        self.display_timer.timeout.connect(self._flush_live)
        self.info_timer = QTimer(self)
        self.info_timer.setInterval(200)
        self.info_timer.timeout.connect(self._flush_live_info)
        self.info_timer.start()
        self.reception_timer = QTimer(self)
        self.reception_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.reception_timer.setInterval(1000)
        self.reception_timer.timeout.connect(self._refresh_reception_rate)
        self.recording_timer = QTimer(self)
        self.recording_timer.setInterval(100)
        self.recording_timer.timeout.connect(self._refresh_recording)
        self.waveform_timer = QTimer(self)
        self.waveform_timer.setInterval(100)
        self.waveform_timer.timeout.connect(self._refresh_waveform)
        self.collection_job_timer = QTimer(self)
        self.collection_job_timer.setInterval(40)
        self.collection_job_timer.timeout.connect(self._poll_collection_job)
        # 量程工作表 30 秒自动落盘一次；只在有变化时写，接收线程不碰磁盘。
        self.range_save_timer = QTimer(self)
        self.range_save_timer.setInterval(30000)
        self.range_save_timer.timeout.connect(self._autosave_range)
        self.range_save_timer.start()
        self._connect_controls()
        self._refresh_layout_versions()
        self._init_recording_identity()
        self.heatmap.set_show_values(self.controls.show_values.isChecked())
        self._refresh_ports()
        if demo:
            self.controls.demo_toggle.setChecked(True)
        else:
            self._display_frame(Frame(()))
        self._update_status()
        self.health_timer = QTimer(self)
        self.health_timer.setInterval(500)
        self.health_timer.timeout.connect(self._check_freshness)
        self.health_timer.start()
        QTimer.singleShot(0, self.heatmap.fit_view)

    @staticmethod
    def _stat(row: QHBoxLayout, title: str):
        card = QFrame()
        card.setObjectName("card")
        box = QVBoxLayout(card)
        box.setContentsMargins(16, 12, 16, 12)
        box.setSpacing(2)
        title_label = label(title)
        box.addWidget(title_label)
        value = label("—", "value")
        box.addWidget(value)
        row.addWidget(card, 1)
        return title_label, value

    def _connect_controls(self):
        controls = self.controls
        controls.refresh_ports.clicked.connect(self._refresh_ports)
        controls.connect_button.clicked.connect(self._connect_hardware)
        controls.recalibrate.clicked.connect(self._recalibrate)
        controls.export_baseline.clicked.connect(self._export_baseline)
        controls.range_button.clicked.connect(self._show_range_dialog)
        controls.range_button.setEnabled(not self.raw_adc)
        controls.filter_toggle.toggled.connect(self._filter_changed)
        controls.direction.clicked.connect(self._toggle_direction)
        controls.normalize.toggled.connect(self._norm_changed)
        controls.norm_mode.currentIndexChanged.connect(self._norm_mode_changed)
        controls.reset_positions.clicked.connect(self.heatmap.reset_positions)
        controls.body_positions.clicked.connect(self.heatmap.restore_body_positions)
        controls.orientation_block.currentIndexChanged.connect(self._orientation_target_changed)
        controls.rotate_left.clicked.connect(lambda: self._orient_block("left"))
        controls.rotate_right.clicked.connect(lambda: self._orient_block("right"))
        controls.mirror_horizontal.clicked.connect(lambda: self._orient_block("horizontal"))
        controls.mirror_vertical.clicked.connect(lambda: self._orient_block("vertical"))
        controls.reset_orientation.clicked.connect(lambda: self._orient_block("reset"))
        controls.edit_sensor_mask.clicked.connect(self._edit_sensor_mask)
        controls.save_collection_layout.clicked.connect(self._save_collection_layout)
        controls.edit_collection_layout.clicked.connect(self._edit_collection_layout)
        controls.restore_collection_layout.clicked.connect(self._restore_collection_layout)
        controls.demo_toggle.toggled.connect(self._toggle_demo)
        controls.preset.currentIndexChanged.connect(self._preset_changed)
        controls.palette.currentTextChanged.connect(self._update_scale)
        controls.low.valueChanged.connect(self._low_changed)
        controls.high.valueChanged.connect(self._high_changed)
        controls.auto_levels.toggled.connect(self._auto_changed)
        controls.show_values.toggled.connect(self.heatmap.set_show_values)
        controls.gap.valueChanged.connect(lambda value: self.heatmap.set_gap(value / 100))
        controls.pattern.currentTextChanged.connect(self._reset_demo)
        controls.play.clicked.connect(self.toggle_play)
        controls.step.clicked.connect(self.step_demo)
        self.fit_button.clicked.connect(self.heatmap.fit_view)
        self.export_button.clicked.connect(self._export)
        self.heatmap.sensor_hovered.connect(self._hovered)
        self.heatmap.sensor_selected.connect(self._selected)
        self.heatmap.layout_changed.connect(self._layout_changed)
        bar = self.collection_bar
        bar.start.clicked.connect(self._start_recording)
        bar.stop.clicked.connect(lambda: self.finish_recording("user_stop", background=True))
        bar.mark_valid.clicked.connect(lambda: self._mark_sample(True))
        bar.mark_void.clicked.connect(lambda: self._mark_sample(False))
        bar.dataset_button.clicked.connect(self._open_dataset)
        # The trial number preview follows the identity fields, but is frozen while recording.
        bar.subject.currentTextChanged.connect(self._subject_changed)
        bar.session.currentTextChanged.connect(self._identity_changed)
        bar.add_subject.clicked.connect(lambda: self._add_identity(False))
        bar.add_session.clicked.connect(lambda: self._add_identity(True))
        bar.delete_subject.clicked.connect(lambda: self._delete_identity(False))
        bar.delete_session.clicked.connect(lambda: self._delete_identity(True))
        bar.restore_identity.clicked.connect(self._restore_identity)
        bar.action.currentIndexChanged.connect(self._refresh_trial_preview)
        for key, callback in (("Space", self.toggle_play), ("F", self.heatmap.fit_view)):
            action = QAction(self)
            action.setShortcut(QKeySequence(key))
            action.triggered.connect(callback)
            self.addAction(action)

    def _layout_changed(self):
        specs = self.heatmap.layout_specs
        count = sum(int(self.sensor_masks.get(s.block_id, (s.rows, s.cols)).sum()) for s in specs)
        self.layout_title.setText(f"传感器热力图   ·   {len(specs)} 块 / {count} 点")
        plan = self.heatmap.arrangement
        grid = f"{plan.rows} 行 × {plan.columns} 列排列" if plan and specs else "等待有效数据块"
        if self.heatmap.placement_mode == "body":
            grid = "人体预设 · 正面 / 背面"
        if specs and self.heatmap.manual_positions:
            grid = "手动位置 · 实时刷新保持位置"
        self.controls.reset_positions.setEnabled((bool(specs) or self.heatmap.placement_mode == "body") and self.heatmap.auto_layout)
        self.controls.body_positions.setEnabled(self.heatmap.auto_layout)
        self.controls.detected.setText(f"识别到 {len(specs)} 块 · {count} 个传感器\n{grid}")
        mismatches = [str(s.block_id) for s in specs if self.sensor_masks.mismatched(s.block_id, (s.rows, s.cols))]
        if self.mask_load_error:
            text = f"点位配置加载失败，暂显示全部点。请检查 {self.mask_path.name}：{self.mask_load_error}"
        elif mismatches:
            text = "BLOCK " + ", ".join(mismatches) + " 尺寸与点位配置不符；暂显示全部点，请重新编辑。"
        else:
            text = "有效点位按 BLOCK 编号保存，重启自动恢复。"
        self.controls.mask_status.setText(text)
        self.controls.mask_status.setToolTip(str(self.mask_path))
        self.controls.mask_status.setStyleSheet("color: #b45309" if self.mask_load_error or mismatches else "")
        combo = self.controls.orientation_block
        previous = combo.currentData()
        with QSignalBlocker(combo):
            combo.clear()
            for spec in specs:
                combo.addItem(f"BLOCK {spec.block_id:02d}", spec.block_id)
            index = combo.findData(previous)
            if index >= 0:
                combo.setCurrentIndex(index)
        enabled = bool(specs) and self.heatmap.auto_layout
        combo.setEnabled(enabled)
        self.controls.edit_sensor_mask.setEnabled(bool(specs) and not self.collection_locked
                                                   and not self._recording_active())
        for widget in (self.controls.rotate_left, self.controls.rotate_right,
                       self.controls.mirror_horizontal, self.controls.mirror_vertical,
                       self.controls.reset_orientation):
            widget.setEnabled(enabled and not self.collection_locked and not self._recording_active())
        self._update_collection_status()

    def _refresh_layout_versions(self):
        """把本地所有 skin_layout_vN 填进下拉框，并选中当前活动版本。"""
        versions = self.collection_store.list_versions()
        selected = self.collection_layout.layout_id if self.collection_layout else None
        self.controls.set_layout_versions(versions, selected)

    def _update_collection_status(self):
        specs = self.heatmap.layout_specs
        layout = self.collection_layout
        status_key = (layout.layout_id if layout else None, self.collection_locked,
                      self.input_source, self.heatmap.auto_layout, self.collection_load_error,
                      self.mask_load_error, self.heatmap.placement_mode, self._recording_active(),
                      tuple((s.block_id, s.rows, s.cols, s.x, s.y) for s in specs))
        if status_key == getattr(self, "_collection_status_key", None):
            return
        self._collection_status_key = status_key
        controls = self.controls
        is_demo = self.input_source == "demo"
        usable = (bool(specs) and self.heatmap.auto_layout
                  and self.input_source in ("hardware", "external", "stopped"))
        positions_changed = self._collection_positions_changed()
        controls.save_collection_layout.setEnabled(
            usable and (not self.collection_locked or positions_changed) and not self._recording_active()
            and not self.collection_load_error and not self.mask_load_error)
        controls.edit_collection_layout.setEnabled(layout is not None and self.collection_locked
                                                   and not is_demo and not self._recording_active())
        controls.restore_collection_layout.setEnabled(
            (layout is not None or bool(self.collection_load_error)) and not is_demo
            and not self._recording_active())
        problems = []
        if layout is not None:
            known = layout.by_id
            for spec in specs:
                block = known.get(spec.block_id)
                if block is None:
                    problems.append(f"{spec.block_id:02d} 未固定")
                elif (spec.rows, spec.cols) != (block.spec.rows, block.spec.cols):
                    problems.append(f"{spec.block_id:02d} 尺寸不符")
        if self.collection_load_error:
            text = f"采集布局加载失败，请修复配置后重启：{self.collection_load_error}"
        elif is_demo:
            text = "模拟演示不保存采集布局；请连接实际皮肤后保存。"
        elif layout is None:
            text = "尚未固定采集布局；调整方向和点位后点击保存。"
        else:
            revision = layout.layout_id.removeprefix("skin_layout_")
            state = "已固定" if self.collection_locked else "调整中 · 请保存新版本"
            if self.collection_locked and positions_changed:
                state = "位置待保存"
            text = f"{state} · 本地 {revision} · 已配置 {len(layout.blocks)}/14 块"
            if not layout.view_positions:
                text += "\n旧版未记录摆放位置，调整后保存一次即可记住。"
            missing = sorted(set(range(1, 15)) - set(layout.by_id))
            if missing:
                text += "\n待配置：" + "、".join(map(str, missing))
            if problems:
                text += "\n" + "；".join(problems) + "，请调整并重新保存。"
        controls.collection_layout_status.setText(text)
        controls.collection_layout_status.setToolTip(str(self.collection_store.directory))
        controls.collection_layout_status.setStyleSheet(
            "color: #b45309" if self.collection_load_error or problems else "")

    def _collection_positions_changed(self):
        if self.collection_layout is None:
            return False
        positions = self.collection_layout.positions
        return (self.heatmap.placement_mode != self.collection_layout.placement_mode
                or any(positions.get(spec.block_id) != (spec.x, spec.y) for spec in self.heatmap.layout_specs))

    def _init_recording_identity(self):
        bar = self.collection_bar
        if self.labels_error:
            bar.set_status(f"动作类别表不可用，采集功能已禁用：{self.labels_error}", "error")
        self._refresh_identity_choices(initial=True)
        self._refresh_trial_preview()
        self._refresh_recording_availability()

    @staticmethod
    def _fill_identity_combo(combo, names, selected):
        # 批量刷新时屏蔽中间空值信号，避免受试者切换过程中读到错误场次。
        with QSignalBlocker(combo):
            combo.clear()
            combo.addItems(names)
            combo.setCurrentText(selected)

    def _refresh_identity_choices(self, subject=None, session=None, *, initial=False):
        bar = self.collection_bar
        try:
            subjects = self.dataset_store.list_subjects()
            if subject is None:
                subject = subjects[0] if subjects else ("student01" if initial else "")
            sessions = self.dataset_store.list_sessions(subject) if subject else []
            if session is None:
                session = _default_session_id() if initial else (sessions[-1] if sessions else "")
            self._fill_identity_combo(bar.subject, subjects, subject)
            self._fill_identity_combo(bar.session, sessions, session)
            self._identity_changed()
        except (OSError, ValueError) as error:
            bar.set_status(f"读取受试者列表失败：{error}", "error")

    def _subject_changed(self, *_):
        if self._recording_active():
            return
        bar = self.collection_bar
        try:
            subject = bar.subject.currentText().strip()
            sessions = self.dataset_store.list_sessions(subject) if subject else []
        except (OSError, ValueError):
            sessions = []
        self._fill_identity_combo(bar.session, sessions, sessions[-1] if sessions else _default_session_id())
        self._identity_changed()

    def _identity_changed(self, *_):
        bar = self.collection_bar
        active = self._recording_active() or self._review_pending
        try:
            subject = bar.subject.currentText().strip()
            subjects = self.dataset_store.list_subjects()
            sessions = self.dataset_store.list_sessions(subject) if subject in subjects else []
        except (OSError, ValueError):
            subjects, sessions = [], []
        bar.add_subject.setEnabled(not active)
        bar.delete_subject.setEnabled(not active and subject in subjects)
        bar.add_session.setEnabled(not active and subject in subjects)
        bar.delete_session.setEnabled(not active and bar.session.currentText().strip() in sessions)
        self._refresh_trial_preview()
        self._refresh_recording_availability()

    def _add_identity(self, is_session):
        if self._recording_active():
            return
        bar = self.collection_bar
        subject = bar.subject.currentText().strip()
        title = "场次" if is_session else "受试者"
        try:
            prefix = _default_session_id().rsplit("_", 1)[0] + "_" if is_session else "student"
            suggestion = self.dataset_store.next_identity(prefix, subject if is_session else None)
            name, accepted = QInputDialog.getText(self, f"新增{title}", f"{title}编号：", text=suggestion)
            if not accepted:
                return
            # 对话框期间仍可能收到界面事件，落盘前再次检查录制边界。
            if self._recording_active():
                raise ValueError("正在采集，不能新增受试者或场次")
            name = name.strip()
            if is_session:
                self.dataset_store.create_session(subject, name)
                self._refresh_identity_choices(subject, name)
            else:
                self.dataset_store.create_subject(name)
                self._refresh_identity_choices(name)
            bar.set_status(f"已新增{title}：{name}", "ok")
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, f"无法新增{title}", str(error))

    def delete_selected_identity(self, is_session=False):
        """删除当前选项并自动收缩列表，已保存的其他编号和标签保持不变。"""
        if self._recording_active() or self._review_pending:
            raise ValueError("正在采集，不能删除受试者或场次")
        bar = self.collection_bar
        subject = bar.subject.currentText().strip()
        session = bar.session.currentText().strip() if is_session else None
        source = self.dataset_store.root / subject
        if session is not None:
            source = source / session
        archive = self.dataset_store.archive_identity(subject, session)
        # 清掉指向已回收样本的操作，防止“标记有效”继续访问旧路径。
        if self.last_sample is not None and self.last_sample.sample_dir.resolve().is_relative_to(source.resolve()):
            self.last_sample = None
            self.recording_plan = None
            bar.set_sample_state("未判定")
            bar.set_stats(0., 0, {})
        self._refresh_identity_choices(subject if is_session else None)
        self._refresh_recording_availability()
        bar.set_status(f"已移入回收目录：{subject}" + (f" / {session}" if is_session else ""), "ok")
        bar.status.setToolTip(str(archive))
        return archive

    def _delete_identity(self, is_session):
        try:
            self.delete_selected_identity(is_session)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "无法删除", str(error))

    def _restore_identity(self):
        if self._recording_active():
            return
        try:
            entries = self.dataset_store.archived_identities()
            if not entries:
                self.collection_bar.set_status("回收目录为空，没有待恢复的数据")
                return
            choices = [f"{info['original_path']} · {info['deleted_at']} · {key[:8]}"
                       for key, info in entries]
            selected, accepted = QInputDialog.getItem(self, "恢复删除", "选择要恢复的受试者、场次或作废样本：",
                                                     choices, 0, False)
            if not accepted or self._recording_active():
                return
            parts = self.dataset_store.restore_identity(entries[choices.index(selected)][0])
            self._refresh_identity_choices(*parts[:2])
            self.collection_bar.set_status("已恢复：" + " / ".join(parts), "ok")
        except (OSError, ValueError, KeyError, TypeError) as error:
            QMessageBox.warning(self, "无法恢复", str(error))

    def _selected_action(self):
        actions = self.dataset_labels.by_id()
        action = actions.get(self.collection_bar.action_id())
        if action is None:
            raise ValueError("请选择动作类别")
        return action

    def _recording_active(self):
        return self.recorder.active or self._collection_job is not None

    def _refresh_trial_preview(self, *_):
        if self._recording_active():
            return
        bar = self.collection_bar
        try:
            subject = bar.subject.currentText().strip()
            session = bar.session.currentText().strip()
            action = self._selected_action()
            number = self.dataset_store.next_trial_number(subject, session, action)
            bar.set_trial(f"{action.name}{number:03d}",
                          f"当前场次「{action.display_name}」的下一条样本编号；已存在样本不会覆盖")
        except (OSError, ValueError):
            bar.set_trial("—", "请先填写受试者、场次并选择动作")

    def _refresh_recording_availability(self):
        bar = self.collection_bar
        if self._recording_active() or self._review_pending:
            bar.start.setEnabled(False)
            return
        ready = (self.worker is not None and self.input_source == "hardware"
                 and self.collection_layout is not None and self.collection_locked
                 and not self.labels_error and bool(bar.subject.currentText().strip())
                 and bool(bar.session.currentText().strip()))
        bar.start.setEnabled(ready)
        # Never replace the message of a just-finished sample with an availability hint.
        if ready or self.last_sample is not None:
            return
        if self.labels_error:
            bar.set_status(f"动作类别表不可用，采集功能已禁用：{self.labels_error}", "error")
        elif self.worker is None:
            bar.set_status("未开始 · 连接硬件后可采集训练样本")
        elif self.collection_layout is None:
            bar.set_status("未开始 · 尚未固定采集布局", "warn")

    def _check_recording_shapes(self, layout):
        """Reject a start that the fixed layout cannot describe."""
        if self.worker is None:
            return
        with self.worker.buffer.lock:
            blocks = dict(self.worker.buffer.blocks)
        for key, block in blocks.items():
            saved = layout.by_id.get(key)
            if saved is not None and block.values.shape != (saved.spec.rows, saved.spec.cols):
                raise ValueError(f"BLOCK {key:02d} 当前尺寸与固定布局不符，请重新保存采集布局")
        if not set(blocks) & set(layout.by_id):
            raise ValueError("固定布局中的皮肤块尚未收到数据，请等待首帧后再开始采集")

    def _capture_calibration(self, subject, session, layout):
        """Snapshot the running baseline; raw ADC mode has no baseline to reference."""
        if self.raw_adc or self.worker is None:
            return None
        baselines, samples = self.worker.buffer.baseline_snapshot()
        known = layout.by_id
        usable = {key: matrix for key, matrix in baselines.items()
                  if key in known and matrix.shape == (known[key].spec.rows, known[key].spec.cols)}
        if not usable:
            return None
        snapshot = CalibrationSnapshot.from_baselines(
            self.dataset_store.next_calibration_id(subject, session),
            datetime.now().astimezone().isoformat(timespec="milliseconds"), usable, calib_samples=samples)
        if not snapshot.baselines:
            return None
        self.dataset_store.save_calibration(subject, session, snapshot)
        return snapshot

    def start_recording(self):
        """Begin one action sample; identity is locked until ``finish_recording``."""
        if self._recording_active():
            raise ValueError("上一段样本尚未结束")
        if self._review_pending:
            raise ValueError("请先确认上一条接触起止，或点击暂不标注")
        if self.labels_error:
            raise ValueError(f"动作类别表不可用：{self.labels_error}")
        # 动作表只在启动时加载；配置被改过就必须重启，避免用旧列表继续采集。
        if self.labels_path.exists():
            try:
                current = load_labels_config(self.labels_path)
            except (OSError, ValueError) as error:
                raise ValueError(f"动作表配置已变化但无效：{error}") from error
            if current.to_dict() != self.dataset_labels.to_dict():
                raise ValueError("动作表已修改，请重启软件后再采集")
        if self.worker is None or self.input_source != "hardware":
            raise ValueError("请先连接实际皮肤；模拟数据不能保存为训练样本")
        layout = self.collection_layout
        if layout is None or not self.collection_locked:
            raise ValueError("请先保存并固定采集布局，再开始采集")
        bar = self.collection_bar
        subject = bar.subject.currentText().strip()
        session = bar.session.currentText().strip()
        action = self._selected_action()
        self.dataset_store.session_path(subject, session)  # validates the two directory names
        self._check_recording_shapes(layout)
        quality_policy = load_quality_policy(self.mask_path.parent / "collection_quality.json")
        activation_policy = load_activation_policy(self.mask_path.parent / "collection_activation.json")
        baseline_policy = load_trial_baseline_policy(self.mask_path.parent / "collection_baseline.json")
        cadence = self.worker.buffer.recording_cadence(tuple(layout.by_id), quality_policy)
        columns = layout_adc_columns(layout)
        if not 1 <= columns <= MAX_ADC_COLUMNS:
            raise ValueError("固定布局中没有可采集的点数")
        number = self.dataset_store.next_trial_number(subject, session, action)
        trial_id = f"{action.name}{number:03d}"
        # Global files first: labels, layout version and the session manifest must
        # exist before the sample references them.
        self.dataset_store.ensure_labels(self.dataset_labels)
        self.dataset_store.ensure_layout(layout)
        self.dataset_store.open_session(
            subject_id=subject, session_id=session, layout=layout, labels=self.dataset_labels,
            max_adc_columns=columns, expected_block_ids=tuple(layout.by_id),
            transport=self._session_transport())
        calibration = self._capture_calibration(subject, session, layout)
        plan = RecordingPlan(
            sample_dir=self.dataset_store.root / subject / session / action.name / trial_id,
            subject_id=subject, session_id=session, trial_id=trial_id, action=action,
            layout=layout, labels_id=self.dataset_labels.labels_id,
            expected_block_ids=tuple(layout.by_id), max_adc_columns=columns,
            calibration=calibration, quality_policy=quality_policy,
            activation_policy=activation_policy, cadence_references=cadence,
            trial_baseline_policy=baseline_policy)
        self.recorder.start(plan)
        self.recording_plan = plan
        self.last_sample = None
        self._preview = LiveWaveform(plan)
        self.recorder.preview_queue = self._preview.queue if self.waveform.live_enabled.isChecked() else None
        self.waveform.begin(plan.expected_block_ids, baseline_seconds=baseline_policy.duration_s)
        self.waveform_timer.setInterval(100)
        self.waveform_timer.start()
        self.recording_timer.start()
        bar.set_recording(True)
        bar.set_trial(trial_id, "本条样本编号（编号冻结，结束后自动指向下一条）")
        bar.set_sample_state("采集基线", "warn")
        bar.set_stats(0., 0, {})
        bar.set_integrity(self.recorder.snapshot().integrity)
        bar.set_status(f"请勿接触 · 正在采集前 {baseline_policy.duration_s:g} 秒基线，等待可以开始动作的提示", "warn")
        self._layout_changed()  # reapplies the editing locks for the recording state
        event(logger, logging.INFO, "开始采集训练样本", subject_id=subject, session_id=session,
              trial_id=trial_id, action_id=action.id, layout_id=layout.layout_id,
              max_adc_columns=columns, calibration_id=calibration.calibration_id if calibration else None)
        return plan

    def attach_recording_sink(self, buffer):
        """Offer this buffer's raw blocks to the recorder (also used by tests)."""
        buffer.set_raw_sink(self.recorder.submit)

    def _session_transport(self):
        controls = self.controls
        return {"transport": "serial", "port": controls.port.currentData(),
                "baudrate": controls.baudrate.currentData(),
                "receive_mode": controls.receive_mode.currentData(),
                "protocol": controls.protocol.currentData()}

    def _finalize_collection_files(self, reason):
        result = self.recorder.stop(reason)
        index_error = ""
        if result is not None and not result.meta_error:
            try:
                self.dataset_store.rebuild_index()
            except OSError as error:
                index_error = str(error)
                logger.exception("样本清单刷新失败")
        return result, index_error

    def finish_recording(self, reason="user_stop", *, notify=True, background=False):
        """UI calls use background=True; synchronous entry retained for scripts/tests."""
        if not self.recorder.active or self._collection_job is not None:
            return None
        self.recording_timer.stop()
        self.waveform_timer.stop()
        self.recorder.seal()  # Close at the button time, not at worker scheduling time.
        self.recorder.preview_queue = None
        if self._preview is not None:
            self._preview.close()
        if background:
            self.collection_bar.stop.setEnabled(False)
            self.collection_bar.start.setEnabled(False)
            self.collection_bar.set_status("正在后台完成原始文件写入…", "warn")
            self.waveform.set_mode("finalizing", "正在完成写盘；热力图继续更新")
            self._collection_job = ("finalize", self._collection_executor.submit(
                self._finalize_collection_files, reason), (reason, notify))
            self.collection_job_timer.start()
            return None
        result, index_error = self._finalize_collection_files(reason)
        self._collection_finalized(result, index_error, reason, notify)
        return result

    def _collection_finalized(self, result, index_error, reason, notify):
        self.last_sample = result
        self.collection_bar.set_recording(False)
        self._show_sample_result(result, index_error)
        if (self._preview is not None and result is not None and not result.meta_error
                and not self._close_after_collection and self.recorder._writer is None):
            self._review_pending = True
            self._replay_cancel = Event()
            self.waveform.set_mode("loading", "原始文件已写完，正在后台读取完整波形…")
            self._collection_job = ("replay", self._collection_executor.submit(
                load_waveform, self.recording_plan, result.duration_s, self._replay_cancel), result.meta_path)
            self.collection_job_timer.start()
            self.collection_bar.set_recording(True)
            self.collection_bar.stop.setEnabled(False)
        self._preview = None
        # 手动输入的新编号在首次录制后也需要加入下拉列表，重启可直接选择。
        self._refresh_identity_choices(self.collection_bar.subject.currentText(),
                                       self.collection_bar.session.currentText())
        self._layout_changed()
        self._refresh_recording_availability()
        event(logger, logging.INFO, "结束采集训练样本", reason=reason,
              status=getattr(result, "status", None), records=getattr(result, "records", None),
              written=getattr(result, "written_records", None),
              missing=list(getattr(result, "missing_block_ids", ())),
              sample=str(result.sample_dir) if result is not None else None)
        if notify and result is not None and result.status != "complete" and not self._close_after_collection:
            QMessageBox.warning(self, "样本未完整保存",
                                "样本已保留但标记为未完成，不会自动进入正常训练集合。\n"
                                f"原因：{result.end_reason}\n目录：{result.sample_dir}")

    def _refresh_waveform(self):
        # Heatmap commits retain their existing scheduling. Never drain a display
        # backlog or take the receive lock from this low-priority timer.
        if (self._preview is None or not self.waveform.isVisible()
                or not self.waveform.live_enabled.isChecked() or self.display_timer.isActive()):
            return
        self.waveform.draw(self._preview.snapshot)
        self.waveform_timer.setInterval(min(1000, max(100, int(self.waveform.last_draw_ms * 50))))

    def _set_live_preview_enabled(self, enabled):
        if self._preview is not None and self.recorder.active and self._collection_job is None:
            self.recorder.preview_queue = self._preview.queue if enabled else None

    def _poll_collection_job(self):
        job = self._collection_job
        if job is None:
            self.collection_job_timer.stop()
            return
        kind, future, context = job
        if not future.done():
            return
        self._collection_job = None
        try:
            value = future.result()
            if kind == "finalize":
                self._collection_finalized(*value, *context)
            elif kind == "replay":
                if value is not None and self.last_sample is not None and self.last_sample.meta_path == context:
                    self.waveform.draw(value, full=True)
                    self.waveform.set_baseline_review(self.last_sample.baseline,
                                                      self.last_sample.activation)
            elif kind == "annotation":
                self._clear_waveform_review()
                self.collection_bar.set_status("接触起止已保存到 meta.json，波形已清空", "ok")
        except Exception as error:
            logger.exception("采集后台任务失败：%s", kind)
            self.collection_bar.set_status(f"{kind} 失败，原始数据保留：{error}", "error")
            if kind == "annotation":
                self.waveform.set_mode("review", f"标注未保存，请重试：{error}")
            elif kind == "replay":
                self.waveform.set_mode("review", f"完整波形读取失败，可暂不标注：{error}")
        self._refresh_recording_availability()
        if self._collection_job is None:
            self.collection_job_timer.stop()
            if self._close_after_collection:
                QTimer.singleShot(0, self.close)

    def _confirm_boundaries(self, start_s, end_s):
        if self._collection_job is not None or not self._review_pending or self.last_sample is None:
            return
        self.waveform.set_mode("saving", "正在保存接触起止…")
        self.collection_bar.mark_valid.setEnabled(False)
        self.collection_bar.mark_void.setEnabled(False)
        self._collection_job = ("annotation", self._collection_executor.submit(
            self.dataset_store.update_annotation, self.last_sample.meta_path, start_s, end_s), None)
        self.collection_job_timer.start()

    def _clear_waveform_review(self):
        self._review_pending = False
        self.waveform.clear()
        self.collection_bar.set_recording(False)
        if self.last_sample is not None:
            self._show_sample_result(self.last_sample)
        self._identity_changed()
        self._layout_changed()
        self._refresh_recording_availability()

    def _defer_boundaries(self):
        if self._collection_job is not None:
            return
        activation = (self.last_sample.activation if self.last_sample else None) or {}
        auto = activation.get("contact_start_s") is not None
        self._clear_waveform_review()
        # 自动起的样本点"暂不标注"即保留自动值，不把人工作为必经步骤。
        self.collection_bar.set_status(
            "原始文件已保存，接触起止保留为自动检测结果" if auto
            else "原始文件已保存，接触起止保持未标注", "ok" if auto else "warn")

    def _show_sample_result(self, result, index_error=""):
        bar = self.collection_bar
        if result is None:
            bar.set_status("结束采集时未能取得样本结果，请检查日志", "error")
            bar.set_sample_state("未知", "error")
            return
        bar.set_stats(result.duration_s, result.records, result.frames_by_block, result.missing_block_ids)
        bar.set_integrity(result.integrity)
        trial = result.sample_dir.name
        if result.status == "complete" and not result.meta_error:
            integrity = result.integrity or {}
            semantic = result.semantic or {}
            quality = integrity.get("status", "pending")
            if semantic.get("status") in LEVELS and LEVELS[semantic["status"]] > LEVELS.get(quality, 0):
                quality = semantic["status"]
            reasons = list(integrity.get("reasons", [])) + list(semantic.get("reasons", []))
            detail = "；".join(reasons[:2])
            activation = result.activation or {}
            region = f" · 区域 {activation.get('region_set') or '-'}（{activation.get('region_count', 0)} 块）"
            start, end = activation.get("contact_start_s"), activation.get("contact_end_s")
            if start is None or end is None:
                tail = " · 待人工确认动作"
            else:
                tail = f" · 已自动标注 {start:.2f}–{end:.2f} 秒"
                if activation.get("open_at_end"):
                    tail += "（结束时仍在接触）"
            bar.set_status(f"已保存 {trial} · {result.duration_s:.1f} 秒 · {QUALITY_NAMES[quality]}"
                           + region + (f" · {detail}" if detail else tail),
                           "error" if quality == "fail" else ("warn" if quality == "warn" else "ok"))
            bar.set_sample_state("不合格" if quality == "fail" else "未判定", "error" if quality == "fail" else "warn",
                                 can_accept=quality != "fail", can_void=True)
        else:
            reasons = []
            if result.meta_error:
                reasons.append(result.meta_error)
            if result.missing_block_ids:
                reasons.append("缺失 BLOCK " + "、".join(map(str, result.missing_block_ids)))
            if result.written_records != result.records:
                reasons.append(f"只写入 {result.written_records}/{result.records} 行")
            if result.errors:
                reasons.append(f"{len(result.errors)} 项数据异常")
            reasons.extend(result.baseline.get("reasons", []))
            bar.set_status(f"未完成 {trial}（{result.end_reason}）：" + "；".join(reasons or ["请检查日志"]), "error")
            bar.set_sample_state("未完成", "error", can_void=result.meta_path is not None)
        bar.status.setToolTip(str(result.sample_dir) + "\n" + "\n".join(result.integrity.get("reasons", [])))
        if index_error:
            bar.set_status(bar.status.text() + f" · index.csv 未刷新：{index_error}", "error")

    def _refresh_recording(self):
        if not self._recording_active():
            self.recording_timer.stop()
            return
        stats = self.recorder.snapshot()
        self.collection_bar.set_stats(stats.duration_s, stats.records, stats.frames_by_block)
        self.collection_bar.set_integrity(stats.integrity)
        # 单块时间空缺继续保留其他块；磁盘已失败时及时结束本段。
        if stats.fatal_error:
            self.finish_recording("write_error", notify=False, background=True)
            return
        baseline = stats.baseline
        phase = baseline.get("status")
        if phase == "failed":
            self.finish_recording("baseline_failed", notify=False, background=True)
            return
        if phase in ("collecting", "processing"):
            remaining = max(0., baseline["window_end_s"] - stats.duration_s)
            message = (f"请勿接触 · 基线采集中，剩余 {remaining:.1f} 秒" if phase == "collecting"
                       else "请勿接触 · 正在检查基线，等待开始动作提示")
            self.collection_bar.set_status(message, "warn")
            self.waveform.message.setText(message)
            return
        plan = self.recording_plan
        detail = (f"录制中 · {plan.subject_id} / {plan.session_id} / {plan.trial_id}"
                  if plan is not None else "录制中")
        if plan is not None:
            detail += f" · 已收 {len(stats.frames_by_block)}/{len(plan.expected_block_ids)} 块"
        if stats.dropped:
            detail += f" · 队列丢弃 {stats.dropped} 行"
        if stats.errors:
            detail += f" · {len(stats.errors)} 项异常（结束时标为未完成）"
        quality = stats.integrity.get("status", "pass")
        if stats.integrity.get("reasons"):
            detail += " · " + stats.integrity["reasons"][0]
        if phase == "ready":
            detail = "可以开始动作 · 本条基线已固定 · " + detail
            self.collection_bar.set_sample_state("动作采集", "ok")
            self.waveform.message.setText("可以开始动作 · 本条基线已固定；停止后人工确认接触起止")
        self.collection_bar.set_status(detail, "error" if quality == "fail" else ("ok" if phase == "ready" else "warn"))

    def _start_recording(self):
        try:
            self.start_recording()
        except (OSError, ValueError) as error:
            logger.exception("未能开始采集")
            QMessageBox.warning(self, "无法开始采集", str(error))

    def mark_sample_accepted(self, accepted):
        """有效样本留在正式目录；作废样本整体回收，避免训练时误读。"""
        if self._recording_active():
            raise ValueError("正在录制，不能标记样本")
        result = self.last_sample
        if result is None or result.meta_path is None or not Path(result.meta_path).exists():
            raise ValueError("没有可标记的已结束样本")
        if accepted:
            self.dataset_store.update_accepted(result.meta_path, accepted)
            self.dataset_store.rebuild_index()
            self.collection_bar.set_sample_state("有效", "ok")
        else:
            archive = self.dataset_store.archive_sample(result.meta_path)
            # 已移动的样本不再作为“本次”操作目标，防止重复作废或标记有效。
            self.last_sample = None
            self._clear_waveform_review()
            self.collection_bar.set_sample_state("已作废", "idle")
            self.collection_bar.set_status("已作废：本次样本已移出正式数据集，可通过“恢复删除”找回", "ok")
            self.collection_bar.setToolTip(f"本次样本回收位置：{archive}")
            self._refresh_trial_preview()

    def _mark_sample(self, accepted):
        try:
            self.mark_sample_accepted(accepted)
        except (OSError, ValueError) as error:
            logger.exception("样本标记失败")
            QMessageBox.warning(self, "样本未标记", str(error))

    def _open_dataset(self):
        try:
            self.dataset_store.root.mkdir(parents=True, exist_ok=True)
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.dataset_store.root))):
                raise OSError(f"无法打开数据集目录：{self.dataset_store.root}")
        except OSError as error:
            logger.exception("打开数据集目录失败")
            QMessageBox.warning(self, "数据集目录", str(error))

    def save_collection_layout(self):
        """Snapshot the actual UI permutation, never its preprocessed sample values."""
        if self._recording_active():
            raise ValueError("正在采集，不能修改采集布局；请先结束采集")
        if self.collection_load_error or self.mask_load_error:
            raise ValueError("配置加载失败，请先修复配置后重启，未覆盖已有文件")
        if self.collection_locked and not self._collection_positions_changed():
            raise ValueError("采集布局已固定；需要修改时先点击“调整采集布局”")
        if self.input_source not in ("hardware", "external", "stopped") or not self.heatmap.auto_layout:
            raise ValueError("请先连接实际皮肤并调整方向；模拟数据不能保存为采集布局")
        specs = self.heatmap.layout_specs
        if self.worker is not None:
            with self.worker.buffer.lock:
                for spec in specs:
                    block = self.worker.buffer.blocks.get(spec.block_id)
                    if block is None or block.values.shape != (spec.rows, spec.cols):
                        raise ValueError("硬件尺寸正在变化，请等待界面更新后重新保存")
        saved = self.collection_store.save(specs, self.sensor_masks, previous=self.collection_layout,
                                          placement_mode=self.heatmap.placement_mode)
        self.collection_layout = saved
        self._refresh_layout_versions()
        self.collection_locked = True
        self._apply_collection_view()
        self._layout_changed()
        self._refresh_recording_availability()
        if self.range_dialog.isVisible():
            self._refresh_range_panel()
        event(logger, logging.INFO, "采集布局已保存并固定", layout_id=saved.layout_id,
              block_ids=list(saved.by_id), path=str(self.collection_store.directory))
        return saved

    def _save_collection_layout(self):
        try:
            self.save_collection_layout()
        except (OSError, ValueError) as error:
            logger.exception("采集布局未保存")
            QMessageBox.warning(self, "采集布局未保存", str(error))

    def _edit_collection_layout(self):
        if self._recording_active():
            return
        if self.collection_layout is None or self.input_source == "demo":
            return
        self.collection_locked = False
        self._layout_changed()

    def _restore_collection_layout(self):
        if self._recording_active() or self.input_source == "demo":
            return
        # 下拉框明确选了其他版本就加载它；否则重新读取 active.json（兼容旧行为）。
        selected = self.controls.layout_version.currentText().strip()
        current = self.collection_layout.layout_id if self.collection_layout else None
        try:
            if selected and selected != current:
                loaded = self.collection_store.load_version(selected)
            else:
                loaded = self.collection_store.load()
                if loaded is None and selected:
                    loaded = self.collection_store.load_version(selected)
            if loaded is None:
                raise ValueError("本地还没有采集布局，请先调整并保存")
            if self.mask_load_error:
                raise ValueError("有效点位配置加载失败，请修复后重启")
            updated = loaded.with_masks(self.sensor_masks)
            changed_ids = {
                block.spec.block_id for block in loaded.blocks
                if not np.array_equal(self.sensor_masks.get(block.spec.block_id, (block.spec.rows, block.spec.cols)),
                                      np.asarray(block.raw_valid_mask))
            }
            updated.save(self.mask_path)
            # 调用后把该版本设为活动布局，下次启动继续使用它。
            self.collection_store.set_active(loaded.layout_id)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "采集布局未恢复", str(error))
            return
        self.collection_layout = loaded
        self.collection_load_error = ""
        self.sensor_masks = updated
        self.heatmap.set_sensor_masks(updated)
        if changed_ids:
            self.pending_live_info = None
            self.live_info_state = None
            if self.worker is not None:
                for block_id in changed_ids:
                    self.worker.buffer.set_sensor_masks(updated, block_id)
                self._request_live_update()
            if self.display_values is not None and not self.raw_adc:
                self.display_values = {key: value for key, value in self.display_values.items() if key not in changed_ids}
            if not self.raw_adc:
                self.controls.calibration_progress.setValue(0)
                self.controls.calibration_status.setText("已恢复有效点位；变更的皮肤块需重新标定")
                self.controls.calibration_details.hide()
        self.collection_locked = True
        self._apply_collection_view()
        frame = self.current_frame if self.current_frame is not None else Frame(())
        self._display_frame(frame, self.display_values)
        self._layout_changed()
        self._refresh_layout_versions()
        self._refresh_recording_availability()
        self._update_collection_status()
        if self.range_dialog.isVisible():
            self._refresh_range_panel()
        event(logger, logging.INFO, "调用采集布局", layout_id=loaded.layout_id,
              changed_blocks=sorted(changed_ids))

    def _apply_collection_view(self):
        layout = self.collection_layout
        known = layout.by_id
        orientations = {key: block.orientation for key, block in known.items()}
        for spec in self.heatmap.layout_specs:
            saved = known.get(spec.block_id)
            if saved is None or (spec.rows, spec.cols) != (saved.spec.rows, saved.spec.cols):
                orientations[spec.block_id] = BlockOrientation()
        self.heatmap.apply_collection_preset(
            layout.placement_mode, orientations, layout.positions, tuple(block.spec for block in layout.blocks))

    def _prepare_collection_directions(self, blocks):
        if not self.collection_locked or self.input_source == "demo":
            return
        known = self.collection_layout.by_id
        for block in blocks:
            saved = known.get(block.block_id)
            if saved is not None and block.values.shape == (saved.spec.rows, saved.spec.cols):
                self.heatmap.orientations[block.block_id] = saved.orientation
            else:
                # A changed device must not be displayed as if its old mapping were verified.
                self.heatmap.orientations[block.block_id] = BlockOrientation()

    def _orientation_target_changed(self, *_):
        block_id = self.controls.orientation_block.currentData()
        if block_id in self.heatmap.items:
            if self.heatmap.selected is None or self.heatmap.selected[0] != block_id:
                self.heatmap.select_sensor(self.heatmap.first_sensor(block_id))

    def _edit_sensor_mask(self):
        if self.collection_locked:
            return
        block_id = self.controls.orientation_block.currentData()
        if block_id not in self.heatmap.items:
            return
        spec = self.heatmap.items[block_id].spec
        shape = (spec.rows, spec.cols)
        dialog = SensorMaskDialog(spec, self.sensor_masks.get(block_id, shape), self,
                                  mismatch=self.sensor_masks.mismatched(block_id, shape), raw_adc=self.raw_adc)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            self.apply_sensor_mask(block_id, dialog.raw_mask())
        except (OSError, ValueError) as error:
            logger.exception("保存有效点位失败 block_id=%s", block_id)
            QMessageBox.warning(self, "点位未保存", str(error))

    def apply_sensor_mask(self, block_id, mask):
        """Persist before committing to worker/view, on the GUI thread."""
        if self._recording_active():
            raise ValueError("正在采集，不能修改有效点位；请先结束采集")
        if self.collection_locked:
            raise ValueError("采集布局已固定，请先点击“调整采集布局”")
        if self.mask_load_error:
            raise ValueError(f"原点位配置加载失败，未覆盖原文件。请先修复配置后重启：\n{self.mask_path}")
        item = self.heatmap.items.get(block_id)
        if item is None or np.asarray(mask).shape != (item.spec.rows, item.spec.cols):
            raise ValueError("编辑期间皮肤块尺寸或连接状态已变化，请重新打开点位编辑。")
        # The editor's nested event loop keeps ingestion running. Check the
        # latest worker shape as well, even before its next GUI snapshot.
        if self.worker is not None:
            with self.worker.buffer.lock:
                block = self.worker.buffer.blocks.get(block_id)
                if block is not None and block.values.shape != np.asarray(mask).shape:
                    raise ValueError("硬件尺寸已变化，请稍后重新编辑点位。")
        updated = self.sensor_masks.with_mask(block_id, mask)
        changed = not np.array_equal(self.sensor_masks.get(block_id, np.asarray(mask).shape), mask)
        updated.save(self.mask_path)
        self.sensor_masks = updated
        if changed:
            self.pending_live_info = None
            self.live_info_state = None
            if self.worker is not None:
                self.worker.buffer.set_sensor_masks(updated, block_id)
                self._request_live_update()
            if self.display_values is not None and not self.raw_adc:
                self.display_values = {key: value for key, value in self.display_values.items() if key != block_id}
            if not self.raw_adc:
                self.controls.calibration_progress.setValue(0)
                self.controls.calibration_status.setText(
                    f"BLOCK {block_id:02d} 点位已更新，请保持无按压，该块重新自动标定（约3秒）")
                self.controls.calibration_details.hide()
        elif self.worker is not None:
            # Same effective mask requires no recalibration.
            self.worker.buffer.set_sensor_masks(updated, block_id, recalibrate=False)
        self.heatmap.set_sensor_masks(updated)
        if self.current_frame is not None:
            self._display_frame(self.current_frame, self.display_values)
        event(logger, logging.INFO, "有效点位已保存", block_id=block_id,
              shape=np.asarray(mask).shape, valid=int(np.asarray(mask).sum()), path=str(self.mask_path))

    def _orient_block(self, action):
        if self.collection_locked or self._recording_active():
            return
        block_id = self.controls.orientation_block.currentData()
        if block_id not in self.heatmap.items or not self.heatmap.auto_layout:
            return
        self._orientation_target_changed()
        orientation = self.heatmap.orientations.get(block_id, BlockOrientation())
        if action in ("left", "right"):
            orientation = orientation.turned(1 if action == "left" else -1)
        elif action == "reset":
            orientation = BlockOrientation()
        else:
            orientation = orientation.mirrored(action)
        self.heatmap.set_orientation(block_id, orientation)

    def present_frame(self, frame: Frame) -> None:
        """Feed a received ADC frame on the GUI thread; no layout setup needed.

        Stop the demo before accepting external data so mock frames cannot
        overwrite it. Re-enter the demo explicitly with its play/preset controls.
        """
        self.timer.stop()
        self.input_source = "external"
        self.source_badge.setText("ADC 数据输入")
        self.controls.play.setText("返回演示")
        self._display_frame(frame)

    def _display_frame(self, frame: Frame, display_values=None, *, changed_ids=None, refresh_statistics=True):
        layout_blocks = tuple(self.live_blocks.values()) if self.input_source in ("hardware", "stopped") else None
        self._prepare_collection_directions(layout_blocks if layout_blocks is not None else frame.blocks)
        # Cache before set_frame: the heatmap re-emits the selected reading
        # while refreshing, and the detail panel reads this cache.
        self.display_values = display_values
        self.heatmap.set_frame(frame, display_values, layout_blocks,
                               self.live_missing_counts if layout_blocks is not None else None,
                               changed_ids=changed_ids)
        self.current_frame = frame
        self._update_collection_status()
        if refresh_statistics:
            self._refresh_statistics()
        if self.controls.auto_levels.isChecked():
            self._update_scale()

    def _refresh_statistics(self):
        # Not-ready points and empty cells are NaN: skip them in every statistic.
        arrays = self._active_arrays()
        values = np.concatenate([array.ravel() for array in arrays]) if arrays else np.array([])
        finite = values[np.isfinite(values)] if values.size else values
        for widget, value in ((self.min_label, f"{finite.min():.0f}" if finite.size else "—"),
                              (self.max_label, f"{finite.max():.0f}" if finite.size else "—"),
                              (self.mean_label, f"{finite.mean():.1f}" if finite.size else "—")):
            widget.setText(value)
        self._update_status()

    def _active_arrays(self):
        arrays = ({b.block_id: b.values for b in self.current_frame.blocks} if self.current_frame else {}) if self.display_values is None else self.display_values
        result = []
        for key, array in arrays.items():
            active = array[self.sensor_masks.get(key, array.shape)]
            if active.size:
                result.append(active)
        return result

    def advance_demo(self):
        self.sequence += 1
        self._display_frame(generate_frame(self.source_specs, self.sequence, self.controls.pattern.currentText()))

    def _reset_demo(self, *_):
        if self.worker is not None:
            return
        self.input_source = "demo"
        self._set_unit("ADC")
        self.source_badge.setText("模拟预览")
        self.controls.play.setText("暂停演示" if self.timer.isActive() else "继续演示")
        self.sequence = 0
        self._display_frame(generate_frame(self.source_specs, 0, self.controls.pattern.currentText()))

    def toggle_play(self):
        if self.worker is not None or not self.controls.demo_toggle.isChecked():
            return
        if self.input_source != "demo":
            self._reset_demo()
        if self.timer.isActive():
            self.timer.stop()
        else:
            self.timer.start()
        self.controls.play.setText("暂停演示" if self.timer.isActive() else "继续演示")
        self._update_status()

    def step_demo(self):
        if self.worker is not None or not self.controls.demo_toggle.isChecked():
            return
        if self.input_source != "demo":
            self._reset_demo()
        if self.timer.isActive():
            self.toggle_play()
        self.advance_demo()

    def _preset_changed(self, index):
        self.source_specs = demo_specs(index)
        self._reset_demo()

    def _low_changed(self, value):
        if value >= self.controls.high.value():
            self.controls.low.setValue(self.controls.high.value() - 1)
        self._update_scale()

    def _high_changed(self, value):
        if value <= self.controls.low.value():
            self.controls.high.setValue(self.controls.low.value() + 1)
        self._update_scale()

    def _auto_changed(self, enabled):
        self.controls.low.setEnabled(not enabled)
        self.controls.high.setEnabled(not enabled)
        self._update_scale()

    def _update_scale(self, *_):
        low, high = self.controls.low.value(), self.controls.high.value()
        arrays = self._active_arrays()
        if self.controls.auto_levels.isChecked() and arrays:
            parts = [part for part in (array[np.isfinite(array)] for array in arrays) if part.size]
            if parts:
                low = min(float(part.min()) for part in parts)
                high = max(float(part.max()) for part in parts)
                if low == high:
                    low, high = max(0, low - 1), min(4095, high + 1)
        self.heatmap.set_scale(ColorScale(low, high, self.controls.palette.currentText()))

    def _update_status(self):
        count = len(self.current_frame.blocks) if self.current_frame else 0
        sequence = self.current_frame.sequence if self.current_frame else 0
        state = "演示运行中 · 目标 20 Hz" if self.timer.isActive() else "演示已暂停"
        if self.input_source == "external":
            state = "ADC 数据输入"
        elif self.input_source == "idle":
            state = "未连接硬件"
        elif self.input_source == "hardware":
            if self.raw_adc:
                state = "实时原始 ADC · 不校准 / 不过滤"
            elif self.preprocess is None:
                state = "实时采集"
            elif self.preprocess.ready:
                state = "实时采集"
            else:
                state = f"自动标定 {self.preprocess.progress}%"
            if self.last_scan and not self.last_scan.complete:
                state += " · 本轮缺块"
        elif self.input_source == "stopped":
            state = "采集已停止 · 当前画面非实时"
        coverage = f"本轮更新 {count}/{len(self.live_blocks)} 块" if self.input_source == "hardware" else f"显示 {count} 块"
        self.status.setText(f"  {state}     |     帧 {sequence:06d}     |     {coverage}     |     {self.unit}")

    def _hovered(self, reading: SensorReading | None):
        if reading is None:
            self.hover_label.setText("单击选点，按住皮肤块拖动；橙色虚线表示本块暂未更新。")
        else:
            value = "自动标定中或无显示数据" if reading.value is None else f"{reading.value:g} {self.unit}"
            if self.heatmap.items[reading.block_id].stale:
                value = "本块暂未更新（非实时）"
            self.hover_label.setText(f"BLOCK {reading.block_id:02d}   /   原始行 {reading.row + 1} · 列 {reading.col + 1}   /   {value}")

    def _selected(self, reading: SensorReading | None):
        if reading is not None:
            combo = self.controls.orientation_block
            index = combo.findData(reading.block_id)
            if index >= 0 and index != combo.currentIndex():
                with QSignalBlocker(combo):
                    combo.setCurrentIndex(index)
        self.selected_label.setText("—" if reading is None or reading.value is None else f"{reading.value:g}")
        if reading is None:
            self.selected_detail.setText("尚未选点    ·    拖动皮肤块移动 / 拖动空白平移 / 滚轮缩放 / F 适应窗口")
        else:
            self.selected_detail.setText(f"已锁定 BLOCK {reading.block_id:02d} · 原始行 {reading.row + 1} / 列 {reading.col + 1}    ·    单击其他方块切换，单击空白取消")
            self._show_selected_detail(reading)

    def _show_selected_detail(self, reading: SensorReading):
        # 原始 ADC 与基线来自点击时刻的快照；显示值按当前归一化模式裁剪。
        if self.heatmap.frame is None or not self._at_sensor(reading):
            return
        raw = next((b for b in self.heatmap.frame.blocks if b.block_id == reading.block_id), None)
        state = self.preprocess
        if raw is None or state is None:
            return
        parts = [f"BLOCK {reading.block_id:02d} · 行 {reading.row + 1}/列 {reading.col + 1}",
                 f"原始 ADC {int(raw.values[reading.row, reading.col])}"]
        shown = (self.display_values or {}).get(reading.block_id)
        shown = None if shown is None else float(shown[reading.row, reading.col])
        baseline = state.baselines.get(reading.block_id)
        base = None if baseline is None else float(baseline[reading.row, reading.col])
        if state.norm == "none":
            if shown is not None and np.isfinite(shown):
                parts.append(f"{'滤波' if state.filter_enabled else 'ADC'} {shown:.1f}")
        else:
            if base is not None and np.isfinite(base):
                parts.append(f"基线 {base:.1f}")
            if shown is not None and np.isfinite(shown):
                parts.append(f"偏差 {shown:.1f}" if state.norm == "A" else f"归一 {shown:.2f}")
        if len(parts) > 2:
            self.selected_detail.setText("   ".join(parts))

    def _at_sensor(self, reading):
        block = next((b for b in self.heatmap.frame.blocks if b.block_id == reading.block_id), None)
        return block is not None and reading.row < block.values.shape[0] and reading.col < block.values.shape[1]

    def _set_unit(self, unit):
        if self.unit == unit:
            return
        self.unit = unit
        self.heatmap.set_unit(unit)
        for widget, text in ((self.min_title, "最小值"), (self.max_title, "最大值"),
                             (self.mean_title, "平均值"), (self.selected_title, "选中传感器")):
            widget.setText(f"{text} / {unit}")

    def _refresh_ports(self):
        previous = self.controls.port.currentData()
        self.controls.port.clear()
        try:
            for name, description in available_ports():
                self.controls.port.addItem(f"{name} · {description}", name)
            event(logger, logging.INFO, "刷新系统串口列表",
                  ports=[self.controls.port.itemText(i) for i in range(self.controls.port.count())])
        except Exception as error:
            logger.exception("串口枚举失败")
            self.controls.connection_status.setText(f"串口枚举失败：{error}")
        if previous:
            index = self.controls.port.findData(previous)
            if index >= 0:
                self.controls.port.setCurrentIndex(index)
        if not self.controls.port.count():
            self.controls.connection_status.setText("未发现串口，请接入 USB-RS485 后刷新")

    def _toggle_demo(self, enabled):
        if self.worker is not None or self._recording_active():
            return
        self.reception_bar.set_idle("模拟模式 · 不统计接收" if enabled else "未连接硬件")
        self.pending_live_info = None
        self.live_info_state = None
        self.controls.demo_panel.setVisible(enabled)
        self.controls.filter_toggle.setEnabled(not enabled and not self.raw_adc)
        self.controls.recalibrate.setEnabled(False)
        self.controls.export_baseline.setEnabled(False)
        self.preprocess = None
        self.live_blocks.clear()
        self.live_missing_counts = None
        self.controls.calibration_progress.setValue(0)
        self.controls.calibration_details.hide()
        if enabled:
            self.controls.calibration_status.setText("模拟绘图测试，不使用硬件基线")
            self._reset_demo()
            self.timer.start()
        else:
            self.timer.stop()
            self.input_source = "idle"
            self.source_badge.setText("等待连接硬件")
            self.controls.calibration_status.setText("收到首帧立即绘图，无需校准。" if self.raw_adc else
                                                     "连接后保持无按压，约3秒自动标定完成")
            self._display_frame(Frame(()))
        self._refresh_recording_availability()

    def _connect_hardware(self):
        if self.worker is not None:
            logger.info("用户点击断开硬件")
            # A disconnect ends the open sample first: the CSV boundary must not
            # outlive the data source, and the writer has to drain before restart.
            if self._recording_active():
                self.finish_recording("disconnect", notify=False, background=True)
            self.collection_bar.start.setEnabled(False)
            self.pending_live_info = None
            self.accept_scans = False
            self.worker.stop()
            self.reception_timer.stop()
            self.reception_bar.set_idle("采集已停止")
            self.controls.connect_button.setEnabled(False)
            self.controls.connection_status.setText("正在停止采集并释放串口…")
            self.source_badge.setText("停止中 · 画面非实时")
            return
        port = self.controls.port.currentData()
        if not port:
            logger.warning("连接请求未选择有效串口")
            self.controls.connection_status.setText("请先连接 USB-RS485、刷新并选择串口")
            return
        event(logger, logging.INFO, "用户点击连接并显示原始ADC" if self.raw_adc else "用户点击连接并校准", port=port,
              device=self.controls.port.currentText(),
              baud=self.controls.baudrate.currentData(),
              mode=self.controls.receive_mode.currentData(), protocol=self.controls.protocol.currentData())
        self.last_gui_tick = None
        self.last_gui_log = perf_counter()
        self.gui_refreshes = 0
        self.gui_update_times.clear()
        self.gui_sample_ages.clear()
        self.pending_live_info = None
        self.live_info_state = None
        self.controls.demo_toggle.setChecked(False)
        self.timer.stop()
        direction = self.preprocess.direction if self.preprocess is not None else -1
        self.preprocess = None
        self.live_blocks.clear()
        self.live_missing_counts = None
        self.last_scan = None
        self.input_source = "hardware"
        self.controls.auto_levels.setChecked(False)
        self.controls.palette.setCurrentText("蓝青黄红" if self.raw_adc else "浅红深红")
        if self.raw_adc:
            self._set_unit("ADC")
            self.controls.low.setValue(0)
            self.controls.high.setValue(4095)
        else:
            self.controls.normalize.setEnabled(True)
            self.controls.norm_mode.setEnabled(self.controls.normalize.isChecked())
            self._norm_applied()
        self.controls.calibration_progress.setValue(0)
        self.controls.calibration_status.setText("等待原始 ADC，收到首帧立即绘图" if self.raw_adc else "检测设备中，请保持无按压，约3秒自动标定")
        self.controls.calibration_details.hide()
        self.source_badge.setText("连接并检测硬件")
        self._display_frame(Frame(()), {})
        # 新连接从空量程开始，工作表按布局/场次重新创建。
        self._range_file_path = None
        self._range_file_key = None
        self._range_saved_revision = -1
        self.worker = SerialWorker(port, self, mode=self.controls.receive_mode.currentData(),
                                   direction=direction,
                                   protocol=self.controls.protocol.currentData(),
                                   baudrate=self.controls.baudrate.currentData(),
                                   raw_adc=self.raw_adc, norm=self._active_norm(),
                                   filter_enabled=self.controls.filter_toggle.isChecked())
        self.worker.buffer.set_sensor_masks(self.sensor_masks)
        # Raw blocks are offered to the recorder before any display preprocessing.
        self.attach_recording_sink(self.worker.buffer)
        self.worker.status_changed.connect(self._serial_status)
        self.worker.failed.connect(self._serial_failed)
        self.worker.data_ready.connect(self._request_live_update, Qt.ConnectionType.QueuedConnection)
        self.worker.finished.connect(self._worker_finished)
        self.accept_scans = True
        self.reception_bar.set_counts({})
        self.reception_timer.start()
        self.controls.connect_button.setText("断开硬件")
        for widget in (self.controls.port, self.controls.refresh_ports, self.controls.demo_toggle,
                       self.controls.receive_mode, self.controls.protocol, self.controls.baudrate):
            widget.setEnabled(False)
        self.worker.start()
        self._refresh_recording_availability()

    @Slot()
    def _request_live_update(self):
        sender = self.sender()
        if isinstance(sender, SerialWorker) and sender is not self.worker:
            return
        if not self.accept_scans or self.worker is None or self.display_timer.isActive():
            return
        # perf_counter, not monotonic: this budget is sub-10 ms and would be
        # quantized to the ~15.6 ms Windows system tick by the coarse clock.
        remaining = 0 if self.last_gui_tick is None else DISPLAY_INTERVAL_MS - (perf_counter() - self.last_gui_tick) * 1000
        self.display_timer.start(max(0, ceil(remaining)))

    def _refresh_reception_rate(self):
        if self.accept_scans and self.worker is not None:
            self.reception_bar.set_counts(self.worker.buffer.reception_counts())

    def _flush_live(self):
        self.display_timer.stop()
        if self.accept_scans and self.worker is not None:
            now = perf_counter()
            self.worker.acknowledge_update()
            snapshot = self.worker.buffer.take()
            if snapshot is not None:
                previous_sequence = self.current_frame.sequence if self.current_frame else 0
                self._consume_scan(snapshot.scan, snapshot)
                finished = perf_counter()
                self.last_gui_tick = now
                self.gui_update_times.append((finished - now) * 1000)
                if snapshot.received_blocks > previous_sequence:
                    self.gui_sample_ages.append(max(0., finished - snapshot.latest_received_at) * 1000)
                self.gui_refreshes += 1
            if now - self.last_gui_log >= 5:
                state = self.preprocess
                event(logger, logging.INFO, "界面刷新统计", rendered_snapshots=self.gui_refreshes,
                      display_mode="raw_adc" if self.raw_adc else "preprocessed",
                      sequence=self.current_frame.sequence if self.current_frame else 0,
                      preprocess_ready=state.ready if state else None,
                      preprocess_progress=state.progress if state else None,
                      preprocess_norm=state.norm if state else None,
                      calibration_samples=dict(state.samples) if state else None,
                      update_ms_p95=round(float(np.percentile(self.gui_update_times, 95)), 3) if self.gui_update_times else None,
                      update_ms_max=round(max(self.gui_update_times), 3) if self.gui_update_times else None,
                      latest_sample_age_ms_p95=round(float(np.percentile(self.gui_sample_ages, 95)), 3) if self.gui_sample_ages else None)
                self.last_gui_log = now
                self.gui_update_times.clear()
                self.gui_sample_ages.clear()

    @Slot(object)
    def _receive_scan(self, scan):
        if self.accept_scans:
            self._consume_scan(scan)

    def _consume_scan(self, scan: Scan, snapshot=None):
        self.last_scan = scan
        self.input_source = "hardware"
        changed_ids = None
        if snapshot is None:
            # Direct injection without a worker: no preprocessing chain exists,
            # so the raw frame is displayed as-is.
            self.live_missing_counts = None
            self.live_blocks = {key: block for key, block in self.live_blocks.items() if key in scan.expected_ids}
            self.live_blocks.update({block.block_id: block for block in scan.frame.blocks})
            self._set_unit("ADC")
            values = None
            state = (scan.expected_ids, tuple(b.block_id for b in scan.frame.blocks), bool(scan.protocol_errors))
        else:
            self.live_blocks = {block.block_id: block for block in snapshot.layout_blocks}
            self.live_missing_counts = snapshot.missing_counts
            self.preprocess = snapshot.preprocess
            values = snapshot.display_values
            previous = self.display_values or {}
            changed_ids = {key for key in previous.keys() | values.keys()
                           if previous.get(key) is not values.get(key)}
            # Preprocessing/device/missing state transitions remain immediate;
            # continuously changing rates and statistics can update at 5 Hz.
            state = (scan.expected_ids,
                     tuple(b.block_id for b in scan.frame.blocks),
                     tuple(sorted(snapshot.missing_counts.items())),
                     snapshot.preprocess.ready, snapshot.preprocess.progress,
                     snapshot.preprocess.norm, snapshot.preprocess.direction,
                     snapshot.preprocess.filter_enabled,
                     tuple(sorted(snapshot.preprocess.samples.items())),
                     snapshot.preprocess.baseline_issue,
                     snapshot.preprocess.baseline_warning,
                     bool(scan.protocol_errors))
        refresh_info = snapshot is None or state != self.live_info_state
        self.live_info_state = state
        self.pending_live_info = (scan, snapshot)
        if refresh_info:
            self._update_live_info(scan, snapshot)
            self.pending_live_info = None
        self._display_frame(scan.frame, values, changed_ids=changed_ids, refresh_statistics=refresh_info)

    def _flush_live_info(self):
        if self.pending_live_info is not None and self.input_source == "hardware":
            scan, snapshot = self.pending_live_info
            self.pending_live_info = None
            self._update_live_info(scan, snapshot)
            self._refresh_statistics()
        if self.range_dialog.isVisible():
            self._refresh_range_panel()

    def _update_live_info(self, scan, snapshot):
        state = snapshot.preprocess if snapshot is not None else None
        if self.raw_adc:
            self.controls.calibration_status.setText("直接显示原始 ADC · 不扣基线 · 不过滤跳变")
            self.source_badge.setText("实时原始 ADC")
        elif state is not None:
            self._set_unit({"B": "归一化", "A": "ΔADC", "none": "ADC"}[state.norm])
            self.controls.calibration_progress.setValue(state.progress)
            pending = {key: count for key, count in sorted(state.samples.items()) if count < state.target}
            self.controls.calibration_status.setText(state.message)
            if state.ready or not pending:
                self.controls.calibration_progress.setToolTip("")
                self.controls.calibration_details.hide()
                self.controls.calibration_details.setToolTip("")
            else:
                self.controls.calibration_progress.setToolTip(
                    f"标定样本最少 {min(state.samples.values())}/{state.target}（标定后固定基线）")
                # 闸门拒绝时直接显示原因，避免操作员把“标定未通过”误读成“还在等数据”。
                self.controls.calibration_details.setText(
                    state.baseline_issue if state.baseline_issue else " · ".join(
                        f"BLOCK {key:02d} {count}/{state.target}" for key, count in pending.items()))
                self.controls.calibration_details.setToolTip("标定完成后基线固定；需重新校准时，松开所有皮肤块并点击“重置滤波与基线”")
                self.controls.calibration_details.setVisible(True)
            self.controls.recalibrate.setEnabled(True)
            self.controls.export_baseline.setEnabled(True)
            if state.baseline_issue:
                self.source_badge.setText("标定未通过 · 见左侧提示")
            else:
                self.source_badge.setText("实时按压热力图" if state.ready else f"自动标定 {state.progress}%")
        missing = sorted(set(scan.expected_ids) - {b.block_id for b in scan.frame.blocks})
        if not scan.frame.blocks:
            self.source_badge.setText("等待数据 · 画面非实时")
        detail = f"本轮 {scan.elapsed:.2f} 秒 · {len(scan.frame.blocks)}/{len(scan.expected_ids)} 块"
        if snapshot is not None:
            detail = f"累计 {snapshot.received_blocks} 个 BLOCK · 帧率见热力图上方"
        if missing:
            detail += " · 缺失 " + ",".join(map(str, missing))
        if scan.protocol_errors:
            detail += f" · 累计协议错误 {scan.protocol_errors}"
        self.controls.connection_status.setText(detail)

    @Slot(str)
    def _serial_status(self, message):
        logger.info("采集状态：%s", message)
        if self.accept_scans:
            self.controls.connection_status.setText(message)

    @Slot(str)
    def _serial_failed(self, message):
        if self._recording_active():
            self.finish_recording("disconnect", notify=False, background=True)
        self.accept_scans = False
        self.display_timer.stop()
        self.reception_timer.stop()
        self.reception_bar.set_idle("接收中断")
        self.pending_live_info = None
        logger.error("采集失败通知：%s", message)
        self.controls.connection_status.setText(message)
        self.source_badge.setText("采集失败 · 画面非实时")
        self._refresh_recording_availability()

    @Slot()
    def _worker_finished(self):
        # The worker is gone: close the sample so the writer drains and meta.json
        # records why the recording ended instead of leaving it "recording".
        if self._recording_active():
            self.finish_recording("disconnect", notify=False, background=True)
        self.reception_timer.stop()
        self.reception_bar.set_idle("采集已停止")
        self._flush_live()
        self._flush_live_info()
        worker = self.worker
        self.worker = None
        self.accept_scans = False
        self.display_timer.stop()
        self.input_source = "stopped"
        self.source_badge.setText("已断开 · 画面非实时")
        self.controls.connect_button.setEnabled(True)
        self.controls.connect_button.setText("连接并显示" if self.raw_adc else "连接并校准")
        for widget in (self.controls.port, self.controls.refresh_ports, self.controls.demo_toggle,
                       self.controls.receive_mode, self.controls.protocol, self.controls.baudrate):
            widget.setEnabled(True)
        self.controls.recalibrate.setEnabled(False)
        self.controls.export_baseline.setEnabled(False)
        if not self.raw_adc:
            self.controls.normalize.setEnabled(False)
            self.controls.norm_mode.setEnabled(False)
        self.controls.calibration_status.setText("已断开；下次连接直接显示原始 ADC" if self.raw_adc else "已断开；下次连接将重新自动标定")
        self.controls.calibration_details.hide()
        self._update_status()
        self._refresh_recording_availability()
        if worker:
            worker.deleteLater()
        if self.close_when_stopped:
            self.close()

    def _recalibrate(self):
        if self.raw_adc:
            return
        self.pending_live_info = None
        self.live_info_state = None
        logger.info("用户点击重置滤波与基线")
        if self.worker is not None:
            self.worker.buffer.reset_preprocessing()
            self._request_live_update()
        self.preprocess = None
        self.controls.calibration_progress.setValue(0)
        self.controls.calibration_progress.setToolTip("")
        self.controls.calibration_details.hide()
        self.controls.calibration_status.setText("请松开传感器，重新采集约3秒无按压样本")
        self.source_badge.setText("自动标定 0%")
        if self.current_frame:
            self._display_frame(self.current_frame, {})

    def _export_baseline(self):
        """Write the retained calibration batches to sensor_test/data/."""
        if self.raw_adc or self.worker is None:
            self.collection_bar.set_status("原始 ADC 模式或未连接，没有可导出的基线", "warn")
            return
        payload = self.worker.buffer.baseline_export()
        if not payload:
            self.collection_bar.set_status(
                "还没有可导出的基线样本；请保持无接触完成一次基线校准", "warn")
            return
        path = default_export_dir() / f"baseline_{datetime.now():%Y%m%d-%H%M%S}.csv"
        try:
            rows = write_baseline_csv(path, payload)
        except OSError as error:
            logger.exception("导出基线校准失败")
            self.collection_bar.set_status(f"导出基线失败：{error}", "error")
            return
        self.collection_bar.set_status(
            f"基线已导出：{path.name}（{len(payload)} 块 / {rows} 行）· 双击 scripts/run_show_baseline.bat 查看", "ok")
        event(logger, logging.INFO, "导出基线校准", path=str(path),
              blocks=len(payload), rows=rows)

    def _range_snapshot(self):
        if self.raw_adc or self.worker is None:
            return None
        return self.worker.buffer.range_snapshot()

    def _show_range_dialog(self):
        if self.raw_adc:
            return
        self._refresh_range_panel()
        self.range_dialog.show()
        self.range_dialog.raise_()
        self.range_dialog.activateWindow()

    def _range_for_layout(self, snapshot):
        """只保留当前画布包含的块；画布为空时保留全部已连接块。"""
        specs = self.heatmap.layout_specs
        if not specs:
            return snapshot
        allowed = {spec.block_id for spec in specs}
        cells = tuple(cell for cell in snapshot.cells if cell.block_id in allowed)
        return replace(snapshot, cells=cells)

    def _refresh_range_panel(self):
        """把锁内快照和显示坐标映射推给面板；只在面板展开时调用。"""
        snapshot = self._range_snapshot()
        if snapshot is None:
            self.range_panel.set_status("原始 ADC 模式或未连接，不记录量程")
            return
        snapshot = self._range_for_layout(snapshot)
        self.range_panel.update_snapshot(snapshot, display_mapping_from_specs(self.heatmap.layout_specs))

    def _export_range(self):
        snapshot = self._range_snapshot()
        if snapshot is None:
            self.range_panel.set_status("未连接，无法导出量程")
            return
        snapshot = self._range_for_layout(snapshot)
        if not any(cell.rest_frames or cell.press_frames for cell in snapshot.cells):
            self.range_panel.set_status("还没有量程数据；请保持无接触并按压传感器")
            return
        mapping = display_mapping_from_specs(self.heatmap.layout_specs)
        coordinates = "display" if mapping else "raw"
        extra = {
            "layout_id": self.collection_layout.layout_id if self.collection_layout else None,
            "subject_id": self.collection_bar.subject.currentText().strip(),
            "session_id": self.collection_bar.session.currentText().strip(),
        }
        if self._range_merge_target is not None:
            # 这张表是合并来的，导出就更新它本身，不另建一张新表。
            try:
                csv_path, json_path = update_range_file(
                    snapshot, mapping, self._range_merge_target,
                    coordinates=coordinates, extra=extra)
            except OSError as error:
                logger.exception("更新量程旧表失败")
                self.range_panel.set_status(f"更新旧表失败：{error}")
                return
            self._range_saved_revision = snapshot.revision
            self.range_panel.set_status(
                f"已更新旧表：{csv_path.name}（{len(snapshot.cells)} 点）")
            self.collection_bar.set_status(f"量程已更新：{csv_path.name}", "ok")
            event(logger, logging.INFO, "更新量程旧表", csv=str(csv_path),
                  json=str(json_path) if json_path else None,
                  cells=len(snapshot.cells), confirmed=snapshot.confirmed)
            return
        try:
            csv_path, json_path = write_range_report(
                snapshot, mapping, output_dir=default_range_output_dir(),
                coordinates=coordinates, extra=extra)
        except OSError as error:
            logger.exception("导出量程失败")
            self.range_panel.set_status(f"导出量程失败：{error}")
            return
        self._range_saved_revision = snapshot.revision
        self.range_panel.set_status(f"量程已导出：{csv_path.name}（{len(snapshot.cells)} 点）")
        self.collection_bar.set_status(f"量程已导出：{csv_path.name}", "ok")
        event(logger, logging.INFO, "导出量程记录", csv=str(csv_path), json=str(json_path),
              cells=len(snapshot.cells), confirmed=snapshot.confirmed)

    def _merge_range_table(self):
        """把旧量程 CSV 里本次没测到的点补进来；已实测的点保持不动。"""
        if self.worker is None or self.raw_adc:
            self.range_panel.set_status("未连接，无法合并旧表")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "合并旧量程表", str(default_range_data_dir()),
            "量程 CSV (*.csv);;所有文件 (*)")
        if not path:
            return
        try:
            rows = read_range_rows(path)
        except OSError as error:
            logger.exception("读取旧量程表失败")
            self.range_panel.set_status(f"读取旧表失败：{error}")
            return
        # 旧表行列为显示坐标，回填前必须换回硬件原始行列。
        inverted = invert_mapping(display_mapping_from_specs(self.heatmap.layout_specs))
        filled = kept = skipped = 0
        for (block_id, row, col), values in rows.items():
            raw_row, raw_col = inverted.get(block_id, {}).get((row, col), (row, col))
            u, l = values["no_contact_max"], values["press_min"]
            if u is None or l is None:
                skipped += 1  # 旧表也只有无接触最大值，没有可回填的量程
                continue
            if self.worker.buffer.range_restore_point(block_id, raw_row, raw_col, u, l):
                filled += 1
            else:
                kept += 1  # 本次已有实测值，或该点不在当前布局/掩码内
        adopted = self._adopt_range_table(Path(path))
        # 记下合并结果的归属文件：之后“导出量程”只更新它，不再新建新表。
        self._range_merge_target = adopted or Path(path)
        self._range_saved_revision = -1  # 让下一次自动保存把回填值写进工作表
        self._refresh_range_panel()
        self._autosave_range()
        suffix = f" · 工作表已接替为 {adopted.name}" if adopted is not None else ""
        self.range_panel.set_status(
            f"已合并 {Path(path).name}：回填 {filled} 点 · 保留本次实测 {kept} 点 · "
            f"旧表无 L 跳过 {skipped} 点{suffix} · 导出将更新此表")
        event(logger, logging.INFO, "合并旧量程表", path=str(path), filled=filled,
              kept=kept, skipped=skipped, target=str(self._range_merge_target))

    def _range_identity(self):
        """工作表身份：布局 + 场次；工作表路径和合并接替都用它。"""
        layout_id = self.collection_layout.layout_id if self.collection_layout else None
        session_id = self.collection_bar.session.currentText().strip() or None
        return layout_id, session_id

    def _adopt_range_table(self, source):
        """合并后让旧表直接当工作表：原地改名成新时间戳并覆盖，不再存第二份。

        仅对 `sensor_test/data/ranges/` 里的工作表生效；导出报告在 outputs/ 下，
        不能动，仍按普通合并处理（合并结果写到当前工作表）。
        """
        layout_id, session_id = self._range_identity()
        target = new_range_table_path(layout_id, session_id)
        if source.parent != target.parent or not source.exists():
            return None
        previous = self._range_file_path
        try:
            source.replace(target)  # 同目录改名：旧表名字消失，不复制内容
        except OSError:
            logger.exception("旧表接替工作表失败，继续写当前工作表")
            return None
        # 上一份工作表的内容已包含在合并结果里，删掉它才不会“一份数据两个文件”。
        if previous is not None and previous != target and previous.parent == target.parent:
            previous.unlink(missing_ok=True)
        self._range_file_path = target
        self._range_file_key = (layout_id, session_id)
        return target

    def _toggle_range_lock(self, block_id, active):
        """锁定/解锁一块：锁定后后续帧不再改变它的量程（防误触）。"""
        if self.worker is None or self.raw_adc:
            self.range_panel.set_status("未连接，无法锁定量程")
            return
        self.worker.buffer.range_set_locked(int(block_id), bool(active))
        self._range_saved_revision = -1  # 锁状态要落盘（JSON 里的 locked）
        self._refresh_range_panel()
        self.range_panel.set_status(
            f"BLOCK {int(block_id):02d} 已锁定：后续帧不再改变量程" if active
            else f"BLOCK {int(block_id):02d} 已解锁：可继续采集")
        event(logger, logging.INFO, "量程块锁定", block_id=int(block_id), locked=bool(active))

    def _apply_range_r_ref(self):
        """按块量程 P95 覆盖归一化参考值；只响应显式点击，不在采集时自动改。

        量程精度不够时自动缩放会把误差直接带进归一化，所以这里必须由操作员确认，
        并且要先把 r_ref_mode 改成 block_p95——默认 fixed 保持历史样本可比。
        """
        if self.worker is None or self.raw_adc:
            self.range_panel.set_status("未连接，无法按量程设置 r_ref")
            return
        if not self.range_quality.uses_block_reference:
            self.range_panel.set_status(
                "当前 r_ref_mode=fixed，量程不参与归一化；"
                "请先把 configs/range_quality.json 的 r_ref_mode 改为 block_p95")
            return
        applied = self.worker.buffer.apply_range_r_ref(
            self.range_quality.r_ref_quantile, self.range_quality.r_ref_min_points)
        if not applied:
            self.range_panel.set_status(
                f"量程数据不足（每块至少 {self.range_quality.r_ref_min_points} 点），无法设置 r_ref")
            return
        detail = " · ".join(f"BLOCK {key:02d} {value:.0f}"
                            for key, value in sorted(applied.items()))
        self.range_panel.set_status(
            f"已按量程 P{self.range_quality.r_ref_quantile:g} 设置 r_ref：{detail}")
        event(logger, logging.INFO, "按量程设置 r_ref", blocks=len(applied),
              quantile=self.range_quality.r_ref_quantile, values=applied)
        self._refresh_range_panel()

    def _undo_range_reset(self):
        """撤销上一次“重置量程”（只能退一步），防误触。"""
        if self.worker is None or self.raw_adc:
            self.range_panel.set_status("未连接，无法撤销重置")
            return
        label = self.worker.buffer.range_undo_reset()
        if not label:
            self.range_panel.set_status("没有可撤销的重置")
            return
        self._range_saved_revision = -1
        self._refresh_range_panel()
        self._autosave_range()
        self.range_panel.set_status(f"已撤销：{label}，量程已恢复")
        event(logger, logging.INFO, "撤销重置量程", label=label)

    def _reset_range_points(self, block_id, points):
        """批量重置同一块内选中的多个点；整批只记一次撤销。"""
        if self.worker is None or self.raw_adc:
            return
        count = self.worker.buffer.range_reset_points(int(block_id), points)
        if not count:
            self.range_panel.set_status("选中的点不在当前块的有效点位内，未重置")
            return
        self._range_saved_revision = -1
        self._refresh_range_panel()
        locked = self.range_panel.is_block_locked()
        self.range_panel.set_status(
            f"已重置 BLOCK {int(block_id):02d} 的 {count} 个点"
            + ("；该块仍处于锁定，需先解锁才能重新采集" if locked else ""))
        event(logger, logging.INFO, "重置量程点", block_id=int(block_id), count=count,
              points=[list(point) for point in points])

    def _reset_range_block(self, block_id):
        if self.worker is None or self.raw_adc:
            return
        self.worker.buffer.range_reset(block_id)
        self._range_saved_revision = -1
        self._refresh_range_panel()
        self.range_panel.set_status(
            f"已重置 BLOCK {block_id:02d} 的整块记录"
            + ("；该块仍处于锁定，需先解锁才能重新采集"
               if self.range_panel.is_block_locked() else ""))
        event(logger, logging.INFO, "重置量程块", block_id=block_id)

    def _reset_range(self):
        if self.worker is None or self.raw_adc:
            return
        self.worker.buffer.range_reset()
        self._range_merge_target = None  # 全部清空后不再覆写旧表
        self._range_saved_revision = -1
        self._refresh_range_panel()
        locked = self.range_panel.is_block_locked()
        self.range_panel.set_status("全部量程记录已重置，等待新的无接触/按压帧"
                                   + ("；已锁定的块需先解锁才会重新记录" if locked else ""))
        event(logger, logging.INFO, "重置全部量程记录", locked=locked)

    def _toggle_range_test(self, active):
        if self.worker is None or self.raw_adc:
            self.range_panel.set_status("未连接，无法开始量程测试")
            return
        self.worker.buffer.range_set_confirmed(bool(active))
        self._refresh_range_panel()
        self.range_panel.set_status("量程测试进行中：请逐块按压到最大后松开" if active
                                   else "量程测试已结束")
        event(logger, logging.INFO, "量程测试模式", active=bool(active))

    def _log_range_contact_gap(self):
        """没测到接触时写一条诊断：最大 Δ 决定是“没压到”还是“判定滤掉了”。"""
        if self.worker is None or self.raw_adc:
            return
        digest = self.worker.buffer.range_digest()
        if not digest:
            return
        if any(item["contact_points"] for item in digest.values()):
            self._range_gap_logged = False
            return
        if self._range_gap_logged:
            return
        self._range_gap_logged = True
        peak = max(item["max_delta"] for item in digest.values())
        event(logger, logging.WARNING, "量程尚未检测到接触",
              max_delta=round(peak, 1), onset_counts=self.range_quality.onset_counts,
              blocks=len(digest),
              hint="最大Δ 低于判据说明 ADC 没动（没贴上/没压到）；"
                   "若远超判据却仍是 0 点，请检查受压方向")

    def _autosave_range(self):
        """按当前布局/场次写工作表；无变化/未连接/原始 ADC 模式直接跳过。"""
        if self.raw_adc or self.worker is None:
            return
        snapshot = self._range_for_layout(self.worker.buffer.range_snapshot())
        self._log_range_contact_gap()
        layout_id, session_id = self._range_identity()
        key = (layout_id, session_id)
        if self._range_file_path is None or key != self._range_file_key:
            self._range_file_path = new_range_table_path(layout_id, session_id)
            self._range_file_key = key
            self._range_saved_revision = -1
        if snapshot.revision == self._range_saved_revision:
            return
        try:
            path = write_range_table(snapshot, display_mapping_from_specs(self.heatmap.layout_specs),
                                     self._range_file_path)
        except OSError:
            logger.exception("量程工作表自动保存失败")
            return
        self._range_saved_revision = snapshot.revision
        event(logger, logging.DEBUG, "量程工作表已自动保存", path=str(path))

    def _toggle_direction(self):
        if self.raw_adc:
            return
        self.pending_live_info = None
        self.live_info_state = None
        current = self.preprocess.direction if self.preprocess is not None else -1
        direction = -current
        logger.info("用户切换受压方向，目标 direction=%s", direction)
        if self.preprocess is not None:
            self.preprocess = replace(self.preprocess, direction=direction)
        if self.worker is not None:
            self.worker.buffer.set_direction(direction)
            self._request_live_update()
        self.controls.direction.setText("受压变小 ↓  · 点击切换" if direction == -1 else "受压变大 ↑  · 点击切换")

    def _filter_changed(self, enabled):
        """按钮只控制 M3；归一化选项和训练录制的原始数据保持独立。"""
        if self.raw_adc:
            return
        self.controls.filter_toggle.setText(
            "M3 滤波：开启 · 点击关闭" if enabled else "M3 滤波：关闭 · 点击开启")
        # 丢弃待显示的旧状态；后台切换会清空基线，并从下一帧重新标定。
        self.pending_live_info = None
        self.live_info_state = None
        if self.worker is not None:
            self.worker.buffer.set_filter_enabled(enabled)
            self._request_live_update()

    def _active_norm(self):
        """Current normalization mode from the two controls (B 为默认推荐)."""
        if self.raw_adc or not self.controls.normalize.isChecked():
            return "none"
        return self.controls.norm_mode.currentData()

    def _norm_applied(self):
        """Unit, scale bounds and widget states for the active normalization mode."""
        norm = self._active_norm()
        self.controls.auto_levels.setChecked(False)
        if norm == "B":
            self._set_unit("归一化")
            self.controls.low.setValue(0)
            self.controls.high.setValue(1)
        elif norm == "A":
            self._set_unit("ΔADC")
            self.controls.low.setValue(0)
            self.controls.high.setValue(600)
        else:
            self._set_unit("ADC")
            self.controls.low.setValue(0)
            self.controls.high.setValue(4095)
        for widget in (self.controls.low, self.controls.high, self.controls.auto_levels):
            widget.setEnabled(norm != "B")
        self._update_scale()

    def _norm_changed(self, enabled):
        if self.raw_adc:
            return
        self.controls.norm_mode.setEnabled(enabled)
        self.pending_live_info = None
        self.live_info_state = None
        norm = self._active_norm()
        logger.info("用户切换归一化开关 enabled=%s norm=%s", enabled, norm)
        if self.worker is not None:
            self.worker.buffer.set_norm(norm)
            self._request_live_update()
        self._norm_applied()

    def _norm_mode_changed(self, *_):
        if self.raw_adc or not self.controls.normalize.isChecked():
            return
        self.pending_live_info = None
        self.live_info_state = None
        norm = self._active_norm()
        logger.info("用户切换归一化策略 norm=%s", norm)
        if self.worker is not None:
            self.worker.buffer.set_norm(norm)
            self._request_live_update()
        self._norm_applied()

    def _check_freshness(self):
        # No incoming-data signal exists during silence. This low-rate check
        # keeps stale/gray transitions and diagnostics alive without 125 Hz polling.
        if self.accept_scans and self.worker is not None and not self.display_timer.isActive():
            self._flush_live()
        if self.accept_scans and self.last_scan:
            timeout = max(3, len(self.last_scan.expected_ids) * 1.0 + 1)
            if perf_counter() - self.last_scan.frame.received_at > timeout:
                self.source_badge.setText("等待数据 · 画面已过期")

    def _open_logs(self):
        try:
            folder = log_directory()
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
                raise OSError(f"无法打开日志目录：{folder}")
        except OSError as error:
            logger.exception("打开日志目录失败")
            QMessageBox.warning(self, "日志目录", str(error))

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出当前热力图", "SkinDraw_heatmap.png", "PNG 图片 (*.png)")
        if path:
            if not Path(path).suffix:
                path += ".png"
            try:
                self.heatmap.export_png(path)
                self.statusBar().showMessage(f"已导出：{path}", 6000)
            except OSError as error:
                QMessageBox.warning(self, "导出失败", str(error))

    def closeEvent(self, event):
        logger.info("关闭窗口 requested worker_active=%s", self.worker is not None)
        if self.recorder.active or self._collection_job is not None:
            self._close_after_collection = True
            self._replay_cancel.set()
            if self.recorder.active and self._collection_job is None:
                self.finish_recording("app_exit", notify=False, background=True)
            event.ignore()
            return
        self.waveform_timer.stop()
        self.collection_job_timer.stop()
        if self._preview is not None:
            self._preview.close()
        self._collection_executor.shutdown(wait=False)
        self.timer.stop()
        self.display_timer.stop()
        self.health_timer.stop()
        self.info_timer.stop()
        self.reception_timer.stop()
        if self.worker is not None:
            self.close_when_stopped = True
            self.accept_scans = False
            self.worker.stop()
            event.ignore()
            return
        super().closeEvent(event)
