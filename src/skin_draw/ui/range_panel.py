"""传感器量程面板：只显示当前块的无接触最大/全压最小/量程。

面板不直接读串口数据；MainWindow 定时把 RangeSnapshot 和显示坐标映射推进来，
因此刷新频率可控，且不会在接收线程上做 Qt 操作。
"""

from PySide6.QtCore import QItemSelectionModel, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QComboBox, QGroupBox, QHBoxLayout, QHeaderView,
                               QLabel, QMenu, QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from ..range_monitor import (STATUS_GLANCING, STATUS_INVALID, STATUS_NEVER_PRESSED,
                             STATUS_OBSERVING, STATUS_OK, STATUS_SATURATED, STATUS_UNKNOWN)


STATUS_TEXT = {
    STATUS_UNKNOWN: "未知",
    STATUS_OBSERVING: "观测中",
    STATUS_OK: "正常",
    STATUS_NEVER_PRESSED: "未按压",
    STATUS_SATURATED: "饱和",
    STATUS_INVALID: "异常",
    STATUS_GLANCING: "擦过",
}
STATUS_COLOR = {
    STATUS_OK: "#147d83",
    STATUS_OBSERVING: "#b45309",
    STATUS_NEVER_PRESSED: "#6b7280",
    STATUS_SATURATED: "#b45309",
    STATUS_INVALID: "#b91c1c",
    STATUS_GLANCING: "#b45309",
}


class RangePanel(QGroupBox):
    export_requested = Signal()
    merge_requested = Signal()
    lock_requested = Signal(int, bool)              # block, locked
    r_ref_requested = Signal()                      # 按量程设 r_ref
    undo_requested = Signal()                       # 撤销上一次重置
    reset_points_requested = Signal(int, object)   # block, [(raw_row, raw_col), ...]
    reset_block_requested = Signal(int)
    reset_all_requested = Signal()
    test_toggled = Signal(bool)

    def __init__(self, parent=None):
        super().__init__("传感器量程（无接触最大 / 全压最小 / 量程）", parent)
        self.setCheckable(True)
        self.setChecked(False)
        self._snapshot = None
        self._mapping = {}
        self._blocks: tuple[int, ...] = ()
        self._rows = []

        content = QWidget()
        box = QVBoxLayout(content)
        box.setContentsMargins(10, 6, 10, 8)
        box.setSpacing(6)
        row = QHBoxLayout()
        row.addWidget(QLabel("皮肤块"))
        self.block = QComboBox()
        self.block.setMinimumWidth(90)
        self.block.currentIndexChanged.connect(self._render)
        row.addWidget(self.block)
        row.addStretch()
        self.test_button = QPushButton("开始量程测试")
        self.test_button.setCheckable(True)
        self.test_button.setToolTip("测试期间更新的点会标记为 confirmed；请逐块按压到最大。")
        self.test_button.toggled.connect(self._test_changed)
        row.addWidget(self.test_button)
        self.lock_button = QPushButton("锁定当前块")
        self.lock_button.setCheckable(True)
        self.lock_button.setToolTip("该块量程测完后锁定：后续帧不再改变它的 U/L 与帧数，"
                                    "避免误触把量程拉大；解锁后可继续采集。")
        self.lock_button.toggled.connect(self._lock_changed)
        row.addWidget(self.lock_button)
        self.r_ref_button = QPushButton("按量程设 r_ref")
        self.r_ref_button.setToolTip("用当前块量程的 P95 覆盖归一化参考值 r_ref（norm=B 生效）；"
                                     "需先把 configs/range_quality.json 的 r_ref_mode 改为 block_p95")
        self.r_ref_button.clicked.connect(self.r_ref_requested)
        row.addWidget(self.r_ref_button)
        self.export_button = QPushButton("导出量程")
        self.export_button.clicked.connect(self.export_requested)
        row.addWidget(self.export_button)
        self.merge_button = QPushButton("合并旧表…")
        self.merge_button.setToolTip("载入以前的量程 CSV（工作表或导出报告），"
                                     "把本次没测到的点补上；本次已实测的点不会被覆盖。")
        self.merge_button.clicked.connect(self.merge_requested)
        row.addWidget(self.merge_button)
        self.reset_button = QPushButton("重置量程")
        self.reset_menu = QMenu(self.reset_button)
        self.reset_point_action = self.reset_menu.addAction("重置选中点")
        self.reset_point_action.setToolTip("表格支持 Ctrl / Shift 多选行，可一次重置多个点")
        self.reset_point_action.triggered.connect(self._reset_points)
        self.reset_block_action = self.reset_menu.addAction("重置当前块")
        self.reset_block_action.triggered.connect(self._reset_block)
        self.reset_all_action = self.reset_menu.addAction("重置全部")
        self.reset_all_action.triggered.connect(self._reset_all)
        self.reset_button.setMenu(self.reset_menu)
        row.addWidget(self.reset_button)
        self.undo_button = QPushButton("撤销重置")
        self.undo_button.setToolTip("撤销上一次“重置量程”（只能退一步），防误触")
        self.undo_button.setEnabled(False)
        self.undo_button.clicked.connect(self.undo_requested)
        row.addWidget(self.undo_button)
        box.addLayout(row)

        self.table = QTableWidget(0, 11)
        self.table.setHorizontalHeaderLabels(
            ["行", "列", "无接触最大", "全压最小", "量程", "状态", "帧数(静/压)",
             "轮次", "峰值Δ", "覆盖", "标记"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.table.setMinimumHeight(150)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        box.addWidget(self.table)

        self.status = QLabel("等待基线固定后开始记录")
        self.status.setWordWrap(True)
        box.addWidget(self.status)

        self.setLayout(QVBoxLayout(self))
        self.layout().setContentsMargins(0, 0, 0, 0)
        self.layout().addWidget(content)
        self._content = content
        self._content.setVisible(False)
        self.toggled.connect(self._expanded_changed)

    # ------------------------------------------------------------------ 展开
    def _expanded_changed(self, expanded):
        self._content.setVisible(bool(expanded))
        if expanded and self._snapshot is not None:
            self._render()

    def is_expanded(self) -> bool:
        return self.isChecked()

    def _test_changed(self, active):
        self.test_button.setText("结束量程测试" if active else "开始量程测试")
        self.test_toggled.emit(bool(active))

    def _lock_changed(self, active):
        """把锁状态推给主窗口；快照刷新后会按实际状态回写按钮。"""
        block_id = self.block.currentData()
        if block_id is None:
            return
        self.lock_button.setText("解锁当前块" if active else "锁定当前块")
        self.lock_requested.emit(int(block_id), bool(active))

    def is_block_locked(self) -> bool:
        """当前块是否已锁定（快照里读取，不用按钮的瞬时状态）。"""
        block_id = self.block.currentData()
        if block_id is None or self._snapshot is None:
            return False
        return any(cell.locked for cell in self._snapshot.cells if cell.block_id == block_id)

    # ------------------------------------------------------------------ 数据
    def update_snapshot(self, snapshot, mapping):
        self._snapshot = snapshot
        self._mapping = mapping or {}
        blocks = tuple(sorted({cell.block_id for cell in snapshot.cells}))
        if blocks != self._blocks:
            current = self.block.currentData()
            self._blocks = blocks
            self.block.blockSignals(True)
            self.block.clear()
            for block_id in blocks:
                self.block.addItem(f"BLOCK {block_id:02d}", block_id)
            if current in blocks:
                self.block.setCurrentIndex(blocks.index(current))
            self.block.blockSignals(False)
        self._render()

    def _render(self, *_):
        if self._snapshot is None:
            return
        block_id = self.block.currentData()
        if block_id is None:
            self.table.setRowCount(0)
            self.lock_button.setEnabled(False)
            return
        mapping = self._mapping.get(block_id, {})
        cells = []
        for cell in self._snapshot.cells:
            if cell.block_id != block_id:
                continue
            display_row, display_col = mapping.get((cell.row, cell.col), (cell.row, cell.col))
            cells.append((display_row, display_col, cell))
        cells.sort(key=lambda item: (item[0], item[1]))
        # 5 Hz 刷新会重建表格；先记住所有选中的点，刷新后按坐标恢复多选，
        # 否则点多行重置时选择会被刷新清成一行。
        selected_keys = []
        if self.table.selectionModel().hasSelection():
            for index in self.table.selectionModel().selectedRows():
                row_index = index.row()
                if 0 <= row_index < len(self._rows):
                    old_cell = self._rows[row_index][2]
                    selected_keys.append((old_cell.block_id, old_cell.row, old_cell.col))
        self._rows = cells
        self.table.setRowCount(len(cells))
        for index, (row, col, cell) in enumerate(cells):
            values = [
                str(row),
                str(col),
                self._value(cell.no_contact_max),
                self._value(cell.press_min),
                self._value(cell.span),
                STATUS_TEXT.get(cell.status, cell.status),
                f"{cell.rest_frames}/{cell.press_frames}",
                str(cell.rounds),
                self._value(cell.peak_delta),
                self._percent(cell.coverage),
                cell.flags or "—",
            ]
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if column == 5:
                    item.setForeground(QColor(STATUS_COLOR.get(cell.status, "#333333")))
                self.table.setItem(index, column, item)
        locked = any(cell.locked for cell in self._snapshot.cells if cell.block_id == block_id)
        self.lock_button.blockSignals(True)
        self.lock_button.setEnabled(True)
        self.lock_button.setChecked(locked)
        self.lock_button.setText("解锁当前块" if locked else "锁定当前块")
        self.lock_button.blockSignals(False)
        undo = self._snapshot.undo
        self.undo_button.setEnabled(undo is not None)
        self.undo_button.setToolTip(
            f"撤销：{undo}" if undo else "没有可撤销的重置")
        self.status.setText(
            f"BLOCK {block_id:02d} · {len(cells)} 点 · {self._progress(cells)}"
            f" · 确认测试 {'进行中' if self._snapshot.confirmed else '关闭'}"
            + (" · 已锁定，暂停记录" if locked else ""))
        if selected_keys:
            wanted = set(selected_keys)
            flags = (QItemSelectionModel.SelectionFlag.Select
                     | QItemSelectionModel.SelectionFlag.Rows)
            self.table.clearSelection()
            for index, (_, _, cell) in enumerate(cells):
                if (cell.block_id, cell.row, cell.col) in wanted:
                    self.table.selectionModel().select(self.table.model().index(index, 0), flags)

    @staticmethod
    def _value(value):
        return "—" if value is None else f"{float(value):.1f}"

    @staticmethod
    def _percent(value):
        return "—" if value is None else f"{float(value) * 100:.0f}%"

    @staticmethod
    def _progress(cells):
        """块级完成度：正常多少点、有哪几类要复测，比单看“点了多少”有用。"""
        counts = {status: 0 for status in STATUS_TEXT}
        under = suspect = 0
        peak = 0.
        for _, _, cell in cells:
            counts[cell.status] = counts.get(cell.status, 0) + 1
            flags = cell.flags.split("|") if cell.flags else ()
            under += "under_pressed" in flags
            suspect += "repeat_suspect" in flags
            if cell.peak_delta is not None:
                peak = max(peak, cell.peak_delta)
        parts = [f"正常 {counts.get(STATUS_OK, 0)}"]
        for status, title in ((STATUS_GLANCING, "擦过"), (STATUS_NEVER_PRESSED, "未压"),
                              (STATUS_SATURATED, "饱和"), (STATUS_INVALID, "异常"),
                              (STATUS_OBSERVING, "观测中"), (STATUS_UNKNOWN, "未知")):
            if counts.get(status, 0):
                parts.append(f"{title} {counts[status]}")
        if under:
            parts.append(f"覆盖不足 {under}")
        if suspect:
            parts.append(f"需复测 {suspect}")
        # 最大 Δ 是判别“皮肤到底有没有响应”的关键：它一直停在几 LSB 就说明没压到。
        parts.append(f"最大Δ {peak:.0f}")
        return " · ".join(parts)

    def _reset_points(self, *_):
        selection = self.table.selectionModel().selectedRows()
        if not selection:
            self.status.setText("请先在表格中选择一个或多个点")
            return
        block_id = None
        targets = []
        for index in selection:
            row = index.row()
            if not (0 <= row < len(self._rows)):
                continue
            _, _, cell = self._rows[row]
            block_id = cell.block_id
            targets.append((cell.row, cell.col))
        if not targets:
            self.status.setText("请先在表格中选择一个或多个点")
            return
        self.reset_points_requested.emit(int(block_id), targets)
        self.status.setText(
            f"已请求重置 BLOCK {int(block_id):02d} 的 {len(targets)} 个点")

    def _reset_block(self, *_):
        block_id = self.block.currentData()
        if block_id is None:
            self.status.setText("还没有可重置的皮肤块")
            return
        self.reset_block_requested.emit(int(block_id))
        self.status.setText(f"已请求重置 BLOCK {int(block_id):02d} 的整块记录")

    def _reset_all(self, *_):
        self.reset_all_requested.emit()
        self.status.setText("已请求重置全部量程记录")

    def set_status(self, text):
        self.status.setText(text)
