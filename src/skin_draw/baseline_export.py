"""Export retained calibration batches as one long-format CSV for offline review.

The live pipeline keeps only the latest batch per point (270 samples with the
default calib_n); this module turns it into a flat table without touching the
calibration decision itself.
"""

import csv
from pathlib import Path


CSV_HEADER = ["block_id", "row", "col", "sample_index", "value",
              "batch_median", "batch_attempt", "batch_status", "m3_filter"]


def default_export_dir():
    """Project-local folder the GUI writes to; tests monkeypatch this function."""
    return Path(__file__).resolve().parents[2] / "sensor_test" / "data"


def write_baseline_csv(path, payload):
    """Write one row per (block, point, sample); row/col are 1-based for humans.

    ``payload`` maps block_id -> [(row, col, values, median, attempt, status, filtered)].
    Returns the number of data rows written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(CSV_HEADER)
        for key in sorted(payload):
            for row, col, values, median, attempt, status, filtered in payload[key]:
                # 保留 0.1 LSB：滤波输出与中位数都可能是小数。
                median_text = f"{float(median):.1f}"
                for index, value in enumerate(values):
                    writer.writerow([key, row + 1, col + 1, index, f"{float(value):.1f}",
                                     median_text, attempt, status, int(bool(filtered))])
                    rows += 1
    return rows
