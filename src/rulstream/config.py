"""Column layout of C-MAPSS and the modelling constants shared by batch and streaming code."""

from __future__ import annotations

ID_COLS = ["unit", "cycle"]
SETTING_COLS = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
RAW_COLS = ID_COLS + SETTING_COLS + SENSOR_COLS

SUBSETS = ("FD001", "FD002", "FD003", "FD004")

# Piecewise-linear target: a healthy engine carries no information about how far away failure
# is, so the label is flat at RUL_CAP and only starts to fall once degradation is observable.
# 125 cycles is the value used by most of the literature, which keeps results comparable.
RUL_CAP = 125

# Number of most recent cycles every model sees. Features use this window and nothing older,
# which is what lets the streaming scorer reproduce batch predictions from a bounded buffer.
WINDOW = 30

# Cycles at the start of each training engine treated as healthy when fitting the monitor.
HEALTHY_CYCLES = 30
