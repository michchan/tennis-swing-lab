"""Step 3: find individual swings in the fine scan and measure each one.

Usage:
    python 3_swings.py pose.csv HAND_A HAND_B [THRESHOLD=5]

HAND is R or L. Writes swings.csv with one row per swing.
Lower THRESHOLD if swings are missed; raise it if there are false swings.
"""

import sys

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from common import load, metrics

MIN_SECONDS_BETWEEN_SWINGS = 1
METRIC_COLUMNS = ["speed", "elbow_deg", "wrist_above_shoulder"]

csv_path = sys.argv[1]
hands = sys.argv[2:4]
threshold = float(sys.argv[4]) if len(sys.argv) > 4 else 5

swings = []
for who, hand in zip("AB", hands):
    for run in load(csv_path, who, max_gap=0.3):
        speed, elbow_angle, wrist_height = metrics(run, hand)

        # A swing is a peak in wrist speed. The minimum distance stops one swing
        # being counted twice. find_peaks needs it in rows, not seconds.
        seconds_per_row = run.t.diff().median()
        min_rows = max(1, round(MIN_SECONDS_BETWEEN_SWINGS / seconds_per_row))
        peaks, _ = find_peaks(np.nan_to_num(speed), height=threshold, distance=min_rows)

        for peak in peaks:
            swings.append(
                {
                    "who": who,
                    "t": run.t[peak],  # fastest moment, only close to ball contact
                    "speed": speed[peak],
                    "elbow_deg": elbow_angle[peak],
                    "wrist_above_shoulder": wrist_height[peak],
                }
            )

table = pd.DataFrame(swings, columns=["who", "t"] + METRIC_COLUMNS)
table = table.sort_values("t").round(2)
table.insert(0, "id", range(1, len(table) + 1))
table.to_csv("swings.csv", index=False)

# Print a short summary per player, not every swing.
print(table.groupby("who")[METRIC_COLUMNS].agg(["count", "median"]).round(2))
