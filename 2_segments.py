"""Step 2: use the coarse scan to find the time ranges that contain fast arm movement.

Usage:
    python 2_segments.py coarse.csv HAND_A HAND_B [THRESHOLD=2.5]

HAND is R or L. Writes segments.csv, so the slower fine scan can skip quiet parts.
Lower THRESHOLD if swings are missed; raise it if too much video is kept.
"""

import sys

import pandas as pd

from common import load, metrics

PADDING = 2  # seconds kept before and after each fast moment

csv_path = sys.argv[1]
hands = sys.argv[2:4]
threshold = float(sys.argv[4]) if len(sys.argv) > 4 else 2.5

# Collect every moment when either player's wrist is fast enough.
fast_times = []
for who, hand in zip("AB", hands):
    for run in load(csv_path, who, max_gap=1.0):
        speed, _, _ = metrics(run, hand)
        fast_times += run.t[speed > threshold].tolist()

# Pad each moment, and merge ranges that overlap.
segments = []
for t in sorted(fast_times):
    if segments and t - PADDING <= segments[-1][1]:
        segments[-1][1] = t + PADDING
    else:
        segments.append([max(0, t - PADDING), t + PADDING])

table = pd.DataFrame(segments, columns=["start", "end"]).round(2)
table.to_csv("segments.csv", index=False)

total_minutes = sum(end - start for start, end in segments) / 60
print(f"{len(segments)} segments, {total_minutes:.1f} minutes in total")
