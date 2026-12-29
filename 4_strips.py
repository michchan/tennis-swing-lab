"""Step 4: save a three-picture strip for a sample of each player's swings.

Usage:
    python 4_strips.py VIDEO pose.csv [STRIPS_PER_PLAYER=8]

Each strip shows: preparation | fastest moment | follow-through.
Reads swings.csv and writes strips/<swing id>_<player>.jpg. Needs ffmpeg.
"""

import os
import subprocess
import sys

import numpy as np
import pandas as pd

# Seconds from the fastest moment for the three pictures.
FRAME_OFFSETS = (-0.5, 0, 0.4)
CROP_WINDOW = 0.6  # seconds each side of the swing used to work out the crop
CROP_MARGIN = 0.25  # extra space around the player, as a share of their height


def pick_evenly(swings, count):
    """Pick up to count swings spread evenly across the video."""
    positions = np.linspace(0, len(swings) - 1, count).round().astype(int)
    return swings.iloc[np.unique(positions)]


def crop_area(boxes):
    """Return (x, y, width, height) that contains the player for the whole swing."""
    x1, y1 = boxes.x1.min(), boxes.y1.min()
    x2, y2 = boxes.x2.max(), boxes.y2.max()
    margin = CROP_MARGIN * (y2 - y1)
    x, y = max(0, int(x1 - margin)), max(0, int(y1 - margin))
    return x, y, int(x2 + margin) - x, int(y2 + margin) - y


def save_strip(video_path, swing_time, area, output_path):
    """Use ffmpeg to cut three frames, crop them and join them side by side."""
    x, y, width, height = area

    # Crop to the player (staying inside the frame), then fit into a 360x480 tile.
    tile_filter = (
        f"crop='min({width},iw-{x})':'min({height},ih-{y})':{x}:{y},"
        "scale=360:480:force_original_aspect_ratio=decrease,"
        "pad=360:480:-1:-1"
    )

    # Open the video once per picture, each starting at a different time.
    command = ["ffmpeg", "-y", "-loglevel", "error"]
    for offset in FRAME_OFFSETS:
        command += ["-ss", f"{max(0, swing_time + offset):.3f}", "-i", video_path]

    tiles = [f"[{i}:v]trim=end_frame=1,{tile_filter}[v{i}]" for i in range(3)]
    filters = ";".join(tiles) + ";[v0][v1][v2]hstack=3"
    command += ["-filter_complex", filters, "-frames:v", "1", "-q:v", "3", output_path]
    subprocess.run(command, check=True)


video_path = sys.argv[1]
pose = pd.read_csv(sys.argv[2])
strips_per_player = int(sys.argv[3]) if len(sys.argv) > 3 else 8
all_swings = pd.read_csv("swings.csv")

os.makedirs("strips", exist_ok=True)
for who, player_swings in all_swings.groupby("who"):
    for _, swing in pick_evenly(player_swings, strips_per_player).iterrows():
        near_swing = pose.t.between(swing.t - CROP_WINDOW, swing.t + CROP_WINDOW)
        area = crop_area(pose[(pose.who == who) & near_swing])
        save_strip(video_path, swing.t, area, f"strips/{int(swing.id):03d}_{who}.jpg")

# Counts everything in the folder, including strips left over from earlier runs.
print(len(os.listdir("strips")), "strips in the strips folder")
