"""Test 2_segments.py and 3_swings.py on simulated swings with known times.

Usage:
    python test_swings.py

Prints OK if every simulated swing is found at the right time, with no extras.
This does not test pose detection, picture strips or real tennis footage.
"""

import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

# When each player swings, in seconds.
TRUE_SWING_TIMES = {"A": [10, 14, 18, 60, 64.5, 100], "B": [12, 16, 62, 66]}
TORSO_PIXELS = {"A": 100, "B": 40}  # B is far from the camera, so looks smaller
VIDEO_SECONDS = 120
TIME_TOLERANCE = 0.2

rng = np.random.default_rng(1)  # fixed seed, so every run is identical


def sigmoid(x):
    """Smooth step from 0 to 1."""
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def arm_angle(t, swing_times):
    """Arm angle at time t: swings forward quickly, then returns slowly."""
    angle = -0.3
    angle += sum(
        2.6 * (sigmoid((t - s) * 14) - sigmoid((t - s - 1.2) * 3)) for s in swing_times
    )
    return angle


def simulated_keypoints(t, who):
    """Return a (17, 3) array of x, y, confidence for one player at time t."""
    torso = TORSO_PIXELS[who]
    center_x = 400 + 150 * np.sin(t * 0.8)  # running from side to side

    points = np.zeros((17, 3))
    points[:, 2] = 0.9  # confidence
    points[5, :2] = center_x - 20, 300 - torso  # left shoulder
    points[6, :2] = center_x + 20 * np.cos(t), 300 - torso  # right shoulder, turning
    points[11, :2] = center_x - 10, 300  # left hip
    points[12, :2] = center_x + 10, 300  # right hip

    # Right elbow and wrist follow the swing.
    angle = arm_angle(t, TRUE_SWING_TIMES[who])
    upper_arm = 0.55 * torso * np.array([np.sin(angle), np.cos(angle)])
    forearm = 0.5 * torso * np.array([np.sin(angle + 0.4), np.cos(angle + 0.4)])
    points[8, :2] = points[6, :2] + upper_arm
    points[10, :2] = points[8, :2] + forearm

    # Make it less perfect: position noise, and a wrist that is sometimes not seen.
    points[:, :2] += rng.normal(0, 0.015 * torso, (17, 2))
    if rng.random() < 0.05:
        points[10] = 0
    return points


def write_pose_csv(path, fps):
    """Write simulated data in the same format as 1_pose.py."""
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        keypoint_columns = [f"k{i}_{a}" for i in range(17) for a in "xyc"]
        writer.writerow(["t", "who", "x1", "y1", "x2", "y2"] + keypoint_columns)
        for t in np.arange(0, VIDEO_SECONDS, 1 / fps):
            center_x = 400 + 150 * np.sin(t * 0.8)
            for who in "AB":
                points = simulated_keypoints(t, who)
                box = [center_x - 50, 100, center_x + 50, 400]
                writer.writerow([round(t, 3), who] + box + points.ravel().round(2).tolist())


def run_script(folder, name, *args):
    """Run one of the scripts inside folder, and stop if it fails."""
    command = [sys.executable, str(HERE / name), *args]
    subprocess.run(command, cwd=folder, check=True, stdout=subprocess.DEVNULL)


with tempfile.TemporaryDirectory() as folder:
    write_pose_csv(f"{folder}/coarse.csv", fps=5)
    write_pose_csv(f"{folder}/pose.csv", fps=30)
    run_script(folder, "2_segments.py", "coarse.csv", "R", "R")
    run_script(folder, "3_swings.py", "pose.csv", "R", "R")
    segments = pd.read_csv(f"{folder}/segments.csv")
    swings = pd.read_csv(f"{folder}/swings.csv")

    for who, expected in TRUE_SWING_TIMES.items():
        found = swings[swings.who == who].t.to_numpy()

        # Same number of swings, each within the time tolerance.
        assert len(found) == len(expected), (who, found)
        assert np.allclose(found, expected, atol=TIME_TOLERANCE), (who, found)

        # The coarse scan must also have kept every swing.
        for t in expected:
            is_covered = ((segments.start <= t) & (t <= segments.end)).any()
            assert is_covered, f"Swing at {t}s for {who} is outside segments.csv"

print("OK")
