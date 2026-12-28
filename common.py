"""Shared helpers: load pose data and turn it into swing metrics.

Keypoints use the 17-point COCO order. The ones used here are:
    5/6 = left/right shoulder, 7/8 = elbow, 9/10 = wrist, 11/12 = hip
Each keypoint i has three CSV columns: k{i}_x, k{i}_y (pixels) and k{i}_c (confidence).
"""

import numpy as np
import pandas as pd

NUM_KEYPOINTS = 17
MIN_CONFIDENCE = 0.5
MIN_ROWS = 5  # shorter runs are too brief to measure speed reliably

LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10
LEFT_HIP, RIGHT_HIP = 11, 12


def load(path, who, max_gap):
    """Return one player's rows as a list of continuous runs.

    A new run starts wherever the player is missing for more than max_gap seconds.
    """
    data = pd.read_csv(path)
    data = data[data.who == who].sort_values("t").reset_index(drop=True)

    # The model reports unseen joints as (0, 0). Blank out low-confidence points,
    # otherwise the jump to (0, 0) looks like a very fast swing.
    for i in range(NUM_KEYPOINTS):
        unsure = data[f"k{i}_c"] < MIN_CONFIDENCE
        data.loc[unsure, [f"k{i}_x", f"k{i}_y"]] = np.nan

    run_id = (data.t.diff() > max_gap).cumsum()
    return [
        run.reset_index(drop=True)
        for _, run in data.groupby(run_id)
        if len(run) >= MIN_ROWS
    ]


def keypoint_xy(run, i):
    """Return keypoint i as an (n, 2) array, filling at most 3 missing rows per gap."""
    columns = [f"k{i}_x", f"k{i}_y"]
    return run[columns].interpolate(limit=3, limit_area="inside").to_numpy()


def metrics(run, hand):
    """Return (wrist speed, elbow angle, wrist height above shoulder) for every row.

    Distances are measured in torso lengths, so near and far players are comparable.
    """
    if hand == "R":
        shoulder_id, elbow_id, wrist_id = RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST
    else:
        shoulder_id, elbow_id, wrist_id = LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST

    hips = (keypoint_xy(run, LEFT_HIP) + keypoint_xy(run, RIGHT_HIP)) / 2
    shoulders = (keypoint_xy(run, LEFT_SHOULDER) + keypoint_xy(run, RIGHT_SHOULDER)) / 2

    # Torso length is the ruler. Shoulder width would shrink to almost 0 side-on.
    torso = np.nanmedian(np.linalg.norm(shoulders - hips, axis=1))

    shoulder = keypoint_xy(run, shoulder_id)
    elbow = keypoint_xy(run, elbow_id)
    wrist = keypoint_xy(run, wrist_id)

    # Measure the wrist relative to the hips, so running does not count as a swing.
    # A 3-row rolling median removes single-frame glitches.
    wrist_from_hips = pd.DataFrame((wrist - hips) / torso)
    wrist_from_hips = (
        wrist_from_hips.rolling(3, center=True, min_periods=1).median().to_numpy()
    )

    # Use real timestamps, because phone videos do not have a constant frame rate.
    velocity = np.gradient(wrist_from_hips, run.t.to_numpy(), axis=0)
    speed = np.linalg.norm(velocity, axis=1)

    # Angle at the elbow between the upper arm and forearm (180 = straight arm).
    upper_arm = shoulder - elbow
    forearm = wrist - elbow
    lengths = np.linalg.norm(upper_arm, axis=1) * np.linalg.norm(forearm, axis=1)
    cosine = (upper_arm * forearm).sum(1) / (lengths + 1e-6)  # avoid dividing by 0
    elbow_angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))

    # Image y grows downwards, so a positive value means the wrist is higher.
    wrist_height = (shoulder[:, 1] - wrist[:, 1]) / torso

    return speed, elbow_angle, wrist_height
