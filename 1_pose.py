"""Step 1: find each player's body keypoints in a video and save them to a CSV.

Usage:
    python 1_pose.py VIDEO OUTPUT.csv FPS AXIS SPLIT [segments.csv]

AXIS and SPLIT (in pixels) say how to tell the two players apart:
    x  side view:            left of SPLIT = A, right = B
    y  view from behind the baseline: near player = A, far player = B

FPS is how many frames per second to analyse. If segments.csv is given,
only the time ranges listed in it are analysed.
"""

import os

# Stop ultralytics installing packages by itself. Must be set before importing it.
os.environ["YOLO_AUTOINSTALL"] = "false"

import csv
import sys

import cv2
import pandas as pd
from ultralytics import YOLO

NUM_KEYPOINTS = 17


def which_player(box, axis, split):
    """Return "A" or "B" from the position of a person's bounding box."""
    x1, _, x2, y2 = box
    if axis == "x":
        return "A" if (x1 + x2) / 2 < split else "B"
    # y2 is the bottom of the box (the feet). Lower in the image = nearer the camera.
    return "A" if y2 > split else "B"


def largest_person_per_side(result, axis, split):
    """Return {"A": (area, box, keypoints), "B": ...}, keeping the biggest person."""
    best = {}
    people = zip(result.boxes.xyxy.tolist(), result.keypoints.data.tolist())
    for box, keypoints in people:
        x1, y1, x2, y2 = box
        area = (x2 - x1) * (y2 - y1)
        who = which_player(box, axis, split)
        if who not in best or area > best[who][0]:
            best[who] = (area, box, keypoints)
    return best


video_path, output_path = sys.argv[1], sys.argv[2]
fps = float(sys.argv[3])
axis, split = sys.argv[4], float(sys.argv[5])
segments = pd.read_csv(sys.argv[6]).values.tolist() if len(sys.argv) > 6 else None

model = YOLO("yolo11s-pose.pt")  # official weights, downloaded on first run
video = cv2.VideoCapture(video_path)
if not video.isOpened():
    sys.exit("Could not open the video")

next_time = 0.0
row_count = 0

with open(output_path, "w", newline="") as file:
    writer = csv.writer(file)
    keypoint_columns = [f"k{i}_{a}" for i in range(NUM_KEYPOINTS) for a in "xyc"]
    writer.writerow(["t", "who", "x1", "y1", "x2", "y2"] + keypoint_columns)

    # grab() moves to the next frame without decoding it, so skipped frames are cheap.
    while video.grab():
        # Use the real timestamp, because phone videos do not have a constant frame rate.
        t = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t + 1e-3 < next_time:
            continue
        if segments is not None and not any(start <= t <= end for start, end in segments):
            continue
        next_time = max(next_time + 1 / fps, t + 0.5 / fps)

        ok, frame = video.retrieve()  # decode the frame
        if not ok:
            continue

        result = model.predict(frame, imgsz=960, conf=0.3, verbose=False)[0]
        for who, (_, box, keypoints) in largest_person_per_side(
            result, axis, split
        ).items():
            box_values = [round(value, 1) for value in box]
            keypoint_values = [round(value, 2) for point in keypoints for value in point]
            writer.writerow([round(t, 3), who] + box_values + keypoint_values)
            row_count += 1

print(f"Wrote {row_count} rows")
