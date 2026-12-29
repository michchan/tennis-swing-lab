# tennis-swing-lab

Finds tennis swings in long videos and exports metrics and three-picture strips, ready for an AI to review. All video processing happens on your own computer.

## Install

You need ffmpeg and Python (tested on 3.13).

```bash
python3 -m venv v && source v/bin/activate
pip install -r requirements.txt
yolo settings sync=False   # turn off ultralytics' anonymous usage statistics
python test_swings.py      # should print OK
```

## Use

```bash
# 0. Cut a 3-minute test clip first
ffmpeg -ss 600 -i match.mp4 -t 180 -c copy test.mp4

# 1. Coarse scan: find the parts with movement
python 1_pose.py test.mp4 coarse.csv 5 y 540
python 2_segments.py coarse.csv R R

# 2. Fine scan: find the swings
python 1_pose.py test.mp4 pose.csv 30 y 540 segments.csv
python 3_swings.py pose.csv R R

# 3. Save 8 strips per player
python 4_strips.py test.mp4 pose.csv 8
```

| Argument | Meaning |
|---|---|
| `y 540` | Filmed from behind the baseline: feet below 540px are A (near), everyone else is B |
| `x 960` | Filmed from the side: left is A, right is B |
| `R R` | Playing hands of A and B. Use `L` for left-handed |
| Extra number at the end | Threshold. Default is 2.5 for `2_segments.py` and 5 for `3_swings.py`. Raise it for false swings, lower it for missed ones |

## swings.csv

| Column | Meaning |
|---|---|
| `id` | Swing number, also used in the strip file names |
| `who` | Player, A or B |
| `t` | Moment the wrist is fastest (seconds). Only close to ball contact |
| `speed` | Wrist speed relative to the body (torso lengths per second) |
| `elbow_deg` | Elbow angle. 180 is straight |
| `wrist_above_shoulder` | Positive means the wrist is above the shoulder (in torso lengths) |

## Limits

- The camera must not move. Angles are 2D estimates, so only compare the same person from the same camera position.
- Only the largest person on each side is kept. Crop out doubles partners and people on nearby courts first.
- If players change ends, split the video first.
- It can't tell forehands, backhands and serves apart.

## Licence

Copyright (C) 2026 Michael Chan L. S.

Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0). See [LICENSE](LICENSE). This matches [ultralytics](https://github.com/ultralytics/ultralytics), which does the pose detection.
