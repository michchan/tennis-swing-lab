# tennis-swing-lab

Goal: turn tennis videos into prioritised technique fixes for each player and track improvement over time, using as few tokens as possible.
See README.md for usage, arguments and limits.

This file is for lasting rules and decisions only. Keep plans, progress and research notes out of it.

## Rules

- Never upload or commit videos, CSVs, strips/ or model files. The videos show real people, so process them only on the user's own computer.
- Don't look through videos frame by frame. Run the scripts, send long output to a log, and read only the last few lines.
- Don't read coarse.csv or pose.csv in full. Summarise them with pandas.
- Only use the official ultralytics yolo11s-pose.pt. Third-party .pt files can run code.
- Keep YOLO_AUTOINSTALL=false in 1_pose.py, and keep `yolo settings sync=False`.
- Compare each player only with their own earlier videos, from a similar camera position.
- Run test_swings.py after changing code. It uses simulated data, so passing doesn't prove accuracy on real footage.
- Write code, comments and docs in English. Keep code easy to read, with comments that explain why.
- Ask before adding features or dependencies, or merging.

## Design decisions

- Use real timestamps, not frame count divided by fps: phone videos have a variable frame rate.
- Measure in torso lengths, not shoulder widths: shoulder width shrinks to almost 0 side-on.
- Tell players A and B apart by court position, not tracking IDs: IDs can swap midway. This limits each video to two players.
- Treat joints with confidence below 0.5 as missing: otherwise (0,0) looks like a swing.
- The swing thresholds (2.5 and 5) are estimates until tuned on real footage.

## Licence

The repo is public under AGPL-3.0, to match ultralytics, which it depends on. Check that any new dependency or copied code is compatible with AGPL-3.0.
