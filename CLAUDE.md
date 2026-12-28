# Project background

Goal: find prioritised technique fixes for each player from tennis videos and track whether they improve, while using as few tokens as possible. The number of players can vary by video.
See README.md for usage and arguments.

## Current state

- Swing detection: only tested on simulated data (10 out of 10 found, see test_swings.py).
- Pose detection and strips: only tested on a short clip made from one photo of real people.
- Current limit: at most two people per video, one on each side of the dividing line (A and B).
- Not tested on real tennis footage. The thresholds 2.5 and 5 are estimates and need tuning with a test clip.

## Rules

- Don't commit videos, CSVs, strips/ or model files. The videos show real people and are private.
- Don't look through videos frame by frame. Only run the scripts, write long output to a log, and read just the last few lines.
- Don't read coarse.csv or pose.csv in full. Use pandas to summarise them.
- Only use the official ultralytics yolo11s-pose.pt. .pt files can run code, so don't use third-party weights.
- Keep YOLO_AUTOINSTALL=false in 1_pose.py, and keep `yolo settings sync=False`.
- Only process real videos on the user's own computer. Don't upload them.
- Compare each player with their own earlier videos, from a similar camera position.
- Write code, comments and docs in English. Keep code easy to read, with comments that explain why.

## Design decisions

- Use real timestamps, not frame count divided by fps, because phone videos have a variable frame rate.
- Use torso length as the ruler, not shoulder width, because shoulder width shrinks to almost 0 when side-on.
- Tell A and B apart by court position, not tracking IDs, because IDs can swap between people midway.
- Treat joints with confidence below 0.5 as missing, otherwise (0,0) turns into a false swing.

## Existing alternatives (searched 2026-12-28, none tried)

- Apps: TennisCoach.app, SwingVision, TennisFlow.
- Open source: realtydev/OpenCourtVision (MIT, uses ball-hit sound plus wrist speed, pose part still a work in progress), xiaollz/tennis_analyzer (MIT, YOLO Pose), Skchan021101/tennis-analyzer (compares with professional players).
- What this repo is for: local processing and long-term tracking of each player. If an existing app is good enough, stop developing this.

## Next steps

1. Run the full process on a 3-minute test clip and check swings.csv against the video.
2. Try one existing app on the same clip and compare the results.
3. If development continues: add ball-hit sound detection, so fewer practice swings count as hits. Check the licence before using anyone else's code as a reference.
4. Tune the thresholds, and only then run full videos.

## Later (only start with the user's agreement)

- Remove the two-person limit: support any number of people, each with a name and playing hand, and still recognise them after they cross or change ends.
- Licence: the repo is public and LICENSE is MIT. ultralytics is AGPL-3.0, which is still unresolved. Decide between switching to AGPL-3.0, or replacing ultralytics (try RTMPose first, and check both its code and weights licences) and keeping MIT.
