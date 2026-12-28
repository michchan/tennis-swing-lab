"""python 1_pose.py 片 輸出.csv FPS 分界方向(x|y) 分界像素 [segments.csv]
x: 左=A 右=B(側面拍)   y: 近鏡=A 遠鏡=B(喺底線後面拍)"""
import os, sys, csv, bisect
os.environ["YOLO_AUTOINSTALL"] = "false"   # 唔准自動裝套件(要喺 import 之前)
import cv2, pandas as pd
from ultralytics import YOLO

src, out, fps, axis, split = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], float(sys.argv[5])
segs = pd.read_csv(sys.argv[6]).values.tolist() if len(sys.argv) > 6 else None
model = YOLO("yolo11s-pose.pt")
cap = cv2.VideoCapture(src)
if not cap.isOpened(): sys.exit("開唔到條片")
next_t = 0.0; rows = 0
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t", "who", "x1", "y1", "x2", "y2"] + [f"k{i}_{a}" for i in range(17) for a in "xyc"])
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000      # 用真實時間,手機片 fps 會浮動
        if t + 1e-3 < next_t: continue
        if segs is not None and not any(s <= t <= e for s, e in segs): continue
        next_t = max(next_t + 1 / fps, t + 0.5 / fps)
        ok, frame = cap.retrieve()
        if not ok: continue
        r = model.predict(frame, imgsz=960, conf=0.3, verbose=False)[0]
        best = {}
        for box, kp in zip(r.boxes.xyxy.tolist(), r.keypoints.data.tolist()):
            x1, y1, x2, y2 = box
            if axis == "x": who = "A" if (x1 + x2) / 2 < split else "B"
            else:           who = "A" if y2 > split else "B"
            area = (x2 - x1) * (y2 - y1)
            if who not in best or area > best[who][0]: best[who] = (area, box, kp)   # 每邊取最大嗰個人
        for who, (_, box, kp) in best.items():
            w.writerow([round(t, 3), who] + [round(v, 1) for v in box] + [round(v, 2) for p in kp for v in p]); rows += 1
print(f"寫咗 {rows} 行")
