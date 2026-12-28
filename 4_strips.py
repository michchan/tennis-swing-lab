"""python 4_strips.py 片 pose.csv [每人幾多張=8]  每次揮拍一張三連圖:準備|最快一刻|跟進"""
import os, sys, subprocess, numpy as np, pandas as pd
src, n = sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 8
pose, sw = pd.read_csv(sys.argv[2]), pd.read_csv("swings.csv")
os.makedirs("strips", exist_ok=True)
for who, g in sw.groupby("who"):
    for _, r in g.iloc[np.unique(np.linspace(0, len(g) - 1, n).round().astype(int))].iterrows():
        b = pose[(pose.who == who) & pose.t.between(r.t - .6, r.t + .6)]
        x1, y1, x2, y2 = b.x1.min(), b.y1.min(), b.x2.max(), b.y2.max()
        m = .25 * (y2 - y1); x, y = max(0, int(x1 - m)), max(0, int(y1 - m))
        w, h = int(x2 + m) - x, int(y2 + m) - y
        vf = f"crop='min({w},iw-{x})':'min({h},ih-{y})':{x}:{y},scale=360:480:force_original_aspect_ratio=decrease,pad=360:480:-1:-1"
        cmd = ["ffmpeg", "-y", "-loglevel", "error"]
        for off in (-.5, 0, .4): cmd += ["-ss", f"{max(0, r.t + off):.3f}", "-i", src]
        fc = ";".join(f"[{i}:v]trim=end_frame=1,{vf}[v{i}]" for i in range(3)) + ";[v0][v1][v2]hstack=3"
        subprocess.run(cmd + ["-filter_complex", fc, "-frames:v", "1", "-q:v", "3", f"strips/{int(r.id):03d}_{who}.jpg"], check=True)
print(len(os.listdir("strips")), "張")
