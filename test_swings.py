"""用已知時間嘅模擬揮拍，測試 2_segments.py 同 3_swings.py。python test_swings.py"""
import csv, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
TRUE = {"A": [10, 14, 18, 60, 64.5, 100], "B": [12, 16, 62, 66]}
rng = np.random.default_rng(1)

def sig(x): return 1 / (1 + np.exp(-np.clip(x, -50, 50)))

def make(path, fps):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "who", "x1", "y1", "x2", "y2"] + [f"k{i}_{a}" for i in range(17) for a in "xyc"])
        for t in np.arange(0, 120, 1 / fps):
            for who, torso in (("A", 100), ("B", 40)):
                cx = 400 + 150 * np.sin(t * .8)                      # 左右跑動
                k = np.zeros((17, 3)); k[:, 2] = .9
                k[5, :2] = cx - 20, 300 - torso
                k[6, :2] = cx + 20 * np.cos(t), 300 - torso          # 轉身
                k[11, :2] = cx - 10, 300; k[12, :2] = cx + 10, 300
                ph = -.3 + sum(2.6 * (sig((t - s) * 14) - sig((t - s - 1.2) * 3)) for s in TRUE[who])
                k[8, :2] = k[6, :2] + .55 * torso * np.array([np.sin(ph), np.cos(ph)])
                k[10, :2] = k[8, :2] + .5 * torso * np.array([np.sin(ph + .4), np.cos(ph + .4)])
                k[:, :2] += rng.normal(0, .015 * torso, (17, 2))     # 雜訊
                if rng.random() < .05: k[10] = 0                     # 手腕偶然睇唔到
                w.writerow([round(t, 3), who, cx - 50, 100, cx + 50, 400] + k.ravel().round(2).tolist())

with tempfile.TemporaryDirectory() as d:
    make(f"{d}/coarse.csv", 5); make(f"{d}/pose.csv", 30)
    run = lambda *a: subprocess.run([sys.executable, str(HERE / a[0]), *a[1:]], cwd=d, check=True, stdout=subprocess.DEVNULL)
    run("2_segments.py", "coarse.csv", "R", "R"); run("3_swings.py", "pose.csv", "R", "R")
    segs, sw = pd.read_csv(f"{d}/segments.csv"), pd.read_csv(f"{d}/swings.csv")
    for who, times in TRUE.items():
        got = sw[sw.who == who].t.to_numpy()
        assert len(got) == len(times) and np.allclose(got, times, atol=.2), (who, got)
        assert all(((segs.start <= t) & (t <= segs.end)).any() for t in times), "有揮拍唔喺 segments 入面"
print("OK")
