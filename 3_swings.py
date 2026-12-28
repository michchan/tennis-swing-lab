"""python 3_swings.py pose.csv A手(R|L) B手(R|L) [門檻=5]"""
import sys, numpy as np, pandas as pd
from scipy.signal import find_peaks
from common import load, metrics
th = float(sys.argv[4]) if len(sys.argv) > 4 else 5
out = []
for who, hand in zip("AB", sys.argv[2:4]):
    for g in load(sys.argv[1], who, hand, 0.3):
        v, ang, h = metrics(g, hand); dt = g.t.diff().median()
        pk, _ = find_peaks(np.nan_to_num(v), height=th, distance=max(1, round(1 / dt)))
        out += [dict(who=who, t=g.t[p], speed=v[p], elbow_deg=ang[p], wrist_above_shoulder=h[p]) for p in pk]
df = pd.DataFrame(out, columns=["who", "t", "speed", "elbow_deg", "wrist_above_shoulder"]).sort_values("t").round(2)
df.insert(0, "id", range(1, len(df) + 1)); df.to_csv("swings.csv", index=False)
print(df.groupby("who")[["speed", "elbow_deg", "wrist_above_shoulder"]].agg(["count", "median"]).round(2))
