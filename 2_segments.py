"""python 2_segments.py coarse.csv A手(R|L) B手(R|L) [門檻=2.5]"""
import sys, pandas as pd
from common import load, metrics
th = float(sys.argv[4]) if len(sys.argv) > 4 else 2.5
hits = []
for who, hand in zip("AB", sys.argv[2:4]):
    for g in load(sys.argv[1], who, hand, 1.0):
        hits += g.t[metrics(g, hand)[0] > th].tolist()
segs = []
for t in sorted(hits):
    if segs and t - 2 <= segs[-1][1]: segs[-1][1] = t + 2
    else: segs.append([max(0, t - 2), t + 2])
pd.DataFrame(segs, columns=["start", "end"]).round(2).to_csv("segments.csv", index=False)
print(f"{len(segs)} 段,共 {sum(e - s for s, e in segs) / 60:.1f} 分鐘")
