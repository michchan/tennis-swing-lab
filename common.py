import numpy as np, pandas as pd
def load(path, who, hand, max_gap):
    """回傳連續片段;關節信心低於 0.5 當冇數據"""
    d = pd.read_csv(path); d = d[d.who == who].sort_values("t").reset_index(drop=True)
    for i in range(17):
        d.loc[d[f"k{i}_c"] < 0.5, [f"k{i}_x", f"k{i}_y"]] = np.nan
    return [g.reset_index(drop=True) for _, g in d.groupby((d.t.diff() > max_gap).cumsum()) if len(g) >= 5]
def P(g, i): return g[[f"k{i}_x", f"k{i}_y"]].interpolate(limit=3, limit_area="inside").to_numpy()
def metrics(g, hand):
    sh, el, wr = (6, 8, 10) if hand == "R" else (5, 7, 9)
    hip = (P(g, 11) + P(g, 12)) / 2; mid = (P(g, 5) + P(g, 6)) / 2
    torso = np.nanmedian(np.linalg.norm(mid - hip, axis=1))     # 軀幹長做尺:側身都唔會縮到 0
    S, E, W = P(g, sh), P(g, el), P(g, wr)
    rel = pd.DataFrame((W - hip) / torso).rolling(3, center=True, min_periods=1).median().to_numpy()
    v = np.linalg.norm(np.gradient(rel, g.t.to_numpy(), axis=0), axis=1)   # 減去跑動
    a, b = S - E, W - E
    ang = np.degrees(np.arccos(np.clip((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-6), -1, 1)))
    return v, ang, (S[:, 1] - W[:, 1]) / torso                  # 正數 = 手腕高過膊頭
