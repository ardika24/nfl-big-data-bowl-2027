import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = os.path.expanduser("~/nfl-bdb-2027/out")
feat = pd.read_csv(os.path.join(OUT, "dl_player_features.csv"), index_col=0)
y = feat.pop("y")

burst = pd.read_csv(os.path.join(OUT, "game_burst_per_player.csv"), index_col=0)
df = feat.join(burst).assign(getoff=y)

f40_track = ["max_s_40", "p95_s_40", "max_acc_40", "max_dec_40", "eff_40"]
f40_track = [c for c in f40_track if c in df.columns]
print("40-yard tracking features:", f40_track)

def r2(cols, ycol):
    cols = list(dict.fromkeys(cols))
    d = df.dropna(subset=[ycol])
    X = d[cols].astype(float); X = X.fillna(X.median())
    pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
    rk = RepeatedKFold(n_splits=5, n_repeats=10, random_state=0)
    return float(np.mean(cross_val_score(pipe, X, d[ycol], cv=rk, scoring="r2")))

print(f"{'outcome':10s} {'n':>4s} {'forty':>8s} {'40+split':>9s} {'40+trk':>8s} {'40+spl+trk':>11s}")
for ycol in ["getoff", "t_2yd", "s_max_1s", "s_at_05"]:
    d = df.dropna(subset=[ycol])
    print(f"{ycol:10s} {len(d):4d} {r2(['forty'], ycol):+8.3f} {r2(['forty', 'ten_yd_split'], ycol):+9.3f} "
          f"{r2(['forty'] + f40_track, ycol):+8.3f} {r2(['forty', 'ten_yd_split'] + f40_track, ycol):+11.3f}")
