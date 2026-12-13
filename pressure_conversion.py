import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = os.path.expanduser("~/nfl-bdb-2027/nfl-big-data-bowl-2027")
OUT = os.path.expanduser("~/nfl-bdb-2027/out")

pp = pd.read_csv(os.path.join(BASE, "player_play.csv"),
                 usecols=["nfl_id", "lined_up_position", "player_get_off", "time_to_pressure", "sack"])
dl = pp[pp["lined_up_position"].isin(["EDGE", "INTERIOR_LINE"])].dropna(subset=["player_get_off"]).copy()
dl["pressure"] = dl["time_to_pressure"].notna().astype(int)
dl["sack"] = pd.to_numeric(dl["sack"], errors="coerce").fillna(0)
player = dl.groupby("nfl_id").agg(getoff=("player_get_off", "mean"), pressure_rate=("pressure", "mean"),
                                  sack_rate=("sack", "mean"), n=("pressure", "size"))
player = player[player["n"] >= 50]
print("DL players with >=50 rush snaps:", len(player))
print(player[["getoff", "pressure_rate", "sack_rate"]].describe().round(3).to_string())

feat = pd.read_csv(os.path.join(OUT, "dl_player_features.csv"), index_col=0)
y = feat.pop("y")
drill_cols = [c for c in feat.columns if any(c.endswith("_" + k) for k in ["p95_s", "max_acc", "max_dec", "dec_at_sharp", "s_at_sharp", "eff"])]
STOP = ["forty", "ten_yd_split", "vertical", "broad_jump", "ngs_athleticism_score"]
df = player.join(feat, how="inner")
print("joined:", df.shape)

def r2(cols, ycol):
    cols = list(dict.fromkeys(cols))
    d = df.dropna(subset=[ycol])
    X = d[cols].astype(float); X = X.fillna(X.median())
    pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
    rk = RepeatedKFold(n_splits=5, n_repeats=10, random_state=0)
    return float(np.mean(cross_val_score(pipe, X, d[ycol], cv=rk, scoring="r2")))

print(f"\n{'outcome':14s} {'n':>4s} {'getoff':>8s} {'stopwatch':>10s} {'drills':>8s} {'getoff+drills':>14s}")
for ycol in ["pressure_rate", "sack_rate"]:
    d = df.dropna(subset=[ycol])
    print(f"{ycol:14s} {len(d):4d} {r2(['getoff'], ycol):+8.3f} {r2(STOP, ycol):+10.3f} {r2(drill_cols, ycol):+8.3f} {r2(['getoff'] + drill_cols, ycol):+14.3f}")
