import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = os.path.expanduser("~/nfl-bdb-2027/nfl-big-data-bowl-2027")
OUT = os.path.expanduser("~/nfl-bdb-2027/out")

pp = pd.read_csv(os.path.join(BASE, "player_play.csv"),
                 usecols=["nfl_id", "game_id", "play_id", "lined_up_position", "player_get_off", "time_to_pressure", "pass_result"])
dl_rows = pp[pp["lined_up_position"].isin(["EDGE", "INTERIOR_LINE"])]
passd = dl_rows[dl_rows["pass_result"].notna()]

burst = pd.read_csv(os.path.join(OUT, "game_burst_per_play.csv"))
m = passd.merge(burst, on=["nfl_id", "game_id", "play_id"], how="inner")
print("DL pass-rush player-plays matched to tracking:", len(m))
for col in ["t_2yd", "s_at_05", "s_max_1s"]:
    mm = m[["player_get_off", col]].dropna()
    r = spearmanr(mm["player_get_off"], mm[col])
    print(f"  {col} vs NGS get-off: rho={r.statistic:+.3f} p={r.pvalue:.2e} n={len(mm)}")

player = m.groupby("nfl_id").agg(t_2yd=("t_2yd", "mean"), s_at_05=("s_at_05", "mean"), s_max_1s=("s_max_1s", "mean"),
                                getoff=("player_get_off", "mean"), n=("t_2yd", "count"))
print(f"\nDL players with pass-rush burst: {len(player)} (median plays {player['n'].median():.0f})")
print(player[["t_2yd", "s_at_05", "s_max_1s", "getoff"]].describe().round(3).to_string())

# ---------- Combine features (reuse saved player features) ----------
feat = pd.read_csv(os.path.join(OUT, "dl_player_features.csv"), index_col=0)
feat = feat.drop(columns=["y"], errors="ignore")
df = player.join(feat, how="inner")
print("\njoined:", df.shape)

STOP = ["forty", "ten_yd_split", "vertical", "broad_jump", "ngs_athleticism_score"]
drill_cols = [c for c in df.columns if any(c.endswith("_" + k) for k in ["p95_s", "max_acc", "max_dec", "dec_at_sharp", "s_at_sharp", "eff"])]

def r2(cols, ycol):
    cols = list(dict.fromkeys(cols))
    d = df.dropna(subset=[ycol])
    X = d[cols].astype(float)
    X = X.fillna(X.median())
    pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
    rk = RepeatedKFold(n_splits=5, n_repeats=10, random_state=0)
    return float(np.mean(cross_val_score(pipe, X, d[ycol], cv=rk, scoring="r2")))

print(f"\n{'outcome':10s} {'n':>4s} {'stopwatch':>10s} {'drills':>8s} {'both':>8s}")
for ycol in ["t_2yd", "s_at_05", "s_max_1s"]:
    d = df.dropna(subset=[ycol])
    print(f"{ycol:10s} {len(d):4d} {r2(STOP, ycol):+10.3f} {r2(drill_cols, ycol):+8.3f} {r2(STOP + drill_cols, ycol):+8.3f}")

# ---------- burst -> pressure ----------
m["pressure"] = m["time_to_pressure"].notna().astype(int)
q = pd.qcut(m["t_2yd"], 5, labels=False, duplicates="drop")
print("\npressure rate by tracking t_2yd quintile (0 = fastest to 2 yd):")
print(m.groupby(q).agg(n=("pressure", "size"), t_2yd=("t_2yd", "mean"), pressure_rate=("pressure", "mean")).round(3).to_string())
