import os
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LassoCV
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

BASE = os.path.expanduser("~/nfl-bdb-2027/nfl-big-data-bowl-2027")
OUT = os.path.expanduser("~/nfl-bdb-2027/out")
os.makedirs(OUT, exist_ok=True)

# ---------- event features ----------
ct = pd.read_csv(os.path.join(BASE, "combine_tracking.csv"),
                 usecols=["nfl_id", "event_id", "entity_type", "drill_type", "drill_name", "time", "x", "y", "s", "a", "dis", "dir"])
ct = ct[ct["entity_type"] == "PLAYER"].sort_values(["event_id", "time"])
rows = []
for eid, g in ct.groupby("event_id", sort=False):
    if len(g) < 8:
        continue
    d = (g["dir"].diff() % 360.0)
    d = d.where(d <= 180, d - 360).abs()
    sharp = d > 25
    rows.append({"nfl_id": g["nfl_id"].iloc[0], "event_id": eid, "drill_type": g["drill_type"].iloc[0], "drill_name": g["drill_name"].iloc[0],
                 "max_s": g["s"].max(), "p95_s": g["s"].quantile(0.95), "mean_s": g["s"].mean(),
                 "max_acc": g["a"].max(), "max_dec": g["a"].min(), "path": g["dis"].sum(),
                 "net": np.hypot(g["x"].iloc[-1] - g["x"].iloc[0], g["y"].iloc[-1] - g["y"].iloc[0]),
                 "turn_total": d.sum(), "n_sharp": int(sharp.sum()),
                 "s_at_sharp": g.loc[sharp, "s"].mean(), "dec_at_sharp": g.loc[sharp, "a"].mean(),
                 "t_peak": g["time"].iloc[int(g["s"].values.argmax())]})
ev = pd.DataFrame(rows)
ev["eff"] = ev["net"] / ev["path"].replace(0, np.nan)

dl = ev[ev["drill_type"] == "SKILL_DRILLS_DL"]
keep_drills = dl["drill_name"].value_counts()
keep_drills = keep_drills[keep_drills >= 80].index.tolist()
print("DL drills kept (>=80 events):")
print(dl[dl["drill_name"].isin(keep_drills)].groupby("drill_name").agg(events=("event_id", "nunique"), players=("nfl_id", "nunique")).to_string())

FC = ["p95_s", "max_acc", "max_dec", "dec_at_sharp", "s_at_sharp", "eff"]
sub = dl[dl["drill_name"].isin(keep_drills)]
per = sub.groupby(["nfl_id", "drill_name"])[FC].mean().unstack("drill_name")
short = {"PASS_RUSH_DRILL": "prush", "RUN_THE_HOOP_DRILL": "hoop", "BODY_CONTROL_DRILL": "body",
         "RUN_AND_CLUB_DRILL": "club", "FOUR_BAG_AGILITY_DRILL": "bag", "FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION": "wave"}
per.columns = [f"{short.get(b, b)}_{a}" for a, b in per.columns]

# 40-yard / cone / shuttle generic features
for dt, tag in [("FORTY_YARD_DASH", "40"), ("THREE_CONE_DRILL", "cone"), ("SHORT_SHUTTLE", "shuttle")]:
    s = ev[ev["drill_type"] == dt].groupby("nfl_id")[["max_s", "p95_s", "max_acc", "max_dec", "eff"]].mean()
    s.columns = [f"{c}_{tag}" for c in s.columns]
    per = per.join(s, how="outer")

# ---------- outcome & context ----------
pp = pd.read_csv(os.path.join(BASE, "player_play.csv"),
                 usecols=["nfl_id", "lined_up_position", "player_get_off", "time_to_pressure", "sack"])
dl_rows = pp[pp["lined_up_position"].isin(["EDGE", "INTERIOR_LINE"])]
y = dl_rows.groupby("nfl_id")["player_get_off"].mean()
players = pd.read_csv(os.path.join(BASE, "players.csv"), usecols=["nfl_id", "nfl_position"])
cr = pd.read_csv(os.path.join(BASE, "combine_results.csv"), usecols=["nfl_id", "forty", "ten_yd_split", "ngs_athleticism_score", "vertical", "broad_jump"])
cs = pd.read_csv(os.path.join(BASE, "player_career_successes.csv"), usecols=["nfl_id", "career_defensive_snaps", "career_games_started"])

dl_ids = players.loc[players["nfl_position"].isin(["DE", "DT", "NT", "OLB"]), "nfl_id"]
df = pd.DataFrame({"y": y}).join(per).join(cr.set_index("nfl_id")).join(cs.set_index("nfl_id")).loc[lambda d: d.index.isin(dl_ids)]
df.to_csv(os.path.join(OUT, "dl_player_features.csv"))
print(f"\nDL player-feature frame: {df.shape}")

# ---------- repeated CV model comparison ----------
def cvr2(cols, frame, imp="median"):
    cols = list(dict.fromkeys(cols))
    d = frame[["y"] + cols].dropna(subset=["y"])
    X = d[cols].fillna(d[cols].median())
    pipe = make_pipeline(SimpleImputer(strategy=imp), StandardScaler(), LassoCV(alphas=np.logspace(-3, 2, 60), cv=5, max_iter=50000))
    rk = RepeatedKFold(n_splits=5, n_repeats=20, random_state=0)
    return float(np.mean(cross_val_score(pipe, X, d["y"], cv=rk, scoring="r2")))

stopwatch = ["forty", "ten_yd_split", "vertical", "broad_jump", "ngs_athleticism_score"]
drills = [c for c in per.columns if any(c.startswith(k) for k in short.values())]
models = {
    "40-yard only": ["forty"],
    "stopwatch/NGS tests": stopwatch,
    "40-yard + NGS": ["forty"] + stopwatch,
    "DL drill kinematics": drills,
    "40-yard + DL drills": ["forty"] + drills,
    "everything": ["forty"] + stopwatch + drills,
}
res = {k: cvr2(v, df) for k, v in models.items()}
print("\nRepeated 5-fold CV R2 (Lasso, 20 repeats):")
for k, v in res.items():
    print(f"  {k:24s} {v:+.3f}")

# ---------- Lasso on 40 + drills to see what survives ----------
d = df[["y"] + ["forty"] + drills].dropna(subset=["y"])
X = d[["forty"] + drills].fillna(d[["forty"] + drills].median())
pipe = make_pipeline(StandardScaler(), LassoCV(alphas=np.logspace(-3, 2, 60), cv=5, max_iter=50000))
pipe.fit(X, d["y"])
coefs = pd.Series(pipe[-1].coef_, index=X.columns).sort_values(key=abs, ascending=False)
print(f"\nLasso alpha={pipe[-1].alpha_:.4f}; surviving features (|coef|>0):")
print(coefs[coefs.abs() > 1e-6].round(3).to_string())
coefs.round(4).to_csv(os.path.join(OUT, "lasso_coefs.csv"))

json.dump({"cv_r2": res, "lasso_alpha": float(pipe[-1].alpha_),
           "lasso_selected": coefs[coefs.abs() > 1e-6].round(3).to_dict()},
          open(os.path.join(OUT, "dl_models.json"), "w"), indent=2)

# ---------- downstream: get-off -> pressure (per-play) ----------
prs = dl_rows.dropna(subset=["player_get_off"]).copy()
prs["pressure"] = prs["time_to_pressure"].notna().astype(int)
prs["sack"] = pd.to_numeric(prs["sack"], errors="coerce").fillna(0)
q = pd.qcut(prs["player_get_off"], 5, labels=False, duplicates="drop")
tab = prs.groupby(q).agg(n=("pressure", "size"), getoff=("player_get_off", "mean"),
                        pressure_rate=("pressure", "mean"), sack_rate=("sack", "mean")).round(3)
print("\nPressure by get-off quintile (0 = fastest first step):")
print(tab.to_string())
tab.to_csv(os.path.join(OUT, "getoff_pressure_quintiles.csv"))
