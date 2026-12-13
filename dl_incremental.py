import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = os.path.expanduser("~/nfl-bdb-2027/nfl-big-data-bowl-2027")
rng = np.random.default_rng(0)

# ---------- rebuild per-event features (same as prelim) ----------
ct = pd.read_csv(os.path.join(BASE, "combine_tracking.csv"),
                 usecols=["nfl_id", "event_id", "entity_type", "drill_type", "time", "x", "y", "s", "a", "dis", "dir"])
ct = ct[ct["entity_type"] == "PLAYER"].sort_values(["event_id", "time"])
rows = []
for eid, g in ct.groupby("event_id", sort=False):
    if len(g) < 8:
        continue
    d = (g["dir"].diff() % 360.0)
    d = d.where(d <= 180, d - 360).abs()
    sharp = d > 25
    rows.append({"nfl_id": g["nfl_id"].iloc[0], "drill_type": g["drill_type"].iloc[0],
                 "max_s": g["s"].max(), "p95_s": g["s"].quantile(0.95), "mean_s": g["s"].mean(),
                 "max_acc": g["a"].max(), "max_dec": g["a"].min(), "path": g["dis"].sum(),
                 "net": np.hypot(g["x"].iloc[-1] - g["x"].iloc[0], g["y"].iloc[-1] - g["y"].iloc[0]),
                 "turn_total": d.sum(), "n_sharp": int(sharp.sum()),
                 "s_at_sharp": g.loc[sharp, "s"].mean(), "dec_at_sharp": g.loc[sharp, "a"].mean()})
ev = pd.DataFrame(rows)
ev["eff"] = ev["net"] / ev["path"].replace(0, np.nan)
fc = ["max_s", "p95_s", "mean_s", "max_acc", "max_dec", "path", "turn_total", "n_sharp", "s_at_sharp", "dec_at_sharp", "eff"]
feat = ev.groupby(["nfl_id", "drill_type"])[fc].mean().unstack("drill_type")
feat.columns = [f"{a}_{b.replace('SKILL_DRILLS_', '').replace('FORTY_YARD_DASH', '40').replace('THREE_CONE_DRILL', 'cone').replace('SHORT_SHUTTLE', 'shuttle')}" for a, b in feat.columns]

# ---------- outcomes ----------
pp = pd.read_csv(os.path.join(BASE, "player_play.csv"),
                 usecols=["nfl_id", "lined_up_position", "player_get_off", "time_to_pressure", "sack", "tackle", "pass_result"])
dl_pos = ["EDGE", "INTERIOR_LINE"]
dl_rows = pp[pp["lined_up_position"].isin(dl_pos)]
y = dl_rows.groupby("nfl_id")["player_get_off"].mean().dropna()

players = pd.read_csv(os.path.join(BASE, "players.csv"), usecols=["nfl_id", "nfl_position", "draft_overall_pick"])
cr = pd.read_csv(os.path.join(BASE, "combine_results.csv"), usecols=["nfl_id", "forty", "ten_yd_split", "ngs_athleticism_score", "vertical", "broad_jump"])
cs = pd.read_csv(os.path.join(BASE, "player_career_successes.csv"), usecols=["nfl_id", "career_games_started", "career_defensive_snaps", "career_games_active"])

dl_ids = players.loc[players["nfl_position"].isin(["DE", "DT", "NT", "OLB"]), "nfl_id"]
df = pd.DataFrame(index=y.index)
df["y"] = y
df = df.join(feat.filter(like="_DL")).join(feat.filter(like="_40")).join(cr.set_index("nfl_id")).join(cs.set_index("nfl_id"))
df["draft_pick"] = players.set_index("nfl_id")["draft_overall_pick"]
print("DL frame:", df.shape, "| y non-null:", df["y"].notna().sum())

# ---------- 5-fold CV R2 (OLS via lstsq, standardized) ----------
def cv_r2(X, yv, folds=200):
    X = np.asarray(X, float); yv = np.asarray(yv, float)
    n = len(yv); scores = []
    for _ in range(folds):
        idx = rng.permutation(n)
        k = max(5, n // 5)
        test = idx[:k]; train = idx[k:]
        mu, sd = X[train].mean(0), X[train].std(0) + 1e-9
        Xt = (X[train] - mu) / sd; Xs = (X[test] - mu) / sd
        Xt = np.c_[np.ones(len(train)), Xt]; Xs = np.c_[np.ones(len(test)), Xs]
        beta, *_ = np.linalg.lstsq(Xt, yv[train], rcond=None)
        pred = Xs @ beta
        ss_res = ((yv[test] - pred) ** 2).sum(); ss_tot = ((yv[test] - yv[train].mean()) ** 2).sum()
        scores.append(1 - ss_res / ss_tot)
    return float(np.mean(scores))

mask = df[["y", "forty"]].notna().all(1)
base_cols = ["forty"]
drill_cols = ["mean_s_DL", "max_acc_DL", "max_dec_DL", "eff_DL", "dec_at_sharp_DL", "turn_total_DL"]
extra_cols = ["ngs_athleticism_score", "ten_yd_split", "vertical", "broad_jump"]
d2 = df.loc[mask]
print(f"\nn for model comparison: {len(d2)}")
print(f"CV R2 forty only            : {cv_r2(d2[base_cols], d2['y']):+.3f}")
print(f"CV R2 forty + NGS/tests     : {cv_r2(d2[base_cols + extra_cols].fillna(d2[base_cols + extra_cols].median()), d2['y']):+.3f}")
print(f"CV R2 forty + DL drills     : {cv_r2(d2[base_cols + drill_cols].fillna(d2[base_cols + drill_cols].median()), d2['y']):+.3f}")
print(f"CV R2 forty + all           : {cv_r2(d2[base_cols + extra_cols + drill_cols].fillna(d2[base_cols + extra_cols + drill_cols].median()), d2['y']):+.3f}")

# ---------- in-game chain: get-off -> pressure/sack ----------
pr = dl_rows[dl_rows["time_to_pressure"].notna()]
m = pr[["player_get_off", "time_to_pressure"]].dropna()
print(f"\nplay-level get-off vs time_to_pressure: rho={spearmanr(m['player_get_off'], m['time_to_pressure']).statistic:+.3f} n={len(m)}")
prs = dl_rows.dropna(subset=["player_get_off"]).copy()
prs["pressure"] = prs["time_to_pressure"].notna().astype(int)
prs["sack"] = pd.to_numeric(prs["sack"], errors="coerce").fillna(0)
q = pd.qcut(prs["player_get_off"], 5, labels=False, duplicates="drop")
print("by get-off quintile (0=fastest):")
print(prs.groupby(q).agg(n=("pressure", "size"), getoff=("player_get_off", "mean"),
                        pressure_rate=("pressure", "mean"), sack_rate=("sack", "mean")).round(3).to_string())

# ---------- career check for DL ----------
d3 = df.dropna(subset=["y", "career_defensive_snaps"])
print("\nget-off vs career (DL):")
for c in ["career_defensive_snaps", "career_games_started", "career_games_active"]:
    mm = d3[["y", c]].dropna()
    print(f"  {c}: rho={spearmanr(mm['y'], mm[c]).statistic:+.3f} p={spearmanr(mm['y'], mm[c]).pvalue:.3f} n={len(mm)}")

# ---------- missingness: tracking vs stopwatch ----------
print("\nDL players with 40-yard stopwatch:", int(df["forty"].notna().sum()), "of", len(df), "with in-game outcome")
print("DL players with DL drill tracking :", int(df["mean_s_DL"].notna().sum()))
