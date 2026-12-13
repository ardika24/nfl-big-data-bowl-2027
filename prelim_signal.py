import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = os.path.expanduser("~/nfl-bdb-2027/nfl-big-data-bowl-2027")

# ---------- Combine kinematic features per event ----------
ct = pd.read_csv(os.path.join(BASE, "combine_tracking.csv"),
                 usecols=["nfl_id", "event_id", "entity_type", "drill_type", "drill_name", "time", "x", "y", "s", "a", "dis", "dir"])
ct = ct[ct["entity_type"] == "PLAYER"].sort_values(["event_id", "time"])

def ddir(g):
    d = g["dir"].diff() % 360.0
    d = d.where(d <= 180, d - 360)
    return d.abs()

rows = []
for eid, g in ct.groupby("event_id", sort=False):
    if len(g) < 8:
        continue
    d = ddir(g)
    sharp = d > 25
    rows.append({
        "nfl_id": g["nfl_id"].iloc[0],
        "drill_type": g["drill_type"].iloc[0],
        "drill_name": g["drill_name"].iloc[0],
        "max_s": g["s"].max(),
        "p95_s": g["s"].quantile(0.95),
        "mean_s": g["s"].mean(),
        "max_acc": g["a"].max(),
        "max_dec": g["a"].min(),
        "path": g["dis"].sum(),
        "net": np.hypot(g["x"].iloc[-1] - g["x"].iloc[0], g["y"].iloc[-1] - g["y"].iloc[0]),
        "turn_total": d.sum(),
        "n_sharp": int(sharp.sum()),
        "s_at_sharp": g.loc[sharp, "s"].mean(),
        "dec_at_sharp": g.loc[sharp, "a"].mean(),
        "frames": len(g),
    })
ev = pd.DataFrame(rows)
ev["eff"] = ev["net"] / ev["path"].replace(0, np.nan)

feat_cols = ["max_s", "p95_s", "mean_s", "max_acc", "max_dec", "path", "turn_total", "n_sharp", "s_at_sharp", "dec_at_sharp", "eff"]
# per player per drill_type: mean over events of the same drill_type
feat = ev.groupby(["nfl_id", "drill_type"])[feat_cols].mean().unstack("drill_type")
feat.columns = [f"{a}_{b.replace('SKILL_DRILLS_', '').replace('FORTY_YARD_DASH', '40').replace('THREE_CONE_DRILL', 'cone').replace('SHORT_SHUTTLE', 'shuttle')}" for a, b in feat.columns]

# ---------- In-game outcomes per player ----------
pp = pd.read_csv(os.path.join(BASE, "player_play.csv"),
                 usecols=["nfl_id", "lined_up_position", "separation_at_pass_forward", "cushion", "yards_after_catch",
                          "pressure_allowed", "peak_pressure_probability_allowed", "dropback_duration",
                          "player_get_off", "time_to_pressure", "target"])
pos = pp["lined_up_position"]

def agg(mask, cols):
    sub = pp[mask]
    out = sub.groupby("nfl_id")[cols].mean()
    return out

outcomes = {}
wr = agg(pos.isin(["WR", "SLOT_WR"]), ["separation_at_pass_forward", "cushion", "yards_after_catch"])
wr.columns = ["wr_sep", "wr_cushion", "wr_yac"]
outcomes["WR"] = wr
cb = agg(pos.isin(["CB", "SLOT_CB"]), ["cushion"])
cb.columns = ["cb_cushion"]
outcomes["CB"] = cb
ol = agg(pos.isin(["G", "T", "C"]), ["pressure_allowed", "peak_pressure_probability_allowed", "dropback_duration"])
ol.columns = ["ol_pressure_rate", "ol_peak_pressure", "ol_dropback"]
outcomes["OL"] = ol
dl = agg(pos.isin(["EDGE", "INTERIOR_LINE"]), ["player_get_off", "time_to_pressure"])
dl.columns = ["dl_getoff", "dl_ttp"]
outcomes["DL"] = dl

players = pd.read_csv(os.path.join(BASE, "players.csv"), usecols=["nfl_id", "nfl_position"])
pmap = players.set_index("nfl_id")["nfl_position"]

groups = {"WR": ["WR"], "CB": ["CB", "SS", "FS", "DB"], "OL": ["G", "T", "C"], "DL": ["DE", "DT", "NT", "OLB"]}
for angle, poss in groups.items():
    ids = players.loc[players["nfl_position"].isin(poss), "nfl_id"]
    X = feat.loc[feat.index.intersection(ids)]
    Y = outcomes[angle]
    common = X.index.intersection(Y.index)
    print("=" * 72)
    print(f"ANGLE {angle}: combine players={len(X)}, with in-game outcome={len(common)}")
    res = []
    for yc in Y.columns:
        y = Y.loc[common, yc]
        for fc in X.columns:
            x = pd.to_numeric(X.loc[common, fc], errors="coerce")
            y = pd.to_numeric(Y.loc[common, yc], errors="coerce")
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() < 40 or x[m].nunique() < 5 or y[m].nunique() < 3:
                continue
            try:
                rho, p = spearmanr(x[m], y[m])
            except Exception:
                continue
            if np.isfinite(rho):
                res.append((yc, fc, rho, p, int(m.sum())))
    r = pd.DataFrame(res, columns=["outcome", "feature", "rho", "p", "n"]).sort_values("rho", key=abs, ascending=False)
    print(r.head(12).to_string(index=False))
