import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = os.path.expanduser("~/nfl-bdb-2027/nfl-big-data-bowl-2027")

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
    rows.append({"nfl_id": g["nfl_id"].iloc[0], "drill_type": g["drill_type"].iloc[0], "drill_name": g["drill_name"].iloc[0],
                 "max_s": g["s"].max(), "p95_s": g["s"].quantile(0.95), "mean_s": g["s"].mean(),
                 "max_acc": g["a"].max(), "max_dec": g["a"].min(), "path": g["dis"].sum(),
                 "net": np.hypot(g["x"].iloc[-1] - g["x"].iloc[0], g["y"].iloc[-1] - g["y"].iloc[0]),
                 "turn_total": d.sum(), "n_sharp": int(sharp.sum()),
                 "s_at_sharp": g.loc[sharp, "s"].mean(), "dec_at_sharp": g.loc[sharp, "a"].mean()})
ev = pd.DataFrame(rows)
ev["eff"] = ev["net"] / ev["path"].replace(0, np.nan)
FC = ["p95_s", "max_acc", "max_dec", "dec_at_sharp", "s_at_sharp", "eff"]

players = pd.read_csv(os.path.join(BASE, "players.csv"), usecols=["nfl_id", "nfl_position"])
cr = pd.read_csv(os.path.join(BASE, "combine_results.csv"), usecols=["nfl_id", "forty", "ten_yd_split", "vertical", "broad_jump", "ngs_athleticism_score", "ngs_final_score"])
cs = pd.read_csv(os.path.join(BASE, "player_career_successes.csv"))
pp = pd.read_csv(os.path.join(BASE, "player_play.csv"),
                 usecols=["nfl_id", "lined_up_position", "separation_at_pass_forward", "cushion", "yards_after_catch",
                          "pressure_allowed", "peak_pressure_probability_allowed", "dropback_duration",
                          "player_get_off", "time_to_pressure"])
pos = pp["lined_up_position"]

def gmean(mask, col):
    return pp[mask].groupby("nfl_id")[col].mean()

outcomes = {
    "WR": {"wr_sep": gmean(pos.isin(["WR", "SLOT_WR"]), "separation_at_pass_forward"),
           "wr_yac": gmean(pos.isin(["WR", "SLOT_WR"]), "yards_after_catch"),
           "wr_cushion": gmean(pos.isin(["WR", "SLOT_WR"]), "cushion")},
    "CB": {"cb_cushion": gmean(pos.isin(["CB", "SLOT_CB"]), "cushion")},
    "OL": {"ol_pressure": gmean(pos.isin(["G", "T", "C"]), "pressure_allowed"),
           "ol_peak": gmean(pos.isin(["G", "T", "C"]), "peak_pressure_probability_allowed"),
           "ol_dropback": gmean(pos.isin(["G", "T", "C"]), "dropback_duration")},
    "DL": {"dl_getoff": gmean(pos.isin(["EDGE", "INTERIOR_LINE"]), "player_get_off")},
}
groups = {"WR": (["WR"], "SKILL_DRILLS_WR"), "CB": (["CB", "SS", "FS", "DB"], "SKILL_DRILLS_DB"),
          "OL": (["G", "T", "C"], "SKILL_DRILLS_OL"), "DL": (["DE", "DT", "NT", "OLB"], "SKILL_DRILLS_DL")}

generic = {}
for dt, tag in [("FORTY_YARD_DASH", "40"), ("THREE_CONE_DRILL", "cone"), ("SHORT_SHUTTLE", "shuttle")]:
    s = ev[ev["drill_type"] == dt].groupby("nfl_id")[FC].mean()
    s.columns = [f"{c}_{tag}" for c in s.columns]
    generic[tag] = s

STOP = ["forty", "ten_yd_split", "vertical", "broad_jump", "ngs_athleticism_score"]

def r2(cols, frame, ycol):
    cols = list(dict.fromkeys(cols))
    d = frame.dropna(subset=[ycol])
    X = d[cols].astype(float)
    X = X.fillna(X.median())
    pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
    rk = RepeatedKFold(n_splits=5, n_repeats=10, random_state=0)
    return float(np.mean(cross_val_score(pipe, X, d[ycol], cv=rk, scoring="r2")))

print(f"{'angle':4s} {'outcome':12s} {'n':>4s} {'stopwatch':>10s} {'drills':>8s} {'both':>8s} {'d(both-stop)':>13s}")
rows_out = []
for angle, (poss, dtyp) in groups.items():
    ids = players.loc[players["nfl_position"].isin(poss), "nfl_id"]
    dl_ev = ev[ev["drill_type"] == dtyp]
    keep = dl_ev["drill_name"].value_counts()
    keep = keep[keep >= 80].index
    per = dl_ev[dl_ev["drill_name"].isin(keep)].groupby(["nfl_id", "drill_name"])[FC].mean().unstack("drill_name")
    per.columns = [f"{b}_{a}" for a, b in per.columns]
    feat = per.join(generic["40"]).join(generic["cone"]).join(generic["shuttle"]).join(cr.set_index("nfl_id"))
    feat = feat.loc[feat.index.isin(ids)]
    drill_cols = [c for c in feat.columns if any(c.endswith("_" + k) for k in ["p95_s", "max_acc", "max_dec", "dec_at_sharp", "s_at_sharp", "eff"]) and c not in generic["40"].columns]
    for oname, y in outcomes[angle].items():
        d = feat.join(y.rename(oname), how="inner")
        a = r2(STOP, d, oname)
        b = r2(drill_cols, d, oname)
        c = r2(STOP + drill_cols, d, oname)
        rows_out.append(dict(angle=angle, outcome=oname, n=int(d[oname].notna().sum()), stopwatch=round(a, 3),
                             drills=round(b, 3), both=round(c, 3), gain=round(c - a, 3)))
        print(f"{angle:4s} {oname:12s} {len(d):4d} {a:+10.3f} {b:+8.3f} {c:+8.3f} {c - a:+13.3f}")

pd.DataFrame(rows_out).to_csv(os.path.expanduser("~/nfl-bdb-2027/out/angle_search.csv"), index=False)
