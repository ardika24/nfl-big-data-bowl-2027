import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = os.path.expanduser("~/nfl-bdb-2027/nfl-big-data-bowl-2027")
OUT = os.path.expanduser("~/nfl-bdb-2027/out")
FIGS = os.path.join(OUT, "figs")
os.makedirs(FIGS, exist_ok=True)
plt.rcParams.update({"figure.dpi": 200, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

# ---------- Fig 1: validation + conversion ----------
pp = pd.read_csv(os.path.join(BASE, "player_play.csv"),
                 usecols=["nfl_id", "game_id", "play_id", "lined_up_position", "player_get_off", "time_to_pressure", "pass_result"])
dl = pp[pp["lined_up_position"].isin(["EDGE", "INTERIOR_LINE"])]
m = dl[dl["pass_result"].notna()].merge(pd.read_csv(os.path.join(OUT, "game_burst_per_play.csv")),
                                       on=["nfl_id", "game_id", "play_id"], how="inner")
m["pressure"] = m["time_to_pressure"].notna().astype(int)
m.to_csv(os.path.join(OUT, "dl_pass_rush_plays.csv"), index=False)

fig, ax = plt.subplots(1, 3, figsize=(9, 2.8))
d = m[["t_2yd", "player_get_off"]].dropna()
hb = ax[0].hexbin(d["t_2yd"], d["player_get_off"], gridsize=40, cmap="viridis", mincnt=1)
ax[0].set_xlabel("tracking: time to 2 yd after snap (s)")
ax[0].set_ylabel("NGS get-off (s)")
ax[0].set_title("a. Tracking burst replicates get-off\nSpearman rho = 0.79 (n = 32,921)")
fig.colorbar(hb, ax=ax[0], label="player-plays")

for k, (col, name) in enumerate([("player_get_off", "NGS get-off"), ("t_2yd", "tracking: time to 2 yd")]):
    q = pd.qcut(m[col], 5, labels=False, duplicates="drop")
    g = m.groupby(q)["pressure"].agg(["mean", "size"])
    ax[1 + k].bar(range(len(g)), 100 * g["mean"], color="#2a6f97" if k == 0 else "#c1666b")
    ax[1 + k].set_xticks(range(len(g)), [f"Q{i+1}" for i in range(len(g))])
    ax[1 + k].set_xlabel(f"{name} quintile (Q1 = fastest)")
    ax[1 + k].set_ylabel("pressure rate (%)")
    ax[1 + k].set_title(f"{'b' if k == 0 else 'c'}. Pressure rate by first-step quintile\n{100*g['mean'].iloc[0]:.1f}% vs {100*g['mean'].iloc[-1]:.1f}%")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig1_validation_conversion.png"))
plt.close(fig)

# ---------- Fig 2: model comparison ----------
feat = pd.read_csv(os.path.join(OUT, "dl_player_features.csv"), index_col=0)
y = feat.pop("y")
burst = pd.read_csv(os.path.join(OUT, "game_burst_per_player.csv"), index_col=0)
df = feat.join(burst).assign(getoff=y)
drill_cols = [c for c in df.columns if any(c.endswith("_" + k) for k in ["p95_s", "max_acc", "max_dec", "dec_at_sharp", "s_at_sharp", "eff"])]
STOP = ["forty", "ten_yd_split", "vertical", "broad_jump", "ngs_athleticism_score"]

def r2(cols, ycol):
    cols = list(dict.fromkeys(cols))
    d = df.dropna(subset=[ycol])
    X = d[cols].astype(float); X = X.fillna(X.median())
    pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
    rk = RepeatedKFold(n_splits=5, n_repeats=10, random_state=0)
    return float(np.mean(cross_val_score(pipe, X, d[ycol], cv=rk, scoring="r2")))

models = {"Stopwatch / NGS": STOP, "Drill kinematics": drill_cols, "Both": STOP + drill_cols}
res = {}
for ycol in ["getoff", "s_max_1s"]:
    res[ycol] = {k: r2(v, ycol) for k, v in models.items()}
pd.DataFrame(res).to_csv(os.path.join(OUT, "fig2_model_r2.csv"))

fig, ax = plt.subplots(figsize=(4.6, 2.8))
x = np.arange(len(models))
for j, (ycol, label, colr) in enumerate([("getoff", "NGS get-off", "#2a6f97"), ("s_max_1s", "tracking: max speed 0-1 s", "#6a994e")]):
    vals = [res[ycol][k] for k in models]
    ax.bar(x + (j - 0.5) * 0.38, vals, width=0.36, color=colr, label=label)
ax.set_xticks(x)
ax.set_xticklabels(list(models))
ax.set_ylabel("repeated 5-fold CV $R^2$")
ax.axhline(0, color="k", lw=0.6)
ax.legend(frameon=False, fontsize=7)
ax.set_title("Combine features -> in-game first step (DL, n=115)")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig2_model_comparison.png"))
plt.close(fig)

# ---------- Fig 3: where signal exists (angle search) ----------
tab = pd.read_csv(os.path.join(OUT, "angle_search.csv"))
tab["label"] = tab["angle"] + ": " + tab["outcome"]
fig, ax = plt.subplots(figsize=(6.2, 2.8))
w = 0.38
ax.bar(range(len(tab)), tab["stopwatch"], width=w, color="#2a6f97", label="stopwatch / NGS tests")
ax.bar(np.arange(len(tab)) + w, tab["both"], width=w, color="#c1666b", label="+ 10 Hz drill kinematics")
ax.set_xticks(np.arange(len(tab)) + w / 2, tab["label"], rotation=35, ha="right", fontsize=6.5)
ax.axhline(0, color="k", lw=0.6)
ax.set_ylabel("repeated 5-fold CV $R^2$")
ax.legend(frameon=False, fontsize=7)
ax.set_title("Prediction of in-game NGS outcomes across position groups")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig3_angle_search.png"))
plt.close(fig)
print("figs written:", sorted(os.listdir(FIGS)))
print(pd.DataFrame(res).round(3).to_string())
