import os
import numpy as np
import pandas as pd

BASE = os.path.expanduser("~/nfl-bdb-2027/nfl-big-data-bowl-2027")
OUT = os.path.expanduser("~/nfl-bdb-2027/out")
os.makedirs(OUT, exist_ok=True)
KEYS = ["nfl_id", "game_id", "play_id"]

parts = []
for yr in (2023, 2024, 2025):
    gt = pd.read_csv(os.path.join(BASE, f"game_tracking_{yr}.csv"),
                     usecols=["nfl_id", "game_id", "play_id", "time", "s", "dis", "event"])
    gt["time"] = pd.to_datetime(gt["time"])
    gt = gt.sort_values(KEYS + ["time"])
    snaps = (gt[gt["event"] == "ball_snap"][KEYS + ["time"]]
             .drop_duplicates(KEYS).rename(columns={"time": "snap_time"}))
    gt = gt.merge(snaps, on=KEYS, how="inner")
    gt["dt"] = (gt["time"] - gt["snap_time"]).dt.total_seconds()
    post = gt[(gt["dt"] >= 0) & (gt["dt"] <= 2.0)].copy()
    post["cumdis"] = post.groupby(KEYS)["dis"].cumsum()
    grp = post.groupby(KEYS)
    t2 = grp.apply(lambda d: d.loc[d["cumdis"] >= 2.0, "dt"].min() if (d["cumdis"] >= 2.0).any() else np.nan)
    s05 = post[(post["dt"] >= 0.45) & (post["dt"] <= 0.55)].groupby(KEYS)["s"].mean()
    smax1 = post[post["dt"] <= 1.0].groupby(KEYS)["s"].max()
    parts.append(pd.DataFrame({"t_2yd": t2, "s_at_05": s05, "s_max_1s": smax1}))
    print(yr, "player-plays with snap:", len(snaps), "| post frames:", len(post))

per_play = pd.concat(parts)
per_play.to_csv(os.path.join(OUT, "game_burst_per_play.csv"))
player = per_play.groupby("nfl_id").agg(t_2yd=("t_2yd", "mean"), s_at_05=("s_at_05", "mean"),
                                       s_max_1s=("s_max_1s", "mean"), n_plays=("t_2yd", "count"))
player.to_csv(os.path.join(OUT, "game_burst_per_player.csv"))
print(player.describe().round(3).to_string())
print("players with burst:", len(player))
