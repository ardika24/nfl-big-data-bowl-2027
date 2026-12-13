import os
import pandas as pd

BASE = os.path.expanduser("~/nfl-bdb-2027/nfl-big-data-bowl-2027")
ct = pd.read_csv(os.path.join(BASE, "combine_tracking.csv"),
                 usecols=["nfl_id", "event_id", "entity_type", "drill_type", "drill_name", "attempt",
                          "s", "a", "dis", "dir", "x", "y"])
pl = ct[ct["entity_type"] == "PLAYER"]
print("player frames:", len(pl), "| events:", pl["event_id"].nunique(), "| players:", pl["nfl_id"].nunique())

for dt in ["SKILL_DRILLS_WR", "SKILL_DRILLS_DB", "SKILL_DRILLS_OL", "SKILL_DRILLS_DL", "SKILL_DRILLS_TE",
           "FORTY_YARD_DASH", "THREE_CONE_DRILL", "SHORT_SHUTTLE"]:
    sub = pl[pl["drill_type"] == dt]
    g = sub.groupby("drill_name").agg(events=("event_id", "nunique"), players=("nfl_id", "nunique"),
                                     frames=("event_id", "size"))
    g["frames_per_event"] = (g["frames"] / g["events"]).round(1)
    print("=" * 72)
    print(dt, f"| {sub['event_id'].nunique()} events, {sub['nfl_id'].nunique()} players")
    print(g[["events", "players", "frames_per_event"]].sort_values("events", ascending=False).to_string())

# attempts per event (multi-attempt?)
print("=" * 72)
print("attempts per event:", pl.groupby("event_id")["attempt"].nunique().value_counts().to_dict())
print("frames per event dist:", pl.groupby("event_id").size().describe().round(1).to_dict())
