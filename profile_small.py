import os
import pandas as pd

BASE = os.path.expanduser("~/nfl-bdb-2027/nfl-big-data-bowl-2027")


def load(name, **kw):
    df = pd.read_csv(os.path.join(BASE, name), **kw)
    print("=" * 72)
    print(name, df.shape)
    n = df.isna().sum()
    print("null cols:", n[n > 0].to_dict())
    return df


players = load("players.csv")
print(players["nfl_position"].value_counts().to_string())
print("draft_year:", players["draft_year"].value_counts().to_dict())

cr = load("combine_results.csv")
for c in ["forty", "ten_yd_split", "vertical", "broad_jump", "three_cone", "short_shuttle", "bench_reps"]:
    print(c, "null%", round(cr[c].isna().mean() * 100, 1))
print(cr["combine_position"].value_counts().to_string())

ct = load("combine_tracking.csv",
          usecols=["draft_year", "event_id", "nfl_id", "entity_type", "drill_type", "drill_name", "s", "a", "dis", "dir"])
print(ct["drill_type"].value_counts().to_string())
print(ct["drill_name"].value_counts().head(25).to_string())
print("entities:", ct["entity_type"].value_counts().to_dict())
print("tracked players:", ct["nfl_id"].nunique(), "events:", ct["event_id"].nunique())
print("speed max per drill_type (yd/s):")
print(ct.groupby("drill_type")["s"].max().round(2).to_string())

cs = load("player_career_successes.csv")
print(cs.describe().T[["mean", "50%", "max"]].round(2).to_string())

pp = load("player_play.csv",
          usecols=["nfl_id", "game_id", "play_id", "lined_up_position", "coverage_assignment", "pass_result",
                   "expected_points_added", "yards_gained", "time_to_pressure", "quick_pressure",
                   "unblocked_pressure", "coverage_assignment_at_snap"])
print(pp["lined_up_position"].value_counts().head(20).to_string())
print("coverage:", pp["coverage_assignment"].value_counts().head(12).to_dict())
print("time_to_pressure non-null:", int(pp["time_to_pressure"].notna().sum()),
      "| quick_pressure non-null:", int(pp["quick_pressure"].notna().sum()),
      "| unblocked non-null:", int(pp["unblocked_pressure"].notna().sum()))

games = load("games.csv")
print("season:", games["season"].value_counts().to_dict())

ids = set(players["nfl_id"])
print("=" * 72)
print("LINKAGE (nfl_id in players.csv):")
print("  combine_results:", cr["nfl_id"].nunique(), "->", len(set(cr["nfl_id"]) & ids))
print("  combine_tracking:", ct["nfl_id"].nunique(), "->", len(set(ct["nfl_id"].dropna()) & ids))
print("  player_play:", pp["nfl_id"].nunique(), "->", len(set(pp["nfl_id"]) & ids))
print("  career_successes:", cs["nfl_id"].nunique(), "->", len(set(cs["nfl_id"]) & ids))
