import os
import pandas as pd

BASE = os.path.expanduser("~/nfl-bdb-2027/nfl-big-data-bowl-2027")
cols = ["nfl_id", "lined_up_position", "target", "route_ran", "separation_at_pass_forward", "cushion",
        "yards_after_catch", "dropback_duration", "pressure_allowed", "sack_allowed",
        "peak_pressure_probability_allowed", "player_get_off", "time_to_pressure", "quick_pressure",
        "blitzing", "sack", "tackle", "coverage_assignment", "team_coverage_man_zone"]
pp = pd.read_csv(os.path.join(BASE, "player_play.csv"), usecols=cols)
print("rows:", len(pp))
pos = pp["lined_up_position"]
for c in ["target", "route_ran", "separation_at_pass_forward", "cushion", "yards_after_catch",
          "dropback_duration", "pressure_allowed", "sack_allowed", "peak_pressure_probability_allowed",
          "player_get_off", "time_to_pressure", "quick_pressure", "blitzing", "sack", "tackle"]:
    nn = pp[c].notna()
    if nn.sum() == 0:
        print(f"{c}: 0"); continue
    top = pos[nn].value_counts().head(5).to_dict()
    print(f"{c}: {int(nn.sum())} non-null | top positions: {top}")
print("team_coverage_man_zone:", pp["team_coverage_man_zone"].value_counts().to_dict())
print("coverage_assignment non-null:", int(pp["coverage_assignment"].notna().sum()))
