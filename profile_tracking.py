import os
import pandas as pd

BASE = os.path.expanduser("~/nfl-bdb-2027/nfl-big-data-bowl-2027")

for yr in (2023, 2024, 2025):
    path = os.path.join(BASE, f"game_tracking_{yr}.csv")
    rows = 0
    players = set()
    events = {}
    ssum, smax, n = 0.0, 0.0, 0
    for ch in pd.read_csv(path, usecols=["nfl_id", "event", "s"], chunksize=3_000_000):
        rows += len(ch)
        players.update(ch["nfl_id"].unique())
        for k, v in ch["event"].fillna("(null)").value_counts().items():
            events[k] = events.get(k, 0) + v
        s = ch["s"].dropna()
        ssum += float(s.sum())
        smax = max(smax, float(s.max()))
        n += len(s)
    print("=" * 72)
    print(f"game_tracking_{yr}: rows={rows:,} players={len(players)} mean_s={ssum / max(n, 1):.2f} max_s={smax:.2f}")
    print("top events:", dict(sorted(events.items(), key=lambda x: -x[1])[:8]))
