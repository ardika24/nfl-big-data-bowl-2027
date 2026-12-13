# NFL Big Data Bowl 2027 - code appendix

Reproduces every number and figure in the writeup "The Stopwatch Already Knows".

Data: competition files in `~/nfl-bdb-2027/nfl-big-data-bowl-2027/` (9 CSV, 2.2 GiB),
downloaded with the Kaggle CLI after joining the competition.

Environment: Python 3.14 in WSL Ubuntu, packages via `uv run --with pandas --with scipy --with scikit-learn --with matplotlib`.

Run order:

1. `profile_small.py`, `profile_tracking.py` - dataset profile (shapes, nulls, linkage).
2. `combine_inventory.py` - drill inventory per position group.
3. `metric_availability.py` - which in-game NGS metrics are populated per position.
4. `prelim_signal.py` - univariate Spearman screen across all four position groups.
5. `search_angles.py` - systematic stopwatch vs 10 Hz-drill Ridge comparison for every
   candidate outcome; writes `out/angle_search.csv` (Figure 3).
6. `dl_analysis.py` - DL feature frame, Lasso selection and repeated-CV model comparison;
   writes `out/dl_player_features.csv`, `out/lasso_coefs.csv`, `out/dl_models.json`,
   `out/getoff_pressure_quintiles.csv`.
7. `game_burst.py` - first-step burst from raw game tracking (time to 2 yd, speed at
   0.5 s, max speed in the first second) for all 510 prospects; writes
   `out/game_burst_per_play.csv`, `out/game_burst_per_player.csv`.
8. `burst_validate.py` - burst vs NGS get-off agreement, and burst as a modeling target.
9. `pressure_conversion.py` - player-level pressure-rate models.
10. `forty_sensor_vs_watch.py` - within-40-yard comparison: stopwatch vs tracking detail.
11. `make_figs.py` - Figures 1-3 (`out/figs/`).

Seeds are fixed (random_state = 0); every model comparison uses the same folds.
All results are single-cohort (510 prospects, draft classes 2023-2025).
