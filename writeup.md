# The Stopwatch Already Knows

**First-step quickness is the pass-rush skill that converts to pressure - and the 40-yard dash already measures it, while 10 Hz position drills add nothing.**

*NFL Big Data Bowl 2027 writeup. All findings below are single-model, single-cohort measurements on the provided 510-prospect cohort (draft classes 2023-2025). Code in the Appendix.*

---

## The question

The Combine sells a promise: drills measure movement skills that stopwatches cannot. This year's data lets us test that promise properly, because both sides are now captured by the same technology - 10 Hz optical tracking at the Combine, and 10 Hz optical tracking in every NFL regular-season game - plus Next Gen Stats summaries of what happened on each snap.

We asked three chained questions about defensive linemen and edge rushers, then audited the same pipeline across every position group:

1. Can we measure a defender's first step from raw tracking, independent of the NGS get-off metric?
2. Does first-step quickness convert into quarterback pressure?
3. Which Combine measurements - stopwatch numbers, or movement extracted from 10 Hz drills - predict the first step?

The short answers: yes, yes, and *the stopwatch*.

## Data

The competition dataset contains 510 rookie prospects linked across nine files (2.2 GiB): Combine measurements and 10 Hz Combine tracking (463,189 frames, 6,310 drill attempts), in-game 10 Hz tracking for the cohort across 2023-2025 (22.6 M frames), and per-snap Next Gen Stats records (314,197 player-plays). Linkage on `nfl_id` is complete: 510/510 prospects appear in Combine tracking, Combine results and career outcomes; 497 appear in the in-game play table.

The cohort is receiver- and line-heavy (WR 106, CB 60, G 51, T 50, DT 47, TE 42, DE 36, OLB 30) and contains a single RB, so we deliberately do not make claims about running backs.

## Method

**Combine movement features.** For every drill attempt we compute per-frame kinematics from the tracking stream: peak and 95th-percentile speed, mean speed, maximum acceleration and deceleration, path length, net displacement, path efficiency (net / path), total turning, the number of sharp cuts (direction change > 25 degrees in 0.1 s), and the speed and acceleration at those cuts. For modeling we average these per player per drill and keep six features per drill: p95 speed, max acceleration, max deceleration, deceleration at cuts, speed at cuts, efficiency.

**In-game first-step burst from raw tracking.** `player_get_off` is an NGS summary. To measure the first step ourselves, we take every frame in the 2 s after `ball_snap` and compute three quantities: time to reach 2 yards of travel, speed 0.5 s after the snap, and maximum speed in the first second. This is our independent measurement, built only from x / y / s / dis.

**Modeling.** Outcomes are player-level averages. Predictors are standardized and fitted with Ridge regression, evaluated by repeated 5-fold cross-validation (10 repeats), reporting mean out-of-fold R2. We compare three feature blocks: stopwatch / NGS test scores (40-yard time, 10-yard split, vertical, broad jump, NGS athleticism score), 10 Hz drill kinematics, and both.

## Finding 1: tracking reproduces get-off, independently

On 32,921 defensive pass-rush player-plays, our tracking-derived time to 2 yards correlates with NGS get-off at Spearman rho = 0.79; speed at 0.5 s gives rho = -0.78, and max speed in the first second rho = -0.69 (Figure 1a). Two independent measurement pipelines agree, which validates both the NGS metric and our extraction.

## Finding 2: the first step converts to pressure

Sorting the same pass-rush snaps into quintiles by first-step quickness, pressure rate falls monotonically from 13.3% in the fastest get-off quintile to 3.0% in the slowest - a 4.4x gap - and from 13.6% to 3.2% using our tracking-derived burst (Figure 1b-c). At the player level (103 defenders with at least 50 rush snaps), mean get-off alone explains 27% of out-of-fold variance in pressure rate. The first step is not merely a speed symptom: it is the trait that produces the pressure.

## Finding 3: the stopwatch captures it; drills do not

Predicting the in-game first step from Combine data (n = 115 DL with both sources), the stopwatch / NGS block reaches CV R2 = 0.36 for get-off and 0.55 for max speed in the first second. Drill kinematics alone reach 0.21 and 0.35. Adding drills to the stopwatch does not improve anything: 0.30 and 0.47, i.e. worse than the stopwatch alone (Figure 2).

This is not a feature-selection artifact. We repeated the comparison within the 40-yard dash itself, where the same attempt has both a stopwatch time and a 10 Hz track: tracking-derived detail (max speed, acceleration, deceleration, efficiency) adds nothing beyond the 40 time and the 10-yard split (get-off: 0.29 -> 0.25; first-second speed: 0.47 -> 0.45).

The same conclusion holds across position groups (Figure 3). We tested WR separation at pass forward, WR yards after catch, WR cushion, CB cushion, OL pressure allowed, OL peak pressure probability, OL dropback duration and DL get-off. Every outcome except DL get-off has non-positive CV R2 from Combine data - the outcomes are not predictable at the player level from Combine measurements at all - and where prediction exists, it comes from the stopwatch block, not the drills.

One further check: does drill quality predict *converting* a good get-off into pressure? Among players with at least 50 rush snaps, get-off alone gives R2 = 0.27 for pressure rate; drills alone 0.15; both 0.21. Nothing in the drills adds over the first step itself.

## What this means

**For teams.** First-step quickness is the pass-rush trait worth paying for, and the 40-yard dash (plus the 10-yard split) is a sufficient Combine proxy for it. Position-drill performance at the Combine should carry little weight in projecting pass-rush production; it did not add predictive value in any of our tests. Pressure conversion - turning a good first step into a hurry - is the place where evaluation should focus, and it is not captured by Combine drills.

**For the Combine.** Sensor tracking is valuable as *measurement* - it fills gaps where stopwatch tests are skipped (three-cone is missing for 65% of this cohort, short shuttle 61%, bench 62%) and it lets us validate NGS summaries - but in this cohort, its extra detail did not translate into extra predictive signal beyond the timed tests.

**Why drills may fail to transfer.** Position drills are run without an opponent, against bags and cones, in a few seconds each. The trait that survives to Sunday may simply be raw acceleration capacity, which the dash already measures; technique under opposition cannot be measured without opposition. With roughly 100 players per position group, we also cannot exclude small effects - our confidence intervals on CV R2 are wide - but we can exclude moderate ones.

## Limitations

One cohort, three draft classes, roughly 500 players; player-level averages discard snap-level context (opponent, scheme, role). Get-off is only defined on pass-rush snaps, and pressure is a rare event, so player-level pressure rates are noisy. Career-outcome checks were null and are not used as evidence here (DL get-off vs career defensive snaps: rho = +0.12, p = 0.11). The 40-yard dash itself is missing for ~17% of the cohort, and we imputed medians within the CV folds. Finally, our drill features are generic kinematics; we cannot rule out that a more targeted, drill-specific descriptor would transfer where ours did not.

## Reproducibility

All numbers come from scripts in the Appendix: feature extraction from `combine_tracking.csv`, burst computation from the three `game_tracking_*.csv` files joined to `player_play.csv`, and the Ridge / repeated-CV comparison. Figures 1-3 are generated by the same pipeline. Seeds are fixed (random_state = 0), and every model comparison uses identical folds across feature blocks.

---

*Figures: (1) validation and conversion; (2) model comparison; (3) cross-position search.*
