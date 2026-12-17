# Christmas-break finals (launched 2026-12-17, supersedes the arrays below)

The 12-14 arrays were cancelled on 12-16 for the ant maze bug hunt; this is the relaunch, agreed with the user on 12-17. The user is away until 2027-01-12.
The arms, tasks and aggregation rules below still hold. What changed:

- **Code is frozen** in the worktree `code/dreamerv3_finals` (detached). Launcher `sbatch/run_finals.sbatch`, job lists `sbatch/break_*.txt` from `tools/finals/gen_break_params.py`, h3000-h3260.
- **GPUs:** 8 A100 (Director and ours) and 8 V100 (DreamerV3; the HRL arms do not fit on 16 GB).
- **Maze XL runs 8M steps.** Published Director is at ~10 on XL at 4M and solves it at 5-6M. Score window for XL: 7.2-8M, and the paper curve at the same steps.
- **Director is rerun on cartpole, cheetah and hopper:** its worker-entropy normalization was fixed on 12-16 (continuous actions only).
- **Manager horizon of our agent (rule fixed before the results):** "solved" = over the last 10% of the budget, mean return >= 500 and at least half the episodes reach the goal. 800 is used if it solves at least 3 more of its 8 runs (Maze S + M, array 4878530) than 100 does, otherwise 100. One setting for all tasks. If 800 wins, our agent is rerun on the six older tasks. Known risk: on pin pad six (12-09) TD-PER alone solved 5/7 and TD-PER + 800 1/8.
- **If no seed of ours solves Maze M,** our Maze M/L/XL rows stay held until the cause is found (user: do not skip L/XL; no episode-ending-on-flip tests). Director's L/XL rows stay held until Director or ours solves M.
- **RSS ablations (due end of February)** start after 01-12.

| array | name | rows |
|---|---|---|
| 4878530 | mhz (horizon test) | 16 |
| 4878842 | dv3_maze | 15 |
| 4878843 | dv3_rest (Atari, Crafter, DMC) | 35 |
| 4878844 | dv3_late_maze (seeds 5-9) | 15 |
| 4878845 | dv3_late_rest (seeds 5-9, incl. the older six) | 55 |
| 4878855 | og_mazem | 5 |
| 4878856 | og_rest (Crafter, DMC, older DMC) | 40 |
| 4878857 | og_atari | 10 |
| 4878858 | og_mazelxl (held) | 10 |
| by the watcher | ours_{mazem,mazelxl,rest,atari,old} | 46-76 |

**Supervision without Claude:** cron on saion-login1 (:07 and :37) runs `/work/DoyaU/vasilache/work/finals_watch/watch.py` (copy of `tools/finals/watch.py`). It resumes failed, OOM (1.4x memory) and short rows up to 3 times, requeues rows silent for 3h, takes the horizon decision and submits our arrays. It deletes nothing.
Logged Atari steps are frames (4 per agent step), so a finished Atari run reads 200M.
Files there: `last_pass.txt`, `watch.log` (events), `decision.json`, `arrays.tsv`, `tries.json`. Stop it with `crontab -r`.

---

# Finals benchmark (launched 2026-12-14, due 2027-01-12)

Agreed with the user on 2026-12-14.

## Arms
| key | name in the paper | configs |
|---|---|---|
| `paper` | Director (paper) | not run. Digitized curves in `26_04_HRL-paper/figures/motivation/director_published/` |
| `og` | Director (DreamerV3 backbone) | `director director_og pubmatch` |
| `dv3` | DreamerV3 | `dreamerv3 pubmatch` |
| `tdis` | our agent (+ TD-PER) | `director director_og wkr_ent_fixed wkr_v3 goal_som_line goal_even goal_hold_reach goal_hold_done goal_hold_cap8 goal_hold_realsw pubmatch replay_mgrtd replay_is06` |

All arms use size6m, batch 16x64, replay ratio 64 (= Director's "one update every 16 policy steps"), and 4 envs (as in Director).
The arms are launched with `RUN_ENVS=4 DMC_PROPRIO=False` (DMC is pixels only and has no action repeat, as in the paper's Fig. J.1).

## Tasks, in priority order (each line lists ours first, then og, then dv3)
1. Ant Maze M, L, XL: `loconav_ant_maze_{m,l,xl}`, 4M steps, camera + proprioception (paper Fig. 4 caption), 50 Hz, 3000-step episodes.
2. Breakout and Montezuma: `atari_breakout`, `atari_montezuma_revenge` + `dir_atari` (64x64 gray, repeat 4, sticky, all actions), 50M agent steps.
3. Crafter: `crafter_reward`, 4M steps.
4. DMC from pixels: `dmc_{reacher_hard,pendulum_swingup,quadruped_run,walker_run}`, 4M steps.

Phase 1 is seeds 0-4 on all of the above: `sbatch/finals_params.txt`, 150 rows, h1386-h1535.
Phase 2 is seeds 5-9 on every non-Atari task, plus the 6 earlier tasks (pin pad four, five and six, cartpole, cheetah, hopper): `sbatch/finals_seeds59_params.txt`, 210 rows, h1536-h1745.
Phase 2 starts only after phase 1 has finished (SLURM `afterany` dependency, at the user's request). Atari stays at 5 seeds.
The A100 cap is 4 until the user frees the other 4 (expected by around 12-19); after that it is 8.

Expected cost is about 155 A100-days for phase 1 and about 70 for phase 2, against about 208 available. Atari is the uncertain part, at an estimated 4 days per run.

## Supervision
`tools/finals/status.sh ARRAY PARAMS ...` prints BAD, STALE and SHORT rows plus a summary for each array.
The rules are those in memory: archive a run only after sacct reports a terminal state, and never touch a live dir.
A row that failed for a cluster reason is requeued (`scontrol requeue ARRAY_i`, which resumes from its fixed RUN_DIR).
A row that failed because of the code needs the bug fixed first, then a requeue; record the fix in EXPERIMENTS.md.

## Aggregation (decided in advance, so the reading is not chosen after the fact)
- **Per-run score:** the mean episode return over the last 10% of the budget (3.6-4M, or 45-50M for Atari).
  The same window is used for the paper curves, read from the digitized CSVs.
  Paper values near 4M: Ant Maze M ~950, L ~1490, XL ~10; Reacher Hard 819; Pendulum 5; Quadruped Run 716; Walker Run 682; Crafter 7.3; Breakout ~300 at 48M.
- **Sparse tasks** (ant maze, Montezuma, pin pads): also report the fraction of seeds that reach the goal, and the step at which each run sustains half of the maximum.
  Never quote the final last-15 alone.
- **Per task:** mean +- standard error over 10 seeds (5 for Atari), and a Welch t-test of ours against each arm we ran.
  Holm correction across tasks.
- **Aggregate:** scores are normalized per task as `(x - random) / (max - random)`.
  Max is 1000 for DMC, the episode cap for ant maze (3000 steps, of which the agent can at most spend the whole remainder at the goal), and the reward ceiling for pin pads.
  For Atari, Crafter and Montezuma, the human-normalized score is used, or the best arm when no human score exists.
  Report the IQM and mean with stratified-bootstrap 95% CIs (rliable-style, 10k resamples), plus the probability of improvement of ours over og and over dv3.
- **Figures:** made with `tools/collapse_study/compare_paper.py` (the house figure style) and extended to the new tasks.
  The tables use the results-table style (Paper / Director / DV3 / Ours / p).
- **To do before reading out:** re-extract the Montezuma panel from Fig. K.1 (page 20; missing from `figK1_atari.csv`). Check the flagged A.1 Crafter x-span.

## RSS 2027 Stage-2 promises (27_RSS-paper Sec. VI; submitted main.pdf, updated main_stage2.pdf)
| promise | covered by finals? |
|---|---|
| 10 seeds per arm + IQM for each single step (og -> W -> G -> US-SOM = RSS final agent) | **partly**: phase 2 gives og/dv3/tdis 10 seeds on the 6 tasks; W, G, US-SOM (no TD) still at 5 seeds |
| single-factor ablations of W's bundle (fixed eta, retnorm 5-95, no adv-norm, own EMA critic, own optimizer); lr + order/evenness done | **no** |
| evenness: manager code-change size metric + DMC Reacher Hard (G+SOM vs US-SOM) | **no** (Reacher Hard runs only tdis/og/dv3; metric is offline analysis) |
| oracle manager on Cheetah (best reachable goal) to locate the 177-point gap to DV3 | **no** (12-01 oracle test was pin pad only) |
| Director's egocentric Ant Maze | **yes** (phase 1 rows 0-44) |
Also: TD-PER (replay_mgrtd + replay_is06) is not in the RSS paper; it enters as a new step after US-SOM.
Phase 3 (array 4872875, sbatch/finals_rss_params.txt, h1746-h2005) queues the ladder seeds 5-9, the Reacher Hard evenness test and the W leave-one-out ablations behind phase 2; user 12-15: do not cut Atari, let it run. Cheetah oracle still needs design.

## Measured throughput
- 12-15 ~02:00 JST, ant maze, ours, 2h in: about 220k steps/h on M and L, 165k on XL. That is about 18-24h per 4M run, not the 8h estimated.
  The runs are simulator-bound: jit_train takes 0.13 of the time and the rest is MuJoCo ant plus egocentric rendering at ~16 ms/env step, 4 envs stepped serially.
  Running the envs as parallel processes (`run.debug False`) was slower in a CPU test (11 vs 16 fps), so I kept `run.debug True` and changed nothing.
- Revised budget: ant maze is ~38 A100-days per phase (45 runs), against 18 estimated. Phase 1 is now ~175 A100-days and phase 2 ~90, against ~208 available by 01-12.
  Phase 1 should finish about 01-02, and phase 2 will run past 01-12. Phase 3 starts after the user is back.
