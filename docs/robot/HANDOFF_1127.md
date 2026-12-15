# Handoff 2026-11-27 (overnight 11-26 → 11-27, autonomous)

> **CORRECTION (11-27 evening):** curiosity was never active — its ensemble and gate head were not in any
> optimizer group (bonus exactly 0 in every run). The "posture off + curiosity" seeds are really posture off
> alone, and the no-curiosity controls charge too once run to ~2.7e6 (e45121 8.2/life). So: **posture off is
> what brought charging back (6 of 9 flat seeds by ~2.5–3e6)**; curiosity is untested. Fixed and relaunched
> (e45143–52, incl. the HRL time-scale sweep). Everything below that credits curiosity should read "posture off".


Plan: AFFECT_PLAN.md "Sequence of steps". Run log: AFFECT_RUNS.md (bottom). All sim, no A100, nothing committed.

## Result in one line
Charging is back in the retina/mesh/face world with **flat agent + posture pain off + curiosity** (4/4 seeds;
~7 charges/life, ~285 s lives at 3e6). That is the base. The hand-coded literature steering **starves** the
robots in every seed.

![base pick](../figs/arena_base_pick_1127.png)

## What ran and what it showed
- **Why step 3 failed** (e45085–96, 12 runs, 3e6, 0 charges): posture pain forbade the bumper-riding gait that
  every charging run had used; robots balanced (upright ~0.75) and starved. Vision ruled out (retina sees the
  charger as well as the old fovea), charger has no collision. Pain from 5° + gaze fix (e45105–12): also 0.
  Figure: `docs/figs/arena_why_no_charging_1126.png`.
- **Posture off** (e45113–14, 3e6): bumper gait back (upright 0.2) but still ≈ 0.1–0.2 charges/life.
  **+ curiosity 0.002** (e45115–16, e45127–28): all 4 seeds charge (7.1, 2.8, 12.5, 2.6 at 2.9–3e6).
  In this richer world curiosity is required; in the old split-vision world it was not.
- **HRL** (main 02c8f19 ported into the robot tree; fear on the worker): V 1 of 3 seeds charges (1.4/life),
  US-SOM + surprise 0/2, worker-done cap 8 0/2 at 1.6e6. HRL robots do balance without posture pain
  (upright 0.6–0.8). Curiosity is not wired into HRL, so the fair HRL comparison is the no-curiosity flat
  control (e45121–24, ≤ 0.6): HRL is not clearly better. **Decision: stay flat.**
- **Step 3, readout only** on e45115/16: videos (3D with faces + top-down) and an event figure. Arousal
  rises at charge starts and when meeting the other robot, dominance falls at hits, pleasure dips right after a
  meal (the pad jumps away when charging ends — an artefact of the moving charger).
  ![feelings](../figs/feel_events_e45116_1127.png)
  Media: /work/DoyaU/vasilache/work/affect_scratch/roll/{e45115,e45116}_arena_A_none_nopost_cur_s*.mp4,
  top_*.mp4, top_*_summary.png.
- **Step 4, hand-coded steering** (e45129–30 A, e45133–34 C): ≈ 0 charges, lives 72–108 s vs 110–290 s.
  Steered robots drive ~2× faster (speed 0.55–0.63 vs 0.14–0.29; drain grows with speed) with collapsed policy
  entropy (0.5 vs 1.9); horizon scale ≈ 1. Ablations running: without DA vigour (e45135–36), without NA
  temperature (e45137–38) — at 0.5–0.7e6 both still starve, too early.
- **Phase C** on the base (e45131–32 none): s0 1.7 charges/life at 1.8e6, s1 not yet.
- HRL + neuromodulators wired (faces from the manager's extrinsic value; act-time steering on the worker; matched
  imagination incl. 5-HT for both levels); smoke-tested on IAS. Unused for now since flat is the base.

## Running now
Saion: e45121–26 (P100, HRL/flat controls), e45127–30 (V100). IAS: none (off-limits until 12-05). Ablations moved to Saion V100 as e45139–42. Code snapshots: Saion
/work/.../affect_scratch/code_affect_1126d, IAS ~/robot_runs/code_affect_1127a.

## Decisions taken
1. Base = flat + posture off + curiosity 0.002 (energy-gated). Balance does not emerge in it (robots ride a
   bumper); posture pain blocks learning to feed, so emergent balance needs another route (later; HRL balances
   on its own, which is worth a look).
2. Step 3 (readout only) counted as done for phase A; videos above.
3. Step 4 rule set as written is harmful: find which rule (ablations), then fix it (e.g. vigour only when
   energy is high, or temperature bounded) before running phases A/B/C × 3 seeds.

## Next steps
1. Read e45135–38: drop or rescale the culprit rule, rerun step 4 (A, C; none vs baseline vs random) × 3 seeds.
2. Phase C step 3 videos when e45131 is past ~2.5e6.
3. Optional: curiosity under HRL (would make the HRL comparison fair).
4. Archive finished runs (IAS runs stay on IAS).
