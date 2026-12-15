# Handoff 2026-11-30 (weekend 11-27 → 11-30, autonomous)

Plan: AFFECT_PLAN.md "Sequence of steps" + "Status". Run log: AFFECT_RUNS.md (bottom). Talk artifact (v15+):
https://claude.ai/artifact/WVrGtf4KpNqn4xrBdHVsXx — "Where we are" has a status line per question, plots and media.
All sim on Saion V100/P100 (no IAS, no A100). Nothing committed.

## One-paragraph summary
Flat robots with posture pain off learn to feed (no curiosity needed); HRL robots learn to stand but not to feed.
Two bugs found and fixed: curiosity never trained (its modules were in no optimizer group), and "matched imagination"
clipped imagined actions before the policy gradient, which silently blocked every run with neuromodulators in
imagination. After the fix, step 4 is clear in phase A: the hand-coded literature steering (and random modulation of the
same size) stops the robots learning to feed (0/3 and 0/2 vs 3/3 without). Single knobs: serotonin (horizon) alone is
harmless — that robot feeds (4.3 charges/life at 2.1 M); noradrenaline (action noise) alone reproduces the failure so far.

## Per question
1. **Step 4 / why steering fails** — *answered for A.* `docs/figs/step4_A_1130.png`; media: steered robot pinned at a wall
   (`affect_talk/media/base_e45177.gif`, `top_base_e45177.mp4`). Cause chain: (a) bug in `_temper` (clip in imagination,
   fixed 11-29; 16 runs had failed with it, incl. all-neutral controls); (b) after the fix, the knobs at the baseline's
   ranges still stop learning, informative or random. Single knobs at 2.1 M: 5-HT 4.30 ✔, NA 0.14, DA 0.08, ACh 0.10
   (NA lies on a bumper like the full baseline).
2. **Real curiosity** — *no.* `docs/figs/q3_hrl_1129.png` (left): 4 seeds mean ≈ 2 charges/life at 3 M vs ≈ 4.5 without;
   onset not earlier. Media: `flat_cur_e45144.gif`, `flat_cur_e45144_voice.mp4`.
3. **HRL time scales** — *no.* Goals 0.12 / 0.5 / 1 s with separate manager/worker horizons + curiosity: ≤ 0.15
   charges/life at 3 M (6 seeds), but upright 0.5–0.85 (flat 0.2). Media: `hrl_k32_e45145.gif` (balances, never feeds).
4. **64 px retina** — *trending no, slow.* Needed a new low-memory conv (`DREAMERV3_CONV_IMPL=auto`, `CONV_IMPL=auto` in
   run_robot_life.sbatch; ~2.3× slower). At 2.3–2.8 M: ≤ 0.3 charges/life (48 px had mostly begun by then).

## Built this weekend
Voice (source-filter calls, two-ear hearing, `env.arena.voice`, `tools/voice_synth.py`), eyes that follow the gaze
(parallax-corrected, verified by render), `env.arena.cam_fov`, rule `random` (step-4 control), HRL+curiosity and
per-level HRL horizons (`agent.mgr_horizon_scale`, `wkr_horizon_scale`), `tools/feel_social.py`, `tools/feel_events.py`,
media chain `affect_scratch/roll/media_chain.sh`. Readout-only showcase with sound: `readout_e45174_voice.mp4`.

## Decisions taken
- Base: flat agent, posture pain off, no curiosity, 48 px (HRL and curiosity did not help; 64 px pending).
- Step 4 needs gentler knobs before A/B/C × 3 seeds: running half- and quarter-strength baselines.

## Running now
Single knobs e45183–86 (V100, at 2.1 M), half/quarter baseline e45187–90 (V100, 0.2 M), 64 px e45157–60 (P100, with
continuation jobs). 2-hourly check continues and updates the artifact.

## Next steps
1. Pick the knob ranges that do not stop learning (half/quarter results), drop or shrink NA noise if it is the culprit.
2. Step 4 at that strength: A and C, 3 seeds, vs none and random.
3. Learned voice (`voice: action`) on the base.

## Update 11-30 21:00 JST
- Single knobs at 3 M (s0): **5-HT only 9.25 charges/life, earlier onset than no modulation** (none: 5.6); DA 0.82 (delayed);
  ACh 0.18, NA 0.14 (blocked). Figure `docs/figs/single_knobs_1130.png`. More seeds running (e45191–94).
- Q4 answered **no**: 64 px 70° at 3 M 0.01 / 0.18 (`docs/figs/q4_eye64_1130.png`). Stay at 48 px.
- Artifact v17.

## Wrap-up 11-30 evening (session ends)
**Baseline first** (Alex): no voice/HRL/eye/phase B–C runs until the hand-coded baseline feeds. Running (Saion V100, code
snapshot /work/.../affect_scratch/code_affect_1129b): e45187–90 (all four knobs at half / quarter strength), e45191–94
(5-HT only s1/s2, NA only s1, ACh only s1). Judge at 3 M vs none (e45175/76/79). Likely next: baseline = 5-HT (+ DA if it
only delays) with NA and ACh off or much weaker; then 3 seeds vs none and random, then phase C.
Tools: status `python <job tmp>/status.py "<glob>"` = tools/affect_status.py, plots: tools/affect_curves_example.py (edit G and the output name).
The 2-hourly check was session-only and stops with this session.
