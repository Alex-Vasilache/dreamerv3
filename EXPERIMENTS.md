# DreamerV3 HRL — Experiment Log

Director-style hierarchical RL on DreamerV3. Companion working paper:
`code/26_04_HRL-paper/main.tex` (the `paper/` directory in this repo is a stale
earlier draft).

This log was reset on **2026-09-01**. Everything before that date is preserved
verbatim in `EXPERIMENTS_ARCHIVE_20260901.md`, which carries the two earlier
archives (`..._20260809.md`, `..._20260713.md`) behind it. Nothing was deleted —
only the sections still worth reading every day are repeated here.

**Structure:** §1 Conventions · §2 Live board · §3 Dead ends · §4 Config flags &
metrics reference.

---

## 1. Conventions

- **Naming.** Runs are `e{N}_{env}…`; `N` is global and monotonic, never reused. A requeue
  with a tweak gets a new `N`; a literal restart keeps it. SLURM job name = run name.
- **Scores.** DMC episode return (max 1000). Reported as last-10/15-episode mean and best
  trailing-10/15 window ("peak"). Single seed unless stated — treat all orderings as
  provisional until replicated.
- **Scales.** `small` = size6m, 32×32, 1×V100 (or pinned P100). `BIG` = `director_match`
  (deter 1024, 512-wide MLPs, CNN depth 64), 64×64, batch 16×64, imag 16, train_ratio 64,
  native conv, 1×A100-80GB. All cross-recipe comparisons are within-scale.
- **Standard metrics** (from `metrics.jsonl`, `train/` prefix):

| Metric | Key | Meaning |
|---|---|---|
| mask_frac | `goal/mask_frac_mean` | fraction of L=8 blocks edited per decision |
| K | `goal/mgr_duration_mean` | mean hold length (steps between decisions) |
| **blk/step** | mask_frac × 8 / K | avg blocks edited per env step (Director = 1.0; lower = sparser) |
| worker reliability | `wkr_goal_rew` | mean per-step cosine to goal (healthy 0.32–0.46; collapse-zone 0.14–0.23) |
| sparse-task life | `epstats/reward_rate` | dead floor ≈1e-4; **alive bar = 1e-2 by 1M steps** (e124 ref) |
| manager signal | `mgr_extr_adv` | healthy ~0.01–0.02 sustained; collapse = spike then ≈0 permanently |

  Caveat: low blk/step from a long hold (large K) is not per-decision sparsity — always
  report mask_frac and K alongside. Post-2026-07-10, mask stats are valid-slot-weighted
  (NOT comparable to earlier runs, which were ~75% weighted to the last imagined decision).
- **Recipe names** (used everywhere below):
  - **combined** = masked edits (`prob_entropy`: rate→0.3 + per-block entropy→0.5) +
    variable durations (Lagrangian on |E[dur]−τ_d|, tol 0.1) + struct 200. Formerly "Group D"/"D-fix".
  - **plain var-K** = variable durations with weak fixed prior (reg 0.01→τ_d), no mask, struct 0.
  - **mask-only** = masked edits at fixed K=8, struct 200.
  - **pure Director** = base hierarchy, defaults only (fixed K=8, whole-code overwrite, no struct).
  - **+countdown** = `worker_timed_goals`: normalized steps-left appended to worker policy+value
    inputs (HiTS-style timed subgoals). **+struct-adapt** = `goal_struct_adapt` multiplier.

### How to update this document

- **At launch** (same session as `sbatch`): add the run to the §2 live board (exp, job id,
  recipe name from the glossary above, task/scale, one-line question) and write its
  pre-registered entry in §6 — hypothesis, quantitative expectation against a named
  reference value, and explicit "→ if X then Y" branches — **before results exist**. New
  mechanisms get a 3k-step smoke first; record the smoke job id.
- **When results land**: fill the ledger row in §5 (last-N score, peak, one-line verdict
  referencing the §6 branch that fired); remove the run from the live board; if it changes
  a conclusion, add/amend a finding in §3 (new findings get the next F-number; supersede,
  don't delete) or an entry in §4 (dead ends). Refresh the §2 prose and best-configs block
  if the state of the art moved. Update `paper/main.tex` in the same session (CLAUDE.md §Paper).
- **Cancellations**: mark in the live board with step count, the metric that justified it,
  and what comparator it lost to; move to the ledger + §4 if it establishes a dead end.
  Archive the run dir to the bucket before deleting from `/work` (CLAUDE.md §Archiving).
- **Corrections**: never silently rewrite history. When a past interpretation turns out
  wrong, keep the correction visible as part of the relevant finding (F14 style: state the
  old reading, the new one, and the evidence that flipped it).
- **Bugs / infra gotchas** → §7 (with fix date and affected run range). **New config flags
  or template knobs** → §8, defaults preserving old behavior.
- **Style**: this file stays condensed — findings and verdicts, not narratives. Long
  analysis lives in the session that produced it and in the paper; if a section outgrows
  its job, compress it here and rely on `EXPERIMENTS_ARCHIVE_20260809.md` + git for the
  full text. Experiment numbers are global and monotonic; never reuse or renumber.

---


---

## 2. Live board

### Unattended operation, 2026-09-08 to ~2026-11-01

Everything below runs without intervention. What is in place, and what is not:

| piece | job | lifetime | what it does |
|---|---|---|---|
| training arrays | `bench_*` | until their tasks finish | `--requeue` plus a USR1 self-requeue at walltime, with a fixed `RUN_DIR`, so preemption and walltime resume from the last checkpoint |
| watchdog | `bench_watchdog` | self-renewing to 2026-11-01 | resubmits any run that stopped without finishing; reclaims `logdir/replay` from finished runs |
| journal | `bench_journal` | self-renewing to 2026-11-01 | appends a status snapshot every 30 min to `/work/.../bench_journal.log` |

Both infrastructure jobs have a 3-day walltime and trap USR1 shortly before it
to submit their own successor, so neither needs a human to restart it.

**The watchdog detects death by staleness**, not by an exit code: it resubmits a
run whose `metrics.jsonl` has not been written for 45 minutes and which has no
live job behind it. Keying off `rc != 0` -- the first version -- misses
`scancel`, OOM kills and node failures, which is how e795 sat dead for 25 hours.
Three checks guard against double-submitting, and `bench_droplist.txt` holds
runs that were deliberately abandoned, since a cancelled run is otherwise
indistinguishable from a crashed one.

**It finds runs by marker, not by job-id prefix, and reads each run's own
target.** Both were wrong until 2026-09-08. Discovery was a glob on
`j4706*`/`j4707*`, and job ids only go up, so the 42 `director_og` and `size50m`
runs submitted later had no watchdog behind them and did not appear in
`bench_status.sh`; it now selects the dirs whose `job.env` names the benchmark's
wandb project. The target was a hardcoded 1.09M, which is right for the
`size6m` arms and wrong for `director_og` and `size50m`, both of which run 4M --
under the widened glob that constant would have called a 4M run finished at 27%
and reaped its replay, the one thing that makes it resumable. Both scripts now
read `run.steps` from the run's own `logdir/config.yaml`.

**Space.** Archiving to `/bucket` **cannot** be automated: it is read-only on
compute nodes, which is why the 2026-09-04 SLURM cleanup job archived nothing
and correctly refused to delete. The watchdog instead deletes `logdir/replay`
from runs that have reached target -- multi-GB of raw experience needed only to
resume -- keeping `ckpt`, `ckpt_milestones`, `config.yaml`, `metrics.jsonl` and
`scores.jsonl`. First pass reclaimed 55 GB from 20 runs. `/work` sits at ~340 GB
of 10 TB, so space is not expected to bind.

**Still manual, for whoever returns first:** archiving finished runs to
`/bucket` (login node only, `SKIP_REPLAY=1` is now moot for reaped runs since
replay is already gone). `git push` worked again on 2026-09-08 and the backlog
is on the remote; the rebase there picked up an Apple-GPU commit made from
another machine, whose `resolve_platform` is the identity on Linux, so requeued
jobs re-reading the tree are unaffected.

**Reading the state:** `bash sbatch/bench_status.sh -v`, or the journal log for
a timeline.



**e735–e788 launched 2026-09-04** — the benchmark matrix. 54 runs: three
configs x six tasks x three seeds, one GPU each, 1.1M env steps at replay
ratio 256. Arrays `4706650` (a100, 36), `4706651` (v100, 12), `4706660`
(p100, 6); watchdog `4706677`; log `job_logs/bench_20260904_204028.tsv`.
W&B project **`dreamerv3-bench-2026-09`**.

| config | what it is |
|---|---|
| `dreamerv3` | flat DreamerV3, no hierarchy. The control. |
| `director` | hierarchy + Director's categorical goal VAE |
| `som_lip` | hierarchy + SOM/Lipschitz VQ goal VAE |

Tasks: `dmc_cheetah_run`, `pinpad_six`, `dmc_hopper_hop`, `pinpad_five`,
`dmc_cartpole_swingup`, `pinpad_four`. Submission order is seed-major then
environment then config, so a full seed-0 sweep of all six environments and
all three arms is in flight before any seed-1 run starts, and within a cell the
order is director -> som_lip -> dreamerv3.

**This is the first batch on DreamerV3 hyperparameters throughout** (38f8bf6,
856ffb8), so nothing in the archive is a valid comparator — not even the
2026-09-01 batch. What changed: lr 4e-5 / wd 0.0, `manager_policy.unimix` 0.01,
`mgr_retnorm` percentile, fixed manager entropy instead of the AutoAdapt,
`director_stable` deleted, replay 5e6, and `size6m` in place of
`director_match`. That last one is the big one: **3.94M parameters against
107M**, because `size6m` is DreamerV3's ladder rung at deter 1024 and satisfies
their scaling rules (deter = 8*units, classes = units/16, depth = units/16)
while `director_match` ran deter 1024 against units 1024 — a 107M model with a
6M recurrent state.

**Question:** does the hierarchy beat flat DreamerV3 at all, on a matched and
now-honest hyperparameter set, and does the SOM/Lipschitz goal AE beat
Director's on the sparse pinpad tasks where the collapse lives?

**Pre-registered expectations.** On the three DMC tasks all three arms should
be close; DreamerV3 reaches ~800+ on cheetah at 1M steps and the hierarchy has
never bought anything on dense control, so a large gap in *either* direction
there means something is misconfigured rather than interesting. The claim under
test is pinpad. Director's pinpad curve has peaked near 1M and decayed in every
batch we have run; if the decay is a replay-eviction artifact it should be gone
here, because replay 5e6 against 1.1M steps never evicts. -> If Director still
peaks and decays with a non-evicting buffer, eviction is ruled out and the
trigger is in the algorithm. -> If it holds, the whole 2026-08 collapse
programme was chasing a buffer-size artifact.

**e789–e824 added 2026-09-04 22:50** — the paired exploration-floor arm.
`director` and `som_lip` with `mgr_expl_perc01` layered on (36 runs, seed-major,
arrays `4706728` p100 / `4706729` short-a100). Everything else is identical to
e735–e788, so the pairs differ only in `mgr_expl_retnorm.limit`.

**Why.** Measured across all 15 HRL runs of the first batch, both arms and four
tasks, the manager's exploration return is 0.19–0.55 against a `perc` floor of
1.0. `perc` returns `max(limit, hi−lo)`, so **the exploration stream is never
normalized, in any run, on any task**, while the extrinsic stream (return ~17
on cheetah) is normalized properly. Where extrinsic reward is exactly 0 — every
pinpad task until the first pad sequence is found — that leaves `mgr_adv_mag`
at 4e-4 against 8e-2 on cheetah, and manager entropy pinned at its 16.64-nat
ceiling (measured 16.47 on pinpad_six against 1.76 on cheetah).

The cause is a unit mismatch rather than a broken normalizer: the exploration
reward is a per-dim *mean* of squared reconstruction error over 1024 deter
dims, so it is intrinsically ~1e-3, while the floor is absolute and was chosen
for a task-reward stream. DreamerV3 never met this because it has one stream;
Director avoids it with per-stream `std`.

`perc` is kept rather than switched to `meanstd` because `meanstd` divides by
the running std unconditionally, and would keep handing the manager a
unit-scale advantage built from noise once the goal AE reconstructs everything
equally well. A floor gives the wanted annealing for free: real novelty
structure → divide by the real range → signal; structure gone → range falls
under the floor → advantage decays → entropy returns to maximum.

**0.1 is provisional.** It is ~1/3 of the estimated current 5–95 range, but
propagating the measured spread gives 0.07–0.8 — the uncertainty is entirely in
how correlated reconstruction errors are along a trajectory, which the logs
could not settle. `mgr/rscale_expl` is now logged; set the floor from that
rather than from this arithmetic. **Read it first: if it equals the configured
limit, the stream is still clamped.**

**Branches.** → If the paired arm's manager entropy falls below the ceiling on
pinpad while the baseline's stays pinned, the floor was suppressing the
exploration signal and 0.1 (or lower) becomes the default. → If both stay
pinned, `mgr_expl_weight` is the binding constraint instead, not the normalizer.

**Measured while setting this up** (size6m, one GPU per run):

| GPU | conv | env fps | GPU mem | ETA for 1.1M |
|---|---|---|---|---|
| A100-80GB | native | 24.2 | 2.4 GB (3%) | ~12.6 h |
| V100-16GB | reference | 7.8 | 4.2 GB (26%) | ~39 h |
| P100-16GB | reference | 7.2 | 3.8 GB (24%) | ~42 h |

Two standing answers from that. **One GPU per run is enough everywhere** — the
old multi-V100 scripts used four because the 107M model needed ~59 GB, and at
3.94M a single 16 GB card is 4x oversized. **A GPU cannot be shared between
runs** despite 2.4 GB of an 80 GB A100 being nothing: the cluster exposes
`GresTypes = gpu,mic` with no MPS or shard type, so SLURM hands out whole GPUs.

**Two bugs found by launching it**, both fixed in 856ffb8:

- `som_lip` died on every V100 within two minutes (`agent.py:254 assert all
  finite`) while running fine on A100. `goal_vq_enc/dec` use `norm: none`
  because a norm would undo the Lipschitz bound, and an unnormalized trunk in
  bfloat16 goes non-finite. `goal_vq.dtype: float32` is what `LipMLP.dtype`
  exists for. Applied to A100 too, so the arm is not bf16 on one card and f32
  on another.
- The partition split assigned runs by index mod 9, but algorithm is index
  mod 3, so every P100 task was `dreamerv3` and every V100 task was
  `director`/`som_lip`. The unit of assignment is now a *cell* — the three
  arms for one (environment, seed) — so the arms being compared always ran on
  identical hardware.


### First results (2026-09-05 08:00, ~36% of the matrix)

Two runs finished, both flat `dreamerv3` at seed 0:

| run | task | last-15 | best |
|---|---|---|---|
| e737 | `dmc_cheetah_run` | **910.5** | 923.5 |
| e740 | `pinpad_six` | 0.0 | 0.0 |

**The flat control reproduces published DreamerV3 on cheetah** (~800–900 at 1M)
with a 4.19M-parameter `size6m` model, against the ~200M `size200m` that v3
uses for its own `dmc_vision` benchmark. That is a useful calibration: the
harness, the config and the 30x-smaller model are all sound, and any deficit
elsewhere is not "our DreamerV3 is broken".

**The hierarchy is far behind on dense control.** At comparable steps on
cheetah: flat 910.5, `som_lip` 418.3, `director` 166.7. Manager skill entropy
there is ~1.5 of a possible 16.64 nats, i.e. the manager has collapsed onto
essentially one goal and the worker is chasing a constant target. That is the
predicted consequence of `manager_actent_adapt: False` — DreamerV3's fixed
`actent` 3e-4 is calibrated for a worker-sized action space against
percentile-normalized returns, and nothing holds an 8x8 categorical open.
A `mgr_actent_adapt` block exists to restore the controller, but **e825–e828
were cancelled before running on 2026-09-05 and the probe was not taken**. The
DMC ordering therefore stands unattributed: we know the manager collapses onto
one goal under the fixed coefficient, and we do not know whether restoring the
controller recovers the deficit.

**Nothing has scored on pinpad_six**, in any arm, flat or hierarchical, at
~980k steps. One run has found reward on a pinpad task at all: e781
(`som_lip`, pinpad_five, seed 2) at last-15 192.7 after 104 episodes.

**The exploration floor works directionally.** On pinpad_six the paired arm
(floor 0.1) has manager advantage 0.00844 against the baseline's 0.00096 —
8.8x, exactly the 1.0/0.1 ratio — and manager entropy has come off its ceiling
to 13.06 against 15.13. But `mgr/rscale_expl` still reads exactly 0.1000, so
the stream is *still* clamped and the true 5–95 range is below 0.1. The new
`mgr/range_expl` metric logs the unclamped range so the floor can be set from a
measurement rather than the arithmetic that produced 0.1.

### Standings at 2026-09-06 09:00 (17 of 90 runs finished, 37% of env steps)

Best run per cell, **single seeds, so treat every ordering as provisional**.
`last-15` episode return; `*` marks a run still in flight (~520-590k steps).

| task | dreamerv3 | director | som_lip | director+expl | som_lip+expl |
|---|---|---|---|---|---|
| `dmc_cartpole_swingup` | **858.9** | 528.2 | 744.9 | 704.0 | 704.0 |
| `dmc_cheetah_run` | **910.5** | 338.7 | 282.1 | 361.4* | 381.1* |
| `dmc_hopper_hop` | **336.8** | 0.0 | 65.1 | 65.1 | — |
| `pinpad_four` | **381.3** | 0.0 | 12.0 | 234.0 | 326.7 |
| `pinpad_five` | **297.3** | 0.0 | 2.0 | — | 0.0 |
| `pinpad_six` | 0.0 | 0.0 | 0.0 | 0.0* | 0.0* |

**Flat DreamerV3 leads every task**, including the sparse pinpad ones the
hierarchy exists for. Director's paper claims the opposite there, so either the
hierarchy is misconfigured or something about this setup differs from theirs in
a way we have not identified. Do not read this as "hierarchy does not work"
yet: it is one seed per cell, and the manager is in a state we already know is
degenerate (below).

**The exploration floor is the largest single effect measured.** On
`pinpad_four` it moves the HRL arms from 0.0/12.0 to **234.0/326.7**. That is
direct confirmation of the diagnosis behind e789-e824: with `perc`'s floor at
1.0 the exploration return (0.19-0.55) was never normalized, so on a task whose
extrinsic reward is 0 the manager had almost no gradient. Lowering the floor to
0.1 gave it one. Note `mgr/rscale_expl` still reads exactly 0.1000, so the
stream is *still* clamped and a lower floor should help further --
`mgr/range_expl` now logs the unclamped range to set it from.

**Open, and the most likely reason the HRL arms trail:** manager skill entropy
sits at ~1.5 of a possible 16.64 nats on dense tasks under the fixed
`actent: 3e-4` (`manager_actent_adapt: False`). A manager collapsed onto one
goal makes the worker chase a constant target. The `mgr_actent_adapt` block
restores Director's controller but **was deliberately not run**, so this stays
a hypothesis with no experiment attached.

**Nothing has scored on `pinpad_six` in any arm**, flat or hierarchical, at
~1.09M steps.

## Pinpad collapse: the world model, not the worker (e1031–e1053, 2026-09-30/10-01)

**Question.** In every `director director_og` pinpad_four/five run (both sizes)
the sequence is found by 0.1–0.3M, then lost by ~0.5M (size6m) / ~1M (size50m)
and never recovered. The collapse coincides with the worker's goal reward
jumping 0.25 → 0.45. Is the worker's learning the cause, or a correlate?

**Method.** Causal freezes: `agent.freeze_{worker,goal,manager,model}_at`
(new, `embodied/jax/opt.py`) hold a module group's parameters exactly fixed —
no gradient step, no weight decay — from 75k updates (~150k env steps), after
the sequence is found and before the goal-reward jump. `director director_og
collapse_<arm>`, pinpad_four, size6m, 3 seeds, 1.2–2M steps, gpu-a100/short-a100
(arrays 4738154, 4738292, 4738427/8, 4738651; tsv in `job_logs/collapse_*`).
Wandb project `dreamerv3-collapse-2026-09`.

| arm (frozen at 150k) | score 0.1–0.3M | 0.6–0.9M | 0.9–1.2M | goal reward 0.1–0.3M → 0.6–0.9M |
|---|---|---|---|---|
| control (old e924/30/36) | 229 | 23 | 0 | 0.27 → 0.52 |
| control (e1031/35/39) | 239 | 51 | 0 | 0.27 → 0.48 |
| worker | 220 | 22 | 9 | 0.33 → **0.69** |
| manager | 63 | 0 | – | 0.45 → 0.56 |
| manager + world model | 146 | 21 | 4 | 0.34 → 0.43 |
| worker + goal AE | 232 | 198 | 211 | 0.14 → 0.01 |
| goal AE | 241 | 160 | 136 | 0.19 → 0.00 |
| goal AE + world model | 185 | 201 | **252** | 0.29 → 0.28 |
| **world model** | 244 | **254** | **247** | 0.25 → 0.23 |

**Findings.**
1. **The worker's learning is a correlate, not the cause.** Freezing the worker
   does not prevent the collapse (3/3 seeds collapse, ~100–200k later than
   control). The goal-reward jump happens anyway — larger, to 0.69 — with the
   worker's weights fixed, so that jump was never the worker improving.
2. **World-model learning is necessary for the collapse.** Freezing the world
   model alone holds 3/3 seeds at ~250 to 1.2M, with the worker, goal AE and
   manager all still learning; with the goal AE also frozen, 3/3 hold. In all six
   the goal-reward jump never happens and imagined reward stays tied to real
   reward (imagined/real reward ratio 4.4–6.6 in the held runs vs. imagined 0.04–0.11 against real ≈ 0 in
   collapsed controls).
3. Freezing the goal AE alone (world model drifting) breaks the goal channel
   (goal reward → 0) and degrades partially (136); freezing worker + goal AE
   holds (211) — with the goal channel dead, the frozen worker acts as a fixed
   task policy. A frozen manager collapses at once, and still collapses with the
   world model frozen too (the learning worker/goal AE move under it).

**Not separated by these arms.** Freezing the world model fixes both (a) the
feature space that goals are decoded into and scored in, and (b) the
imagination model (dynamics + reward head) the manager and critic train in.
Either drift could be the mechanism. A world-model freeze is also not a fix:
the agent stops learning a model of new experience. Single task (pinpad_four),
single size (size6m), 3 seeds, ≤1.2M steps for the frozen-model arms.
e1044's run was interrupted once (cancelled in error, resumed from its run dir).

### Follow-up: do goal codes change meaning? (`tools/code_drift.py`, 2026-10-01)

Decoded each code with each milestone checkpoint and found the nearest real
probe state (cosine_max, each checkpoint in its own feature space), so only a
change of *meaning* registers, not a change of coordinates. Fraction of codes
still pointing within 2 grid cells of the same place 500k steps later
(chance ≈ 5–10%): size6m controls 33–62%, worker-frozen 38–50%,
**world-model-frozen 68–81%**, **size50m controls 67–85%**. Over 0.5→4M every
control re-assigns its codes almost completely. So meaning drift is real and
the world model drives it — but the size50m runs collapse (0.9–1M) while
their codes are as stable as in the non-collapsing frozen-model runs, so
meaning drift alone does not explain the collapse there. The other route —
the world model re-expressing the *same* places in new coordinates — remains.
Worker+goal-AE-frozen runs: the frozen decoder's goals still point at the
right places (66–82%) while their cosine to the current state is ~0.05.

### e1054–e1059: worker conditions on the goal code (launched 2026-10-01)

`agent.worker_goal_input: code` (new): the worker sees the manager's raw 8×8
code instead of the decoded goal; its reward is still cosine_max to the
decoded goal. 3 seeds (e1054–56) + matched control (e1057–59, same commit),
pinpad_four, size6m, `director director_og`, 1.2M steps, array `4740404`.

**Prediction.** If coordinate drift in the worker's goal input is what breaks
the hierarchy, the code arm holds its score past the control's ~0.45M
collapse. → If it collapses like the control, the coordinate route through
the goal input is not the cause; next suspect is meaning drift (anchor the
goal AE, EMA target) or drift in the worker's *state* input. → Early
discovery may be slower (the worker must learn every code from reward with no
state-space generalisation); compare first sustained-50 crossings.

**Result (2026-10-01, all 6 complete at ~1.2M): the code input does not
prevent the collapse — the second branch fired.**

| arm | score 0.1–0.3M | 0.6–0.9M | 0.9–1.2M | goal reward 0.1–0.3M → 0.6–0.9M |
|---|---|---|---|---|
| control (e1057/58/59) | 237 / 244 / 192 | 53 / 2 / 0 | 3 / 1 / 0 | 0.27 → 0.52 |
| worker sees code (e1054/55/56) | 269 / 220 / 179 | 58 / 1 / 23 | 0 / 0 / 0 | 0.26 → 0.55 |

Discovery is not slower (both arms cross 50 by ~0.1M) and the goal-reward
jump comes at the same point (~0.3M) and size. So coordinate drift in the
worker's goal input is not the route: with the decoded goal removed from the
worker's input, the world model still breaks the hierarchy. Remaining routes:
meaning drift of the codes (the reward target D_t(z) still moves) and drift in
the worker's *state* input. The jump appearing here too, with a fixed symbolic
goal input, says rising cosine_max reward comes from the decoded goals / state
features becoming easier to match, not from what the worker is shown.

### e1068–e1076: world-model drift fixes, phase 1 (launched 2026-10-02, array 4742298)

**Question.** Freezing the world model stops the pinpad collapse (3/3). Two
differences from TF Director could keep our world model moving: (a) the HRL
replay value losses (3 critics x 0.3) backprop into enc/RSSM (`repval_grad`),
which Director never does; (b) we update the world model once per 2 env steps
(4x32 at ratio 64), Director once per 16 (16x64 at ratio 64), at the same lr.
Also fixed a bug first: the HRL replay value targets used the reward head's
prediction instead of the real replayed reward (flat v3 uses the real one);
real reward is now the default, `agent.repval_pred_reward` restores the old.

All `director director_og`, pinpad_four, size6m, 2M steps, 3 seeds; controls
are e1057–e1059 (old predicted-reward code, 1.2M) and the earlier freeze-study controls.

| arm | runs | change | expected if it is the cause |
|---|---|---|---|
| `wm_realrew` | e1068–e1070 | real rewards in replay value targets | small; target quality only |
| `wm_norepgrad` | e1071–e1073 | + `repval_grad False` | sequence held past 0.6M |
| `wm_b64 wm_oldrew` | e1074–e1076 | batch length 64, lr 2.5e-5 on all 3 optimizers (updates x lr = Director's), old reward | later discovery, then held |

Phase 2, e1077–e1079 (array 4742428, queued 2026-10-02 18:45): `wm_norepgrad wm_b64` with real rewards. Chosen over `wm_realrew` because at 0.65M norepgrad held 3/3 while realrew had collapsed on 2/3.

### Result, e1068–e1079 (2026-10-03 04:30): the critic gradient into the world model causes the collapse

pinpad_four, 3 seeds per arm. Sustained-50 crossing (first 50k bin from which
the next 200k stay >= 50) and window means of episode score:

| arm | runs | cross-50 | 0.5–1M | 1–1.5M | 1.5–2M | 3–4M |
|---|---|---|---|---|---|---|
| control (old code) | e1057–59 | 0.05M | 57 / 2 / 5 | 5 / 1 / 0 | – | – |
| `wm_realrew` | e1068–70 | 0.05M | 47 / 0 / 153 | 12 / 0 / 7 | 0 / 0 / 0 | – |
| **`wm_norepgrad`** | e1071–73 | 0.05M | 243 / 270 / 269 | 256 / 277 / 288 | 258 / 275 / 292 | 263 / 283 / 288 (all three to 4M) |
| `wm_b64 wm_oldrew` | e1074–76 | 0.15–0.40M | 245 / 251 / 211 | 197 / 209 / 161 | 120 / 94 / 130 (0 by 2M) | – |
| `wm_norepgrad wm_b64` | e1077–79 | 0.20–0.30M | 275 / 240 / 237 | 286 / 239 / 248 | 279 / 245 / 243 | – |

**Reading.** Stopping the HRL replay value losses from backpropagating into
enc/RSSM (`agent.repval_grad False`, what TF Director does) removes the
collapse: 3/3 hold to 3.6M with no decline, and the worker goal-reward jump
that accompanied every collapse never happens (stays ~0.22). Real rewards in
the repval targets alone change nothing (3/3 collapse). Batch length 64 with
lr/4 (Director's update budget) only delays it (collapse at ~1.7–2M, 3/3).
Adding batch 64 to the gradient fix holds equally but finds the sequence
later, so `wm_norepgrad` alone is the recommended setting. Figure:
`/work/DoyaU/vasilache/work/collapse_figs/wmfix_pinpad4.png`.

### e1080–e1094: `wm_norepgrad` on the other benchmark tasks (launched 2026-10-02 20:00)

At 1M steps on pinpad_four `wm_norepgrad` held 3/3 (248–275) while
`wm_realrew` declined on 3/3 and `wm_b64` slipped 290→190, so the
world-model gradient fix alone goes to the other tasks: `director director_og
wm_norepgrad steps4m`, 3 seeds, 4M steps, against the benchmark's director_og
baselines e919–e936 (same budget). pinpad_five/six e1080–e1085 on V100 (array
4742471); cartpole/cheetah/hopper e1086–e1094 on P100 nodes 11–14 (array 4742472).
Expected: pinpad five/six keep the sequence past ~1M (baselines lose it by
1–1.5M); DMC scores within seed noise of the baselines (no harm).

### e1095–e1112: batch length 64 with the fix, at the normal lr (launched 2026-10-05, array 4743866)

`director director_og b64 steps4m`: batch 4x64 at train_ratio 64, lr 1e-4 on
all optimizers, `hrl_repval_grad False` (the HRL default since 2026-10-05),
real replay rewards; all six benchmark tasks x 3 seeds, 4M steps, A100, 128G
(`job_logs/b64_*.tsv`; e1095–97 pinpad_six, e1098–100 pinpad_five, e1101–03
pinpad_four, e1104–06 cartpole, e1107–09 cheetah, e1110–12 hopper). Unlike
`wm_b64`, nothing else changes. Question: does a world model trained on 64-step
windows help Pin Pad Six discovery? Compare against e1080–e1094 (same, at 32).

**Default change (2026-10-05).** `agent.hrl_repval_grad: False` now gates the
HRL replay value gradient into enc/RSSM; flat runs keep `repval_grad: True`.
Add `wm_oldgrad` last to reproduce any HRL run up to e1079 (except the
`wm_norepgrad` arms). Pinned by `embodied/tests/test_hrl_repval_grad.py`.

### Result, e1230–e1289 (2026-10-09 19:40): matched protocol, 5 seeds

Late window 3–4M, mean ± sd over 5 seeds (per-seed in brackets for the
bimodal cells). Figure `26_04_HRL-paper/figures/motivation/pubmatch_vs_published.{pdf,png}`.

| task | Director (`director_og`) | DreamerV3 | Director, published (3.87M) |
|---|---|---|---|
| pinpad_four | 271 ± 9 | **382 ± 1** | ~115 |
| pinpad_five | **210 ± 12** | 161 ± 150 [316, 0, 9, 187, 291] | ~88 |
| pinpad_six | **69 ± 94** [0, 0, 173, 0, 170] | 0 | ~0 |
| cartpole | 692 ± 32 | **845 ± 11** | ~545 |
| cheetah | 511 ± 38 | **728 ± 57** | ~495 |
| hopper | **333 ± 82** | 225 ± 109 [one seed 33] | ~335 |

Our Director matches or beats the published 53M Director everywhere at 3.9M
params. It is the only agent to solve Pin Pad Six (2 of 5 seeds) and is more
reliable on Pin Pad Five; flat DreamerV3 leads on pinpad_four, cartpole and
cheetah.

### e1230–e1289: protocol matched to the published Director (launched 2026-10-07, array 4745769)

Fair comparison with Hafner et al. 2022: images only (DMC joint state dropped;
all earlier DMC runs had `--env.dmc.proprio True`, i.e. image + joint state,
which the published `dmc_vision` agent never saw), action repeat 1, 4M env
steps, 16x64 batches at replay ratio 64 (one update per 16 env steps), 4
parallel envs (was 8), 5 seeds. Both our agents:
`director director_og pubmatch` (WM fix on, size6m, 4.2M params) and
`dreamerv3 pubmatch` (flat, 2.9M params; NB this puts DreamerV3 off its own
1.1M @ ratio 256 recipe). 6 tasks x 5 seeds x 2 agents; ordered seed by seed
(e1230-41 seed 0, Director then DreamerV3, tasks pinpad_four/five/six,
cartpole, cheetah, hopper; +12 per seed). Launcher: `RUN_ENVS=4
DMC_PROPRIO=False`. A100, 128G (`job_logs/pubmatch_*.tsv`).

### e1300–e1329: OG+v3 — DreamerV3 actor-critic on the matched protocol (launched 2026-10-09, array 4751548)

**"+v3" tag (fixed 2026-10-09):** an HRL arm's actor-critic settings taken from
DreamerV3 instead of TF Director — return normalization (perc 5–95, floor
1.0), manager exploration-return floor 0.02, no advantage normalization, fixed
entropy 3e-4 on manager and worker, EMA target critic (0.02/step, slowreg 1.0),
LaProp lr 4e-5 wd 0, horizon 333. Protocol and world-model fixes are NOT part
of the tag.

Config `director mgr_expl_perc002 pubmatch`, everything else as e1230–e1289's
Director arm (`director director_og pubmatch`): 4M steps, ratio 64, 16x64,
image-only DMC, 4 envs, WM fix on, size6m. 6 tasks x 5 seeds, seed-ordered
(e1300–e1305 seed 0, ... e1324–e1329 seed 4; pinpad_four/five/six, cartpole,
cheetah, hopper). A100, 128G (`sbatch/pubv3_params.txt`, `job_logs/pubv3_*.tsv`).

**Hypothesis:** unknown sign; v3 won nothing at size6m in the Sept benchmark,
but that was on the old protocol with the WM bug.
**Decision rule (set before results):** when 8 runs remain, compare to the
e1230–e1289 Director arm per task on the 3–4M late window (Welch t, 5 v 5
seeds; whole-curve shape and stability as secondary). Take +v3 as the base for
the goal-AE arms only if it is better overall; equal or slightly worse -> keep
`director_og`. Next: SOM, LiP, SOM+LiP on the chosen base, 6 tasks x 5 seeds.

### Decision, OG vs OG+v3 (2026-10-11 01:40): keep `OG`

Taken with 24/30 v3 runs finished (5v3 to 5v5 seeds per task), when the last v3
task started. `tools/collapse_study/compare_v3.py`; late = 3–4M mean, p = exact permutation.

| task | OG | OG+v3 | diff | p |
|---|---|---|---|---|
| pinpad_four | 271 ± 9 | 217 ± 80 | −54 | 0.14 |
| pinpad_five | 210 ± 12 | 192 ± 45 | −18 | 0.44 |
| pinpad_six | 69 ± 94 | 0 ± 0 | −69 | 0.44 |
| cartpole | 692 ± 32 | 736 ± 17 | +44 | 0.05 |
| cheetah | 511 ± 38 | 376 ± 53 | −134 | 0.008 |
| hopper | 333 ± 82 | 148 ± 125 | −185 | 0.05 |

v3 is lower on 5 of 6 tasks (mean normalized −0.34), learns slower everywhere
(area under the curve lower on all 6, incl. cartpole, p=0.024), and is less stable
(drop from its best 500k window larger on pinpad four/five, cheetah, hopper). Its only
gain is cartpole's late window. Rule was "+v3 only if better", so the goal-AE arms
e1330–e1419 stay on `director_og` as queued; no change to array 4751562.

Final 5v5 (2026-10-11 09:50) confirms it: pinpad_five 210 vs 200, cartpole 692 vs 736 (p=0.03),
cheetah 511 vs 374 (p=0.008), hopper 333 vs 179 (p=0.024); mean normalized −0.32.

### e1600–e1659: OG + goal mask / OG + SOM + goal mask (2026-10-16, array 4763638)

`goal_mask8` layered on `OG` (`director director_og goal_mask8 pubmatch`,
e1600–e1629) and on OG+SOM (`... goal_som_line goal_mask8 ...`, e1630–e1659),
6 tasks x 5 seeds, seed-major (`sbatch/pubmask_params.txt`), A100 128G,
`RUN_ENVS=4 DMC_PROPRIO=False`, %8; array order runs all OG+mask before
som+mask. Mechanism (`hrl/goal_mask.py`): the goal code also decodes a
keep/ignore flag for each of the 8 RSSM deter blocks (128 dims each); the
goal AE trains on random masks (whole goal w.p. 0.5, else 1–7 groups) with
reconstruction on kept groups only plus a binary mask head; the worker sees
the 8 flags and is scored with cosine_max on kept groups only.
Why: in pinpad six UCB visits every pad uniformly but never orders them
(2-in-order at chance), i.e. position is saturated and the code cannot say
"only the sequence matters"; deter blocks partly specialise (blocks 2/7
carry the sequence count, R² 0.95/0.93, block 5 the x position).
Pre-check: offline GAE on e1432 deter, mask acc 0.86 / loss 2.29 (marginal
chance 0.78 / 4.2) after 4k updates and rising, kept-dim rec 0.0136 vs 0.0110
unmasked.
Hypothesis: partial goals help where one factor matters — pinpad five/six —
and do not hurt DMC. Compare against OG (e1230–e1289) and OG+SOM
(e1330–e1419). Watch `goal/mask_keep_mgr` (fraction of groups the manager
keeps) and `goal/mask_acc`. If the manager always keeps everything
(`mask_full_mgr` → 1) the arm reduces to its base. Status: complete.

**Final result (2026-10-19 23:00), all 60 complete.** Mean ± sd over 5 seeds of each
seed's 3–4M mean; pin pads also give seeds crossing sustained-50 and the
median crossing step; p = exact permutation test vs the arm without masking:

| task | OG | OG+mask | p | OG+SOM | SOM+mask | p |
|---|---|---|---|---|---|---|
| pinpad_four | 270.7 ± 8.1, 5/5 @0.23M | 289.9 ± 8.3, 5/5 @0.19M | 0.016 | 273.9 ± 8.2, 5/5 @0.22M | 297.1 ± 5.3, 5/5 @0.20M | 0.008 |
| pinpad_five | 210.1 ± 10.8, 5/5 @0.33M | 221.5 ± 10.3, 5/5 @0.26M | 0.190 | 216.1 ± 4.7, 5/5 @0.43M | 217.8 ± 2.9, 5/5 @0.78M | 0.579 |
| pinpad_six | 68.6 ± 84.0, 2/5 @2.29M | 0.0 ± 0.0, 0/5 | 0.444 | 74.8 ± 75.9, 3/5 @2.40M | 34.6 ± 69.2, 1/5 @1.30M | 0.524 |
| cartpole | 691.8 ± 28.9 | 747.9 ± 55.4 | 0.151 | 733.2 ± 29.8 | 700.8 ± 15.7 | 0.087 |
| cheetah | 510.5 ± 33.7 | 448.1 ± 53.4 | 0.071 | 600.6 ± 22.5 | 540.4 ± 31.3 | 0.008 |
| hopper | 333.1 ± 73.6 | 287.7 ± 55.7 | 0.381 | 313.7 ± 92.0 | 302.0 ± 76.4 | 0.825 |

Masking reliably helps only pinpad_four (both bases, p=0.016 / 0.008).
It does not solve the problem it was built for: pinpad_six goes 2/5 → 0/5
without SOM and 3/5 → 1/5 with SOM (the one SOM+mask solve, e1644, crossed
earliest of any arm at 1.30M). It costs on cheetah in both bases (−62, −60;
p=0.07 / 0.008) and with SOM also slows pinpad_five discovery (median
0.43M → 0.78M) and lowers cartpole. The manager does use partial goals
(keeps ~40–60% of groups on pin pads/hopper, ~85–95% on cheetah). Caveats:
e1612/e1614 had 19–80 min of stray P100 training from the benchmark
watchdog (fixed via `bench_droplist.txt`); e1622 was restarted from scratch
after a watchdog retry left a proprio-model checkpoint.

### e8000–e8029: V+US-SOM+TCE-grow, simplified TCE (2026-10-30, array 4778353)

`director director_og wkr_ent_fixed wkr_v3 goal_som_line goal_even fromto_dir
tce_grow pubmatch`, 6 tasks x 5 seeds (`sbatch/pubtcegrow_params.txt`). Two changes
vs TCE (e6200): fixed w = 2 (no lean controller; its weight sat at 1-4 anyway and
would cancel any fading) and a growing half-life h(t) = max(t/2, 25k)
(`half_life_frac 0.5`): a count from step s weighs (s/t)^1.39 at step t, mass
grows ~t, so bonus differences fade by themselves without a time constant.
Why: TCE-anneal (no decay) lost pin pad six (0/3, novelty never fell there, lean
rose 1.01 -> 1.14 chasing never-tried cells) while recovering pin pad five; the
fixed 0.5M half-life never fades (costs pin pad four/five 20-35). Hypothesis:
pin pad six solves like TCE, pin pad four/five closer to V+US-SOM.
Weekend plan (autonomy until Mon 11-02): then best TCE on plain SOM (no
evenness; e8600-e8629, array 4778377 held -- renumbered from e8100 because the
robot session took e8120+), then start side counted from hashed world-model states instead of
codebook bins, then the Director reconstruction-error exploration reward off
(`no_gae_expl`, mgr_expl_weight 0) on the best combination.

**e9500-e9529 tce_hash FINAL 2026-11-03 09:00 (5 seeds, late 3-4M):** pin pad 4 317 ± 13,
5 259 ± 16, 6 125 ± 114 (3/5 solved), cartpole 757, cheetah 574, hopper 254; overall
59% vs TCE 58% (+0.4 pts, p=0.95). Better on pin pad four/five (+21/+20), level
elsewhere; the start side no longer depends on the goal encoder.

**11:00 (11-16)** h0448 (pin pad six, cap 32, real switches) cancelled at 2.47M at 0 and archived,
to give its slot to the pin pad six surprise seeds. h0436 (duration head 1..8, resumed after the
preemption) first reaches trailing-10 >= 50 at 1.86M (mean chosen duration 4.3-5.2, real hold
~4-5); kept.

**14:17 (11-16)** h0436 final (duration head 1..8, pin pad five): 1 late; it crossed 50 once at
1.86M and lost it. Chosen durations 4.3-5.2, real hold ~4-5. So the manager-chosen length fails
at both ranges (1..32 and 1..8) on pin pad five, where reach-based and done-based switching with
similar real holds score 277-298. Archived.

**16:00 (11-16)** h0443 final (pin pad five, squared-error reached test x4): 298 late, first >= 50
at 0.98M, sustained 1.25M (x2: 293, 0.74M; cosine rule: 277 / 293, 0.30M). The squared-error test
reaches the same level and starts later at both multipliers. Archived.

### h0545-h0691: full six-task panel + surprise + US-SOM, 5 seeds, 4M (2026-11-18, arrays 4831340-4831343)

Replaces arrays 4831311/4831312 (h0459-h0544), cancelled after 27 min because they were submitted
without `RUN_ENVS=4 DMC_PROPRIO=False` (8 envs, proprio on); h0459-h0466 deleted, h0467-h0544 never
ran, numbers not reused. Same mistake voids h0456-h0458 (array 4827569 ran with 8 envs). All arrays
below: `RUN_ENVS=4 DMC_PROPRIO=False`, %8, 4M, rows ordered by seed. Tasks: pin pad four / five / six,
cartpole swingup, cheetah run, hopper hop; seeds 0-4. h0450-h0452 stay on hold.
- 4831340 (`goalhold_b15_params.txt`), 57 runs h0545-h0601: reach 0.8 cap 8 (`goal_hold_reach
  goal_hold_cap8 goal_hold_realsw`) and done cap 32 (`goal_hold_reach goal_hold_done
  goal_hold_realsw`). Reused (4 envs, checked): h0447 reach 8 pin pad five s0; h0435 / h0453 done 32 s0 / s1.
- 4831341 (`b16`), 30 runs h0602-h0631: done cap 8, afterany 4831340 (h0458 redone as h0603).
- 4831342 (`b17`), 30 runs h0632-h0661: best + `mgr_surprise mgr_surprise_k2`, afterany 4831341,
  held with `scontrol hold`; params start as done 32 and are edited to the best formulation before release.
- 4831343 (`b18`), 30 runs h0662-h0691: best + surprise + US-SOM (`goal_som_line goal_even`),
  afterany 4831342; surprise blocks are removed from b18 before it starts if surprise loses.
Hypothesis: both hold arms at least match V on pin pad four / five and DMC; pin pad six decides.
**Next free number: h0708.**

**11-21: h0692-h0707, worker-done threshold (array 4835447, held, `goalhold_b19_params.txt`).** Stop rule
(1-gamma) V <= cos x (1 + margin); new blocks `goal_hold_done_soon` (+0.25, switch sooner) and
`goal_hold_done_late` (-0.25, hold longer). Pin pad four / six, cheetah, hopper; seeds 0-1; 16 runs.
Rows start as done cap 32; if done cap 8 (4831341) wins at its halfway read, `goal_hold_cap8` is added
before release. Surprise array 4831342 now waits on this one (afterany). User allows stopping any panel
early once the answer is clear.

**11-22: done cap 8 halfway (15/30), late 3-4M, done 8 vs done 32:** cartpole 830 vs 711, cheetah 641 vs 554,
hopper 251 vs 188, pin pad four 349 vs 344, five 298 vs 286, six 44 (1/3 seeds) vs 30. Done 8 is at least as good everywhere
(2-3 seeds). Threshold array 4835447 set to done cap 8 (`goal_hold_cap8` added) and released.

**11-23: threshold array 4835447 done** (late 3-4M, soon +0.25 / late -0.25 / done cap 8): cheetah 625 / 641 / 648,
hopper 235 / 316 / 248, pin pad four 320 / 319 / 342, six 0 / 4 / 33. Neither margin beats margin 0 (2 seeds;
hopper "late" is one 415 seed). Keep `goal_reach_done_margin: 0`. Holds: ~3.8 steps with "soon".

**11-23: done cap 8 (4831341) done; best formulation = worker done, cap 8.** Late 3-4M, 5 seeds, % of max over
6 tasks (vs V 54%): reach cap 8 60%, done cap 8 58%, done 32 53%, OG 50%, flat DreamerV3 53%. Done cap 8 is ahead of
reach cap 8 on 5 of 6 tasks (pin pad five 301 vs 284, p=0.01 vs V; cartpole 801 vs 775; cheetah 647 vs 629; hopper 272
vs 232); reach cap 8's overall lead is pin pad six only (2 of 5 seeds score vs 1 of 5, not significant). Chose done
cap 8: `goal_hold_cap8` added to b17 / b18 rows, surprise array 4831342 released. V = old e19xx (worker lr 4e-5).
Figure: collapse_figs/misc/goalhold_matched.png (`compare_matched.py goalhold`).

**11-21: array 4831340 done** (late mean 3.5-4M, 5 seeds, reach cap 8 / done cap 32): cartpole 777 / 682,
cheetah 632 / 555, hopper 239 / 186, pin pad four 345 / 346, five 285 / 287, six 96 (2 of 5 seeds score) / 46 (1 of 5).
Cap 8 wins on all three DMC tasks and pin pad six, ties on four / five. Done cap 8 (4831341) running.

### h0456-h0458: fill the real-switch panel on pin pad five (2026-11-16, array 4827569)

Panel decided with the user: pin pad five, everything with `goal_hold_realsw`. Existing real-switch
runs count as done (cap 8 / 0.8 h0447; cap 32 / 0.8 h0434, h0446; done cap 32 h0435, h0453 pending;
duration head 1..8 / 1..32 h0454, h0455 pending). Gaps, seed 0, one seed each:
h0456 `goal_hold_reach goal_hold_frac07 goal_hold_cap8 goal_hold_realsw`; h0457 same at cap 32
(`goal_hold_frac07`, no cap block); h0458 `goal_hold_reach goal_hold_done goal_hold_cap8
goal_hold_realsw`. Compare with h0447 (292), h0434 / h0446 (209 / 214), h0435 (298). Surprise waits
until this panel is read. `sbatch/goalhold_b12_params.txt`. **Next free number: h0459.**

### h0454-h0455: manager-chosen length with real switch points (2026-11-16 18:50, array 4827526)

User's hypothesis: the duration-head arms fail because their replay bias goes the OTHER way. On
replay the duration head's most likely value is used (holds ~2 steps at 1..8, ~12 at 1..32) while
the real agent samples (4-5 and 15-18 steps), so the replay critic sees holds SHORTER than real;
for reach it was longer. h0454: `goal_dur_head goal_dur_head8 goal_hold_realsw`; h0455:
`goal_dur_head goal_hold_realsw`; pin pad five, seed 0. Compare with h0436 (1 late, scored once at
1.86M) and h0421 (0 at 2.6M). The combination builds and trains (CPU check).
`sbatch/goalhold_b11_params.txt`. **Next free number: h0456.**

### h0453: worker done + real switch points, cap 32, pin pad five seed 1 (2026-11-16 13:25, array 4824840)

Second seed of h0435 (298 late, first score 0.26M), the best cap-32 arm. Takes the slot h0439 freed.
`sbatch/goalhold_b10_params.txt`. **Next free number: h0454.**

### h0450-h0452: pin pad six, surprise k = 2, three more seeds to 6M (2026-11-16 09:20, array 4824792)

h0439 (seed 1) was the first goal-hold run to score on pin pad six, at 3.63M. Seeds 2-4 of the
same arm (`goal_hold_reach goal_hold_cap8 mgr_surprise mgr_surprise_k2 pubmatch steps6m`), run
to 6M since the first score came late. 10 h limit with self-requeue. `sbatch/goalhold_b9_params.txt`.

### h0446-h0449: more real-switch runs (2026-11-15 21:20, array 4824385)

Follow-up to the early h0434 read. `sbatch/goalhold_b8_params.txt`, queued last (may start after
the Monday deadline; left to run).

**12:00 (11-16).** h0447 final (pin pad five, cap 8, real switches): 292 late, first >= 50 and
sustained at 0.27M; as cap 8 without (277 / 293, 0.30 / 0.31M): no effect where replay and real
holds were already close. h0446 (cap 32, real switches, seed 1) at 3.8M: 214 late, first 0.83M,
sustained 2.29M after the long dip (seed 0: 209, 0.26M). h0449 (cheetah, cap 32, real switches):
330 at 1.3M, well below reach or 8 (~520 at the same step).

| Run | Task, seed | Blocks after V | Question |
|---|---|---|---|
| h0446 | pin pad five, 1 | `goal_hold_reach goal_hold_realsw` | second seed of h0434 (cap 32) |
| h0447 | pin pad five, 0 | `goal_hold_reach goal_hold_cap8 goal_hold_realsw` | does it also help cap 8 (replay 7.8 vs real 6.5) |
| h0448 | pin pad six, 0 | `goal_hold_reach goal_hold_realsw` | cap 32 on pin pad six |
| h0449 | cheetah, 0 | `goal_hold_reach goal_hold_realsw` | cap 32 on DMC (before the fix: 419 late) |

### h0444-h0445: reach or 8 + TCE critic on pin pad six (2026-11-15 18:00, array 4824246)

Pin pad six is 0 in every goal-hold run so far (h0413, h0415, h0423; h0427 and h0429 at 0 by
1.3-2M). The arm that solved it most often before was the TCE critic on V (h0314-h0343: 2 of 3
seeds). Same blocks on the reach-or-8 path: `goal_hold_reach goal_hold_cap8 fromto_dir tce_hash
tce_critic`, seeds 0 / 1. Builds, trains and runs end to end on CPU (the from-to counter takes the
real switch flag, so it follows reach-based switches). `sbatch/goalhold_b7_params.txt`, queued last.

### h0442-h0443: reached by squared error (2026-11-15 16:35, array 4824166)

`goal_reach_mode: mse`: reached = mean squared goal/state error <= mult x running
self-reconstruction error. Calibration from logged values (h0426: self cos 0.92, self MSE
0.0037): cos ~ 1 - MSE / (2 v) gives v ~ 0.023 per dimension, so the cosine rule at 0.8 x ceiling
(0.74) corresponds to MSE ~ 0.012, i.e. mult ~ 3. Mult 2 (stricter) and 4 (looser) bracket it.
Pin pad five, seed 0, cap 8; compare with h0414 / h0424 (cosine rule). Offline the two metrics had
equal AUC, so the expectation is no difference. `sbatch/goalhold_b6_params.txt`, queued last.

### h0438-h0441: surprise that pays only outliers (2026-11-15 14:15, array 4824030)

Reading h0422 / h0423 (surprise = max(0, KL - running mean)): the reward does not fade and is not
sparse. Pin pad six: 35% of steps are above the mean, mean excess 0.08, constant from 0.5M to 3M;
pin pad five: 4-5% of steps, excess 0.36-0.40 (the reward steps themselves stay surprising).
`mgr_surprise_k` sets the threshold to mean + k std (block `mgr_surprise_k2`, k = 2, commit
7c1f7db), so ordinary steps earn nothing. `sbatch/goalhold_b5_params.txt`, queued last.

**08:20 (11-16): first pin pad six score of the campaign.** h0439 (reach or 8 + surprise with the
outlier threshold, seed 1) first reaches trailing-10 >= 50 at 3.63M and is at ~105 at 3.66M. To
see whether it holds, the run is CONTINUED to 6M in the same run dir (block `steps6m`, job 4824783,
starts after the array task ends; the dir is marked `.keep` so the archive script leaves it and
its replay). Seed 0 (h0438) is at 0 at 3.7M.

**Finals 08:57 (11-16).** Late 3.5-4M / first >= 50 / sustained-50:

| Run | Arm | Late | First | Sustained |
|---|---|---|---|---|
| h0440 | pin pad five, surprise k = 2 | 304 | 0.76M | 1.43M |
| h0441 | pin pad five, surprise k = 0, seed 1 | 296 | 0.34M | 0.54M |
| h0422 | pin pad five, surprise k = 0, seed 0 (earlier) | 295 | 0.22M | 0.22M |
| h0442 | pin pad five, squared-error reached test x2 | 293 | 0.74M | 0.74M |
| h0438 | pin pad six, surprise k = 2, seed 0 | 0 | - | - |
| h0439 | pin pad six, surprise k = 2, seed 1 | 140 (226 over the last 20 episodes) | 3.63M | 3.63M |

Surprise on reach or 8 gives 295 / 296 (k = 0) and 304 (k = 2) on pin pad five against 277 / 293
without; k = 2 starts later. The squared-error test at x2 matches the cosine rule late and starts
later (stricter). h0439 continues to 6M as job 4824783 (started 08:54, one second after the array
task ended).

**13:20 (11-16): h0439 at 6M.** Pin pad six, 0.5M windows from 3.5M: 158, 225, 225, 224, 215.
Stable once found (old V's one solved seed: 202 late; solved seeds of other arms 205-220).
Archived (both SLURM logs, jobs 4824632 and 4824783).

| Run | Task, seed | Blocks after V | Compare with |
|---|---|---|---|
| h0438 / h0439 | pin pad six, 0 / 1 | `goal_hold_reach goal_hold_cap8 mgr_surprise mgr_surprise_k2` | h0423, h0429 (k = 0), h0415 |
| h0440 | pin pad five, 0 | same | h0422 (296 at 3M) |
| h0441 | pin pad five, 1 | `goal_hold_reach goal_hold_cap8 mgr_surprise` | second seed of h0422 |

### h0434-h0437: real switch points on the replay side; short duration head (2026-11-15 12:40, array 4823918)

Found while auditing the replay path: the replay-side manager returns pool rewards over the
switch points the CURRENT manager would make on replayed states. Those are counterfactual (the
trajectory was pursuing other goals), so "reached" rarely fires and holds run to the cap:
`goal/hold_len_repl` 22-29 at cap 32 while the real hold (`log/hold_switch`) is 10-11, and 12.6 vs
3-6 for worker done. The replay critic is thus trained on a hold-length distribution the agent
never produces, and the gap grows with the cap. `goal_replay_real_switch` (block
`goal_hold_realsw`, commit e588598, `test_8`) stores the real switch flag per step in replay
(`mgr_sw`) and pools on it. The worker replay path is unchanged (its goals stay counterfactual).
`goal_dur_head8`: manager-chosen 1..8 (h0421 at 1..32 sits at mean 15 and does not find pin pad
five). `sbatch/goalhold_b4_params.txt`, queued behind arrays 4823592 / 4823773.

**Early read 21:05 (0.30M).** h0434 (reach or 32 + real switch points) already scores ~150 on pin
pad five at 0.30M; h0412 (same without) was at 0 until 1.9M. h0435 (done + real switch points)
~147 at 0.29M. So training the replay critic on counterfactual switch points was what held cap 32
back. One seed each; wait for 1-2M.

**Finals 04:57 (11-16), pin pad five, cap 32.** h0434 reach + real switch points: 209 late, first
>= 50 and sustained at 0.26M (h0412 without: 201, 1.93M). The late start is gone; the plateau is
unchanged, consistent with a real hold of ~10 steps (timing cap, oracle K=8 313 / K=16 249).
h0435 worker done + real switch points: 298 late (first 0.26M; two short dips at 1.1M and 2.0M,
sustained 2.11M) vs h0420 / h0433 293 / 294 (first 0.36 / 0.47M). h0437 (pin pad four, cap 32,
real switches) at 3.5M: 250-280 with dips, about as h0411 / h0416 (284 / 303). So real switch
points remove the delay at cap 32 and do not change the final level.

**07:00.** h0437 final (pin pad four, cap 32, real switches): 271 late, first >= 50 at 0.28M,
but dips below 50 until 2.75M (h0411 / h0416 without: 284 / 303, sustained 0.14 / 0.26M). Dips
(score falls to ~0 for 0.1-0.25M, then recovers) appear in 3 of the 5 real-switch runs so far
(h0435 at 1.1M and 2.0M, h0437, h0446 at 1.3M) and in h0440. Not seen in h0434. To check when
more seeds are in: is the dip rate higher with real switch points than without?

| Run | Task, seed | Blocks after V | Compare with |
|---|---|---|---|
| h0434 | pin pad five, 0 | `goal_hold_reach goal_hold_realsw` (cap 32) | h0412 (201, first score 1.93M) |
| h0437 | pin pad four, 0 | `goal_hold_reach goal_hold_realsw` (cap 32) | h0411 / h0416 (284 / 303) |
| h0435 | pin pad five, 0 | `goal_hold_reach goal_hold_done goal_hold_realsw` | h0420 |
| h0436 | pin pad five, 0 | `goal_dur_head goal_dur_head8` | h0421, h0414 |

### h0426-h0433: done / surprise follow-ups, short-hold control, DMC check (2026-11-15 09:40, array 4823773)

Queued behind array 4823592 (A100 cap 8). `sbatch/goalhold_b3_params.txt`, all on V + fix.

| Run | Task, seed | Blocks after V | Question |
|---|---|---|---|
| h0426 | pin pad four, 0 | `goal_hold_reach goal_hold_done` | worker done vs cap 8 reach (332 / 350) |
| h0427 | pin pad six, 0 | `goal_hold_reach goal_hold_done` | pin pad six with short self-ended holds |
| h0433 | pin pad five, 1 | `goal_hold_reach goal_hold_done` | second seed of h0420 |
| h0432 | pin pad five, 0 | `goal_hold_reach goal_hold_done mgr_surprise` | the two best early arms together |
| h0429 | pin pad six, 1 | `goal_hold_reach goal_hold_cap8 mgr_surprise` | second pin pad six seed with surprise |
| h0428 | pin pad five, 0 | `goal_hold_reach goal_hold_cap4 goal_hold_noreach` | CONTROL: fixed 4-step holds, no reached test. If this matches h0414, the gain is the shorter hold, not the reached test |
| h0431 | pin pad five, 0 | `goal_hold_reach goal_hold_cap16` | cap 16 between 8 (0.30M) and 32 (1.93M) |
| h0430 | cheetah, 0 | `goal_hold_reach goal_hold_cap8` | DMC with the fix (before: 580 late, V 536) |

**18:20** h0428 (CONTROL, fixed 4-step holds, no reached test, pin pad five) cancelled at 3.0M:
score 0 throughout, where reach or 8 scored from 0.3M (2 seeds) and old V fixed 8 from 1.1-1.5M
(4 of 5 seeds). So shorter holds alone do not help (they are worse than 8); the gain comes from
ending a hold when the goal is reached. h0427 (worker done, pin pad six) cancelled at 2.4M at 0.
Both archived; slots go to arrays 4823918 / 4824030.

**20:20** h0426 final (worker done, cap 32, pin pad four): 287 late, sustained-50 at 0.22M. Below
reach or 8 (332 / 350) and V (311): on the easy task the 3-6 step holds of "done" cost score. At
2M: cheetah h0430 (reach or 8) ~580-610 (V late 536); pin pad five h0431 cap 16 ~250, h0432
done + surprise ~255, h0433 done seed 1 ~285. A100 queue: h0434 / h0435 started 20:16; the rest
is estimated for Monday 07-08h or later.

**Finals 23:57.** h0431 (reach or 16, pin pad five): 258 late, first >= 50 and sustained at 0.46M
(between cap 8: 277-293 / 0.30M and cap 32: 201 / 1.93M). h0429 (pin pad six + surprise, seed 1):
0. h0430 (cheetah, reach or 8) at 3.84M: 613 over 3.5-3.8M (old V 536; before the fix 580).
h0436 (duration head 1..8) was PREEMPTED at 23:08 at 0.92M (score 0, imagined hold 2.7) and is
requeued; it resumes from its checkpoint.

**Finals 00:57 (11-16).** h0430 cheetah, reach or 8: 616 late (old V 536). h0432 pin pad five,
done + surprise: 262 late, sustained-50 0.26M (no gain over done alone, 293-294). h0433 pin pad
five, done seed 1: 294 late, 0.54M. Worker done on pin pad five is now 293 / 294 on two seeds.
Array 4823773 is complete and archived. Only 3 of our jobs hold a GPU; the 13 pending wait on
priority (A100 nodes busy with higher-priority work).

### h0418-h0425: ways to end a hold, and surprise (2026-11-15 05:05, array 4823592)

All on V (`director director_og wkr_ent_fixed wkr_v3 ... pubmatch`) with the bootstrap fix, A100,
`sbatch/goalhold_b2_params.txt`. New code (commit 5c8b488, tested in
`test_vargoal_path_stepwise.py::test_7`, `test_mgr_surprise.py`): `goal_reach_mode` cos / mse /
done, `goal_dur_head` (manager-chosen 1..32 on the same SMDP training path as reach, countdown
shown to the worker), `mgr_surprise`, real hold length `episode/log/hold_switch/avg` (= switch
rate in the environment). Pin pad five is the main task: it separates the arms most (V first
scores at 1.1-2.6M, reach cap 8 at 0.30M, reach cap 32 at 1.93M).

| Run | Task, seed | Blocks after V | Question | Compare with |
|---|---|---|---|---|
| h0418 | pin pad five, 0 | `goal_hold_reach goal_hold_frac07` | lower threshold (cap 32): ends holds sooner | h0412 |
| h0419 | pin pad five, 0 | `goal_hold_reach goal_hold_frac09` | higher threshold (cap 32) | h0412 |
| h0420 | pin pad five, 0 | `goal_hold_reach goal_hold_done` | worker "done": (1-g) V(s,g) <= cos, floor 0.5 x ceiling, cap 32 | h0412, h0414 |
| h0421 | pin pad five, 0 | `goal_dur_head` | manager picks the length | h0412, h0414, V |
| h0425 | pin pad four, 0 | `goal_dur_head` | same | h0410, h0411, V |
| h0422 | pin pad five, 0 | `goal_hold_reach goal_hold_cap8 mgr_surprise` | surprise reward on the best hold rule | h0414 |
| h0423 | pin pad six, 0 | `goal_hold_reach goal_hold_cap8 mgr_surprise` | does surprise find pin pad six | h0415 (0) |
| h0424 | pin pad five, 1 | `goal_hold_reach goal_hold_cap8` | second seed of the 0.30M result | h0414, V |

**Early read 09:15 (0.35-1.3M, pin pad five unless noted).** h0418 frac 0.7: ~200 at 1.3M (imagined
hold 7); h0419 frac 0.9: 0 (hold 15); h0420 worker done: ~226 at 1.2M, first score ~0.5M (hold
4.6); h0421 duration head: 6.5 at 0.77M; h0422 surprise + cap 8: 268 at 0.73M; h0424 cap 8 seed 1:
132 at 0.35M (replicates h0414's early start); h0423 pin pad six + surprise: 0 at 0.6M. Pattern so
far: the shorter the realised hold, the earlier pin pad five is found.

**11:20** h0419 (threshold 0.9) cancelled at 2.24M and archived: score 0 throughout, real hold 20-22
steps. Frees a slot for batch 3. h0421 (duration head): entropy regulator holds the duration
distribution at half of maximum entropy, mean ~15 steps, score ~4 at 1.6M; kept running.

**Interim 13:00 (pin pad five; 0.5M windows up to 3M).** Real hold = 1 / `log/hold_switch/avg`.

| Run | Arm | Real hold | 0.5-1M | 1.5-2M | 2-2.5M | 2.5-3M |
|---|---|---|---|---|---|---|
| old V (5) | fixed 8 | 8 | 0 | 0-250 | 0-288 | ~280 (4 of 5) |
| h0414 / h0424 | reach or 8 | 6.5 | 239 / 249 | 257 / 279 | 277 / 278 | 277 / - |
| h0422 | reach or 8 + surprise | 7 | 262 | 298 | 294 | 296 |
| h0420 | worker done, cap 32 | 4-5 | 242 | 256 | 288 | 290 |
| h0418 | reach 0.7, cap 32 | 7-8 | 41 | 209 | 225 | 220 |
| h0412 | reach 0.8, cap 32 | ~10 | 0 | 0 | 16 -> 200 | 201 late |
| h0421 | duration head 1..32 | 11-15 | 4 | 6 | 3 | 0 |

h0421 and h0425 (duration head 1..32; pin pad four 74-114 at 1-1.3M vs ~330 for reach or 8)
cancelled at 2.6M / 1.4M and archived: the entropy regulator keeps durations spread (mean ~15)
and the arm does not learn. Follow-up h0436 limits it to 1..8. h0426 (worker done, pin pad four):
254 at 0.5-1M. h0423 (pin pad six + surprise): 0 at 2.5M.

**Finals 15:20 (pin pad five; late 3.5-4M / first >= 50 / sustained-50).** h0422 reach or 8 +
surprise: 295 / 0.22M / 0.22M (best of every arm so far; old V 278 / 1.11-2.59M). h0418 threshold
0.7, cap 32: 210 / 0.81M / 1.47M. h0423 pin pad six + surprise: 0. Near the end: h0420 worker done
293 at 3.5-3.9M (first 0.36M, sustained 1.28M), h0424 reach or 8 seed 1 293 at 3.5-3.6M (0.31M /
0.38M). Early control read: h0428 (fixed 4-step holds, no reached test) is at 0 at 1.28M, where
reach or 8 (real hold 6.5) scored from 0.3M; if that holds, the reached test, not the shorter
hold, is what finds the task.

Not in this batch: the squared-error reached test (`goal_hold_mse`; offline AUC equal to cosine and
its multiplier is not calibrated yet), caps 16 / 48, switch cost.

### h0410-h0417: goal hold with the trailing-bootstrap fix (2026-11-14 21:10, array 4823288)

**Bug found 2026-11-14 (every variable-length run to date, h0374-h0409 and the old duration-head
runs included).** In imagination the last hold of a rollout is cut by the horizon. Its manager
return bootstraps from the slot after it in the packed decision buffer, which
`downsample_at_switch_mask` forward-fills with that hold's OWN start state. So
V(s) <- R + g^h V(s): "this reward repeats every h steps". Harmless with fixed holds that divide
the horizon (last switch = last state, so reach-off h0408 and the fixed-K equivalence tests were
unaffected) and nearly harmless with dense rewards (cartpole, cheetah fine); on pin pads the
manager extrinsic return range was 30-120 with reach on vs 9 with reach off (`mgr/range_extr`).
Found by `test_vargoal_path_stepwise.py::test_3b` (77 of 128 rollouts had a cut last hold).
Fix: `patch_trailing_replay_state` on the imagined decision states, as the replay path already did
since 07-27; key `agent.goal_duration_trailing_boot` (default True; False = old behaviour).
Commit 5e745f3. The earlier reading "reach-based switching itself causes the drop" is therefore
not established: reach was the only arm with irregular holds.

Confirmation array (`sbatch/goalhold_fix_params.txt`, A100 `%8`, 16 h, `RUN_ENVS=4
DMC_PROPRIO=False`), all `director director_og wkr_ent_fixed wkr_v3 goal_hold_reach [cap8] pubmatch`:

| Run | Task, seed | Cap | Compare with (late 3.5-4M) | Hypothesis |
|---|---|---|---|---|
| h0410, h0417 | pin pad four, s0 / s1 | 8 | h0377 181, h0408 323, V 311 | back to ~310 |
| h0411, h0416 | pin pad four, s0 / s1 | 32 | h0374 237 | >= 300 |
| h0412 | pin pad five, s0 | 32 | h0375 144, V 278 | ~280 |
| h0414 | pin pad five, s0 | 8 | h0381 140 | ~280 |
| h0413 | pin pad six, s0 | 32 | h0376 0, V 1/5 solved | open |
| h0415 | pin pad six, s0 | 8 | h0379 0 | open |

**23:15 restart.** The first version of the fix (5e745f3) set only the FIRST padding slot to the
final state. The lambda-return chains through all padding slots (continuation 1, reward 0), so the
last decision still read 0.95 x V(own start state). Complete fix 2069ea8
(`fill_trailing_final_state`: every padding slot = final state; `test_6` checks the return number
against a hand-written SMDP return, both earlier versions fail it). Array 4823288 had started
23:02-23:06, 30 s before the complete fix was on disk: cancelled at ~10 min, dirs removed,
resubmitted unchanged as **array 4823338** (same h-numbers, literal restart).

**Interim 2026-11-15 04:20 (runs at 2.0-2.7M): the fix closes the gap.** `mgr/range_extr` is 7.5-9
in all scoring runs (was 30-120). Window means; first trailing-10 >= 50 in M steps:

| Task | Arm | 0.25-0.5M | 1-1.5M | 2-2.5M | first >= 50 |
|---|---|---|---|---|---|
| Pin pad four | old V (5) | 238-305 | 281-318 | 307-325 | 0.14-0.22 |
| | h0410 / h0417 cap 8 | 290 / 275 | 347 / 324 | 334 / 327 | 0.19 / 0.22 |
| | h0411 / h0416 cap 32 | 284 / 232 | 258 / 252 | 282 / 288 | 0.14 / 0.21 |
| Pin pad five | old V (5) | 0 | 0-152 | 0-288 | 1.11-2.59 |
| | h0414 cap 8 | 175 | 257 | 277 | 0.30 |
| | h0412 cap 32 | 0 | 0 | rising | 1.93 |
| Pin pad six | h0415 cap 8, h0413 cap 32 | 0 | 0 | 0 | - |

Cap 8 with reach is at or above V on pin pad four and finds pin pad five ~4x sooner (n=1). Cap 32
is below cap 8 on both (reach ends 97% of imagined switches there, mean imagined hold ~10-11).

**Final, cap 8 (2026-11-15 07:00; archived).** Late 3.5-4M / sustained-50 crossing: pin pad four
h0410 332 / 0.19M, h0417 350 / 0.22M (old V 311, 0.14-0.30; before the fix h0377 181); pin pad
five h0414 277 / 1.71M (first >= 50 at 0.30M, dips until 1.7M; old V 278, 1.11-2.59).

Pin pad six, both caps (h0413 cap 32, h0415 cap 8): 0 over all 4M (archived 07:57), as 4 of 5 old V
seeds; the hold rule does not fix exploration there.

**Final, cap 32 (2026-11-15 09:15).** Late 3.5-4M / sustained-50: pin pad four h0411 284 / 0.14M,
h0416 303 / 0.26M (before the fix 237; V 311); pin pad five h0412 201 / 1.93M (before 144; V 278).
Cap 32 stays below cap 8 and V.

Also check: `mgr/range_extr` should fall to ~10 (sum pooling) from 30-120.
Array 4812978 fully finished and archived 11-14 (28 runs; none left in `/work`).

### h0374-h0403: V + goal hold until reached or 32 steps (2026-11-12 00:35, array 4812978)

`director director_og wkr_ent_fixed wkr_v3 goal_hold_reach pubmatch`, 6 tasks x 5 seeds, seed-major
(`sbatch/goalhold_params.txt`), A100 `%8`, `--nice=100`, `RUN_ENVS=4 DMC_PROPRIO=False`. Worker lr
is the new default 1e-4. No separate V-base arm (user): compare with the old V runs (lr 4e-5),
so a difference can come from the hold rule or from the learning rate.

What changes vs V (block `goal_hold_reach`):
- The manager re-decides when the held goal is **reached** or after **32 steps** (no minimum hold).
  Reached = cos_max(goal, deter) >= 0.8 x ceiling; the ceiling is a running mean of
  cos_max(decode(encode(state)), state) on replay states (`goal/reach_ceil`), so the threshold is
  not tuned per task. Same rule in the env step, imagination and replay.
- Manager return: rewards summed over the hold (`mgr_reward_agg: sum`), discount gamma^hold in
  imagination and now also in replay (replay used a flat 0.99 per decision before).
- Worker: the return for a goal ends at the switch and bootstraps from the value under the old
  goal; the arrival reward is scored against the goal that was in force. `imag_length` 32.

Offline calibration (V and OG checkpoints, pin pad six + cartpole,
`/work/DoyaU/vasilache/work/meetings/tce_investigation/reach/analysis_*.txt`): ceiling 0.92-0.94
on solved pin pad seeds, 0.81 on failed, 0.97 on cartpole. At 0.8 x ceiling on V pin pad six:
fires on 34-38% of steps on the goal cell, 6-7% one cell away, 0.2-1.5% two or more cells away;
with a hand-fixed pad goal it fires in 53-65% of the trials that reach the pad, mostly after
arrival. On V cartpole 15% of goals already count as reached when chosen. cos_max, plain cosine
and MSE separate reached from not reached equally well (AUC 0.93-0.98), so cos_max stays.

Hypothesis: the fixed 8-step hold makes the manager abandon far pad goals (failed pin pad six
seeds reach 5-15% of their pad goals in play but 46-100% with the goal held), and caps the score
of solved seeds. Expected: more pin pad six seeds solved than V's 1/5 and a higher late mean on
solved seeds; hopper is the risk (earlier variable-length runs hurt it).
Watch: `goal/hold_len_imag`, `goal/hold_len_repl`, `goal/hold_reach_frac`, `goal/hold_len1_frac`,
`goal/reach_ceil`. Tests: `embodied/tests/test_goal_hold_reach.py` (7 pass).
**Interim result 2026-11-13 18:30 (9 pin pad runs finished, seed 0): worse than old V on pin pad
four and five at every cap; pin pad six unsolved at every cap.** Late window 3.5-4M, sustained-50
crossing in M steps (trailing 10 episodes), n=1 per cell vs old V n=5 (lr 4e-5):

| Task | old V late (5 seeds) | old V crossing | cap 32 | cap 16 | cap 8 |
|---|---|---|---|---|---|
| Pin pad four | 297-335, mean 311 | 0.14-0.30 | 237 (2.86) | 173 (3.63) | 180 (3.95) |
| Pin pad five | 268-287, mean 278 | 1.11-2.59 | 144 (2.96) | 154 (3.77) | 140 (3.85) |
| Pin pad six | 202, 0, 0, 0, 0 | 2.99 (1/5) | 0 | 0 | 0 |

The late crossings are dips, not late learning: pin pad four sits at ~160-250 from 0.25M on and
the trailing mean drops under 50 now and then. DMC so far (seed 0, still running): cartpole
equal to old V at matched steps (cap 32: 739 at 2.25-2.5M; old V mean 758), cheetah at 1.0-1.25M
cap 8 505 / cap 16 435 (0.75-1.0M) / cap 32 393 vs old V mean 442.
**Correction to the 06:10 note:** `goal/hold_len_repl` is not the real hold length. It replays
the current manager's goals over old trajectories that were not pursuing them, so reach rarely
fires there. The cap-8 runs show the drop directly: their holds are at most 8 steps and they
still score ~180 on pin pad four. So the cause is not long holds. Suspects: the reached test
itself (ending a goal one cell before the pad), the training-path changes that come with the
block (summed manager rewards, hold-length discount in replay, worker return ended at the
switch), or the worker lr (partial V runs at lr 1e-4, h0344/h0350, had 266/245 on pin pad four at
0.25-0.5M vs 305 for old V seed 0 and ~200 here).
**Diagnostics launched 18:25, pin pad four seed 0, all at cap 8** (rows 17-19; the two hopper runs
h0389 at 0.48M and h0390 at 0 were cancelled to free the slots, hopper is requeued as
h0404-h0406 in rows 20-22; the seed-1 pin pad four rows and two seed-1 pin pad five rows were
dropped):
- h0407 `... goal_hold_cap8 wkr_lr4e5`: old worker lr. Recovers ~305 -> it was the lr.
- h0408 `... goal_hold_cap8 goal_hold_noreach`: reached test never fires, holds exactly 8, rest
  of the block unchanged. Recovers -> the reached test hurts; stays ~200 -> the training path.
- h0409 `... goal_hold_cap8 goal_hold_mean`: mean reward pooling (starts when a slot frees).

**Diagnostics outcome 2026-11-14 (all three finished 4M; pin pad four, seed 0, cap 8).** Window
means, sustained-50 crossing in brackets:

| Run | 0.25-0.5M | 0.5-0.75M | 1-2M | 2-3M | 3.5-4M |
|---|---|---|---|---|---|
| h0407 old worker lr | 193 | 173 | 260 | 218 | 152 (3.88) |
| h0408 reached test off | 228 | 261 | 308 | 318 | 323 (0.29) |
| h0409 mean pooling | 0 | 0 | 89 | 55 | 131 (3.97) |

With the reached test off the run matches old V (311, crossing 0.14-0.30) although the rest of the
block stays on (summed rewards, hold-length discount in replay, worker return ended at the
switch). So the drop comes from reach-based switching itself, not from the worker lr, the sum
pooling or the variable-length training path. One seed each.

**Code check of the variable-length path (2026-11-14).** New `embodied/tests/
test_vargoal_path_stepwise.py` (20 checks): real agent, real config blocks, every stage captured
inside the jitted code and recomputed by hand: env switch rule, imagination (switch mask, reach
flags, held skills, countdown, start states), manager tensors (decision skills, pooled rewards and
continuations, credited decisions; equal to the fixed-K helpers when reach is off), worker tensors
(reward against the old goal, old-goal bootstrap), replay (switch rule, real rewards, per-step
discount). All pass, at four reach thresholds. The 12 older failing tests were a test stub
returning a Python float (and a stale module list); fixed, 192 pass, including the block-pooled
vs fixed-K loss / gradient equivalence. No bug found in the path. Noted, not on in V:
`_mgr_novel_update` samples the replay trace on the fixed `::K` grid, not at the real switches.

**Re-plan 2026-11-13 06:10 (array rows 2-29, none had started).** First data: h0374 (pin pad
four, cap 32, seed 0) scores ~200 from 0.25M to 2M where all five old V seeds had 238-320 at the
same steps (0.25-0.5M: 238-305; 1.5-1.75M: 309-320). Goals are held ~20-25 steps on replayed real
states (`goal/hold_len_repl`) against ~10 in imagination: the reached test ends too few holds on
real states, so the cap sets the hold length and reactions get slower. One seed, and V's lr also
changed (4e-5 -> 1e-4), so not proven. Only 2 of 30 jobs had a GPU after 30 h, so instead of
spending the rest on cap 32 the unstarted rows now cover three caps (blocks `goal_hold_cap16`,
`goal_hold_cap8`, layered after `goal_hold_reach`; cap 8 also sets imag_length 16). Cap 8 is
"never longer than Director, shorter when reached"; with the same lr it also tells us whether the
pin pad four drop comes from the hold or from the learning rate. Rows were edited in place to
keep the array's queue age (`run_benchmark.sbatch` reads its row at start). Layout, h = 374 + row:

| Rows | Runs | What |
|---|---|---|
| 0-2 | h0374-h0376 | cap 32, seed 0: four, five, six (0 and 1 running) |
| 3-8 | h0377-h0382 | seed 0, cap 8 then cap 16: four, six, five |
| 9-17 | h0383-h0391 | seed 0, cartpole / cheetah / hopper x cap 32, 8, 16 |
| 18-26 | h0392-h0400 | seed 1, four / five / six x cap 32, 8, 16 |
| 27-29 | h0401-h0403 | seed 2, six x cap 32, 8, 16 |

Also changed on the queued array: `--nice=100` removed (11-12 04:00) and time limit 48 h -> 16 h
(11-13 00:10) so backfill can place the jobs; runs take ~8.7 h at 128-135 fps.

**Status 2026-11-12 19:20: not started.** The array has been pending for 19 h (reason Priority):
all 32 A100 GPUs are held by other users and the estimated start keeps slipping (now 11-13 early
morning). `--nice=100` was removed from the array at 04:00 to help it compete. No GPU smoke has
run yet, so the first jobs to start are the smoke: check them before trusting the rest.
Known: 12 older tests in test_variable_goals / test_block_pooled_* / test_hrl_package fail on the
unmodified tree too (a metrics line on stub norms, and `fromto` missing from a module list).

### h0344-h0373: worker learning rate on V (2026-11-11, array 4809246)

`director director_og wkr_ent_fixed wkr_v3 wkr_lr1e4 pubmatch`, 6 tasks x 5 seeds, seed-major
(`sbatch/wkrlr_params.txt`), A100 `%8`, `--nice=100`, `RUN_ENVS=4 DMC_PROPRIO=False` (same as the V
runs e1910-e1969). Single change vs V: the worker's own optimizer at lr 1e-4 (OG's) instead of
v3's 4e-5, weight decay stays 0. Why: V changed advantage norm, target critic and optimizer at
once vs R and none was tested alone; R vs V on 3 seeds is not significant either way. Compare
to V (clear tasks 70.7, all six 54.1, 5 seeds). Expected: within noise of V unless the slower
worker is what recovered DMC.
**Cancelled 2026-11-11 (user) before any run reached 1M** (tasks 0-7 had started, then were
requeue-held for the TCE critic; partial dirs archived). Instead the user made worker lr 1e-4
the DEFAULT (`defaults.agent.wkr_opt.lr`; `wkr_lr4e5` restores the old value) as the minimal
change from pure Director. Untested: the new V base needs its own baseline runs.

### h0314-h0343: TCE as a reward with its own critic, on V (2026-11-11 02:50, array 4809330)

`director director_og wkr_ent_fixed wkr_v3 fromto_dir tce_hash tce_critic pubmatch`, 6 tasks x 5
seeds, seed-major (`sbatch/tcecritic_params.txt`), A100 `%8`, `RUN_ENVS=4 DMC_PROPRIO=False`.
`tce_critic`: from-to counts in the real env, FROM = 16-bit world-model hash cell of the state at
the last real manager decision, TO = low 8 bits of the same hash of the state reached (65,536 x 256
table), one count per real step (decision-aligned), proposals not counted, half-life 0.5M. Each
imagined step earns 1/sqrt(n+1) of its (FROM, TO) pair, pooled over the hold like Director's
exploration reward, learned by its own critic (mgr_novel slot) at mgr_expl_weight 0.1; the direct
-w E_pi[b] term and lean controller are off. No SOM (Director's goal VAE; nothing reads codes).
Why: a critic values states with novel transitions ahead (deeper than the one-decision direct
term), and reward arrival shrinks novelty's share instead of the lean controller fighting it.
Checks: train/fromto/imag_bonus vs train/fromto/real_bonus (a lasting gap = imagined-only
novelty), mgr_novel_adv share after first reward. Compare to V (clear 70.7, all six 54.1, pin pad
six 13.6% of max) and OG. CPU debug smoke 11-11 02:45 ok (novel critic trains, both bonuses
logged). The wkr_lr1e4 array 4809246 was requeue-held to give this arm the A100s (user).
**Stopped 2026-11-11 23:00 (user), 16/30 finished** (seeds 0-2 all tasks except s2 DMC partial;
the rest cancelled, all archived). Late 3.5-4M vs V / TCE sqrt: pin pad four 293 (311/317), five
259 (278/260), six 135, 2/3 solved (40/127), cartpole 686 (743/755), cheetah 537 (536/577), hopper
283 n=2 (293/260). Mechanism ran as designed (imag_bonus > real_bonus on every run) but gave no
gain beyond V except pin pad six (p=0.16). Note: it ADDS to Director's expl reward (mgr_novel_weight
-1 = same as mgr_expl_weight) and per-channel retnorm keeps its share constant even when the real
bonus is ~0.03 (cartpole) -> likely the cartpole cost. Diagnosis of why TCE does not help, and the
next plan (goal holding until reached + surprise reward): docs/HANDOFF_2026-11-11_goalhold_surprise.md.

### h0313: greedy vs sampled eval of 4M checkpoints (sbatch/run_eval_final.sbatch, `agent.eval_greedy`)
240 jobs (OG, V, US-SOM, TCE sqrt x 6 tasks x 5 seeds x {greedy, sampled}; `sbatch/h0313_eval_params.txt`),
array 4812471 on short-a100. Never started (priority) and cancelled 2026-11-11 (user). The CPU smoke
reached step 3390 then died silently at 03:19 without an episode score -- re-smoke before reuse.

### h0253-h0312: extra seeds for US-SOM / TCE sqrt 1x16 / TCE-KL c=10 + floor (2026-11-09, array 4807344)

`sbatch/pubseeds_params.txt`, A100 `%8`, `RUN_ENVS=4 DMC_PROPRIO=False`. Arms (same configs as
e2008.., e9500.., h0223..; configs.yaml rebuilds the archived configs exactly, code changes since are
flag-gated): US-SOM `goal_even pubmatch`, sqrt `goal_even fromto_dir tce_hash pubmatch`, floor
`goal_even fromto_dir tce_kl tce_kl_c10 tce_kl_floor pubmatch`. Pin pad six seeds 5-14 (h0253-h0282,
first), hopper + cheetah seeds 5-9 (h0283-h0312). Why: with 5 seeds the only tasks that decide the
ranking are not separable (pin pad six 0/5 vs 3/5 vs 2/5, p ~0.17; hopper 19/26/26%; cheetah
61/58/54%). On the four clear tasks (pin pad 4/5, cartpole, cheetah): US-SOM 72.6%, sqrt 71.1%,
floor 70.8%, TCE-KL c=10 66.6%, SOM 68.8%, OG 61.3%. Expect: pin pad six at n=15 resolves
US-SOM vs TCE (p ~0.03 if the 0/5 vs 3/5 rates hold). Floor rows = array indices
2,5,...,59 (every third); drop them if the floor arm's finished 5-seed panel is clearly below the
others on the four clear tasks.
**11-11 00:15: hopper + cheetah extra seeds (h0283-h0312, array tasks 30-59) cancelled before any
started (user).** The array now finishes pin pad six seeds 5-14 only; DMC stays at 5 seeds.
**11-11 02:35: rest of the array cancelled (user: the US-SOM/TCE sqrt/floor arms are not continued; next base is V).**
Finished pin pad six: seeds 5-9 all three arms, 10-11 partly (h0265-h0273, h0274 done); h0269, h0271, h0275-h0281
stopped at 1.5-3.8M and archived as partial; h0282 never started. Pooled results as in the meeting page
(TCE sqrt 4/11 vs US-SOM 2/11 solved, p ~0.6).

### h0223-h0252: TCE-KL c=10 with an alpha floor, 1x16 hash (2026-11-06 21:30, array 4800914)

`... fromto_dir tce_kl tce_kl_c10 tce_kl_floor pubmatch`, 6 tasks x 5 seeds, %4
(`sbatch/pubtceklfloor_params.txt`). New key `mgr_fromto.alpha_floor` (default 0): the TCE part
uses alpha' = c * max(alpha, 0.04) / log 8; the entropy term keeps the controller's alpha.
Why (early-weakness rule of the plan doc, met): at c=10 the manager entropy controller's alpha
sits at 0.005-0.02 on the pin pads that miss reward, so alpha' stays ~0.08-0.1: h0141 (1x16, pin
pad six seed 1) no reward at 3.8M with w 0.085-0.106; h0194 (4x12, pin pad five seed 0) w ~0.08,
first reward only at 1.02M; h0195 (4x12, pin pad six) no reward at 1.24M, w 0.10. The seeds that
solved early ran at w >= 0.2. CPU smoke: w = 0.192 at alpha 0.001. Expect: pin pad five first
reward <= 0.8M on 5/5, pin pad six >= 3/5; watch cartpole, where alpha is lowest (w 0.03-0.05
now -> 0.19), for a DMC cost. Compare with h0133-h0162. 4x12 array 4800784 throttled to %2 to
give this arm the slots.
**Interim 11-08 02:30 (seeds 0-1):** the floor works as built (w 0.19-0.21 from step 0, gap
+0.47-0.50 from 0.6M on h0230) but does not bring reward earlier. Seed-matched to h0133-h0162 it
is worse on two of three pin pad runs: pin pad six seed 0 0 (h0225) vs solved at 0.53M (h0139);
pin pad five seed 1 first reward 2.08M (h0230) vs 0.46M. Pin pad five 0.12M on seed 0, pin pad
four fine; cheetah 525, hopper 300, cartpole 783 (seed 0). So a weak early push is not what
delays the first reward: across all arms the pin pad five first-reward step scatters 0.07-3.5M
with or without TCE (US-SOM no TCE: 0.16/1.42/0.72/0.26/0.17M). Arm kept running for the full 5
seeds; 4x12 throttle raised back to %4 so the 8 GPUs stay full once h0133-h0162 ends.
**Final 11-09 23:20 (5 seeds, all done):** late 3.5-4M: pin pad four 311, five 264, six 68 (solved 2/5), cartpole 767, cheetah 546, hopper 251. Score on the four clear tasks (pin pad four/five, cartpole, cheetah; % of max) 70.8 vs US-SOM 72.8, TCE sqrt 71.3, c=10 66.6, 4x12 68.8, OG 61.3. Not clearly worse than US-SOM/sqrt, so the floor arm stays in the extra-seed array 4807344 (user rule 11-09: drop only if clearly worse on the clear tasks).

### h0193-h0222: TCE-KL c=10 on the 4x12 hash (2026-11-06, array 4800784)

`... fromto_dir tce_kl4 tce_kl_c10 pubmatch`, 6 tasks x 5 seeds, %4
(`sbatch/pubtcekl4c10_params.txt`). Why: the 1x16 vs 4x12 question was deferred until the TCE-KL
strength was right; c=10 is it (c=1 off, c=30 over-pushes). Compare with h0133-h0162 (same, 1x16).
Expect: same pin pad behaviour as 1x16 c=10; if 4x12 averages the bonus over 4 tables, the gap
may be smaller early. Plan and decision rules: `docs/PLAN_TCE_THEN_VARLEN_2026-11.md`.
**Interim 11-09 07:45 (seeds 0-3, both arms; late 3.5-4M, compare_matched):** 4x12 / floor /
1x16 c=10 / adaptive sqrt / US-SOM / OG: pin pad four 299/308/302/317/319/270, five 250/270/216/
260/273/210, six 76 (2/4)/51 (1/4)/118 (3/5)/127/0/70, cartpole 798/771/758/755/740/691, cheetah
519/550/554/577/611/509, hopper 314/238/273/260/190/335. 4x12 cheetah 462/455/537/611: no DMC
cost vs OG (p=0.83), rule not triggered. Floor: pin pad six 1/4 (h0243 no reward at 3M), pin pad
five first reward 0.96M on seed 3, hopper 217/196 -> no gain from the floor. No arm beats the
adaptive sqrt arm or US-SOM on pin pad five yet; seed 4 still to run on both.

**Final 11-10 00:20 (5 seeds, all done):** late 3.5-4M: pin pad four 299, five 254, six 61 (1/5 solved), cartpole 785, cheetah 520, hopper 291. Four-clear-task score 68.8 vs 1x16 c=10 66.6, but pin pad six 1/5 vs 3/5 and cheetah 520 vs 554. Verdict: 4x12 is not better than 1x16; keep 1x16 (best overall remains TCE sqrt 1x16). Extra seeds (4807344) cover US-SOM, sqrt, floor only.

### h0133-h0162 / h0163-h0192: TCE-KL with a fixed multiplier c = 10 / 30 (2026-11-06, arrays 4799105 / 4799106)

`... fromto_dir tce_kl {tce_kl_c10 | tce_kl_c30} pubmatch`, 1x16 hash, 6 tasks x 5 seeds, `%4` each.
entropy + c*TCE = -alpha * KL(pi || q) with q(g|s) ~ (n(s,g)+1)^-c; one c for every task, still
no controller. Why: at c=1 (h0073-h0077) alpha' was 0.003-0.01 and before any reward the
gap E_pi - E_uniform of the log bonus stayed negative on pin pad five and six
(-0.15..-0.35 through 0.9M; h0074 had no reward at 0.89M): the manager kept to well-tried
goals, i.e. TCE was effectively off. In gradient terms at the observed counts (n ~ 0-2) c=1
equals ~0.01 of the old 1/sqrt bonus weight, while the 1x16-hash seeds that found reward
(e9500) searched at w ~1.0 (pin pad five) and ~0.2-0.4 (six); c=10 and 30 bracket that.
Expect: gap > 0 before the first reward, pin pad five first reward by ~0.8M, pin pad six
solved in >= 3/5. Rest of the c=1 arms cancelled 2026-11-06 02:50 (4798833 tasks 6-29,
all of 4798834 = tce_kl4); seed 0 of c=1 (h0073-h0078) runs to the end as the reference.
The 1x16 vs 4x12 question is deferred until the strength is right.

**Seed 0 at c=10 (4M, 2026-11-06):** pin pad four / five / six last-10 307 / 254 / 207, first
reward 0.03 / 0.07 / 0.53M; gap rose from -0.2 to ~0 / +0.2 once alpha' reached 0.1-0.3.
Reference c=1 seed 0: pin pad five 280 (first reward 0.9M), pin pad six 0 over 4M; cartpole
682 (c=1) vs 724 at 3M (c=10). c=30 seed 0: pin pad five first reward 0.11M, alpha' ~0.7-1.9.

**c=30 cancelled 2026-11-06 19:10 (all of 4799106):** over-pushes. Seed 0: gap +0.35 / +0.6 for the
whole run, pin pad six 0 at 4M (c=10: 208), pin pad four 248 (c=10: 307), and the lowest DMC scores
at matched steps (cheetah 375, hopper 73 at 1.4M). h0163-h0168 finished or stopped; h0169
(pin pad four seed 1) stopped at 2.1M; h0170-h0192 never ran. c=10 continues.

**c=10 final, all 30 runs (2026-11-08 12:00), late 3.5-4M mean ± sd, n=5:** pin pad four 302 ± 3,
five 216 ± 98, six 118 ± 109 (solved 3/5: first reward 0.53/1.34/1.43M; seeds 1 and 4 never),
cartpole 758 ± 43, cheetah 554 ± 52, hopper 273 ± 49. Versus OG (270/210/70/691/509/335) better on
pin pad four, six, cartpole; versus V + US-SOM without TCE (319/273/0/740/611/190) better only on
pin pad six (0/5 -> 3/5) and hopper, and lower on pin pad five (one seed, h0152, found reward only
at 3.55M: late 45) and cheetah (p=0.14). About the same as the old 1x16 sqrt bonus with adaptive w
(317/260/127/755/577/260). Pin pad five first reward 0.07/0.46/0.58/3.55/1.74M: only 3/5 by 0.8M,
while US-SOM without TCE gets 4/5 by 0.8M. Not settled by the plan's rule (five 5/5 by 0.8M).
Figures: `collapse_figs/tce_kl/tcekl_matched.png`, `tcekl_mech_score_gap.png`.

### h0073-h0102 / h0103-h0132: TCE-KL, log-count bonus inside the entropy term (2026-11-05, arrays 4798833 / 4798834)

**Stopped 2026-11-06 02:50 after seed 0 (h0073-h0078):** push too weak, see h0133 entry above;
h0079-h0132 never ran.

`... goal_som_line goal_even fromto_dir {tce_kl | tce_kl4} pubmatch`, 6 tasks x 5 seeds, no extra
seeds. Bonus -log(n+1) weighted by the manager entropy controller's alpha divided by the
per-block entropy range, so entropy + TCE = -alpha * KL(pi || q), q(g|s) ~ 1/(n(s,g)+1): the
50% entropy controller sets how random the manager is, the counts set where. No lean
controller, band, floor or separate weight. Start side 1x16 hash (tce_kl, isolates the
change vs e9500) and 4x12 hash (tce_kl4). Why: every TCE weight scheme so far was
task-dependent (1/sqrt(n) differences shrink with count size; the right w differed
between pin pad five and six); log counts make preferences depend only on count ratios.
Risk: alpha is small (0.002 in smoke), so the push may be weak.
The smoothed-floor arms (h0001-h0072) were cancelled 2026-11-05 after 2 seeds: floor 0.3
fixed pin pad five but bound 96% of the time on pin pad six with lean 1.10-1.26 (0/3).
Extra pin pad six seeds of e19100 (e19130-e19132) cancelled at the user's request.

### h0001-h0036 / h0037-h0072: 4x12 hash + smoothed controller, US-SOM vs plain SOM (2026-11-04, arrays 4796774 / 4796775; extra seeds 5-7 = array 4796786, afterany both)

**Numbering:** from here on HRL experiments use their own `h{NNNN}` series (robot keeps `e{N}`); these two arms were renamed from e30000/e30100 before starting.

`... {goal_som_line goal_even | goal_som_line} fromto_dir tce_hash4e pubmatch`; 6 tasks x 5
seeds + pin pad five and six seeds 5-7 (8 seeds there). Controller change vs e19100:
lean averaged over ~500 train steps (`lean_ema 0.002`), no dead band (`w_thres 0`; was
0.1, so only single noisy batches with lean > 1.1 ever moved w and it ratcheted down),
step 0.2% per train step (`w_vel 0.002`; 5% with the lagged average ran w to its cap
in a smoke test), floor `w_min 0.3` (pin pad five seeds that found reward on time
searched at w >= 0.22; the two late/failed ones at median 0.08-0.09). Questions: does
the smoothed controller remove the pin pad five collapses (vs e19100), and does
evenness still matter once the start side is a hash (US-SOM vs plain SOM)?
Numbers: the robot session took e19200-e19250 (first assignment), hence the move to the h series.

### e19100-e19132: TCE with 4x12-bit world-model hash, ADAPTIVE weight (2026-11-04, array 4795008)

`... fromto_dir tce_hash4a pubmatch`; 6 tasks x 5 seeds + pin pad six seeds 5-7.
Replaces the fixed-w hash4 batch (e10000), stopped 2026-11-04 05:00 after its two pin
pad six seeds ended at 0 at 4M with lean 1.35-1.38 (single hash, adaptive w:
~1.0-1.05; TCE-anneal/grow at fixed w: 1.08-1.14, also lost pin pad six); its other
seeds also trailed the single hash (pin pad four 282/304 vs 317, five 244/259 vs 259,
cartpole 616-732 vs 757, cheetah 410-503 vs 574). Fixed w = 2 is too strong once the
bonus is averaged over 4 tables. e10003-e10005, e10009 (DMC, ~3.3M) left to finish.
This batch changes only the hash (1x16 -> 4x12) vs e9500.

### e10000-e10009 + e19010-e19032: TCE with 4x12-bit world-model hash + fixed w=2 (2026-11-03, array 4792002)

Renumbered 2026-11-04 01:00: rows 10-32 (not yet started) moved to e19010-e19032 because the robot session launched e10020-e10032.

`... goal_som_line goal_even fromto_dir tce_hash4 pubmatch`: start side = 4 independent
12-bit SimHashes of the per-state normalised deter, bonus averaged over the 4 tables
(tile coding), TCE weight fixed at 2. 6 tasks x 5 seeds + pin pad six seeds 5-7
(8 seeds there: pin pad six solve counts are too noisy at 5). Why: tce_hash (e9500,
1x16-bit, adaptive w) is level with TCE overall (58%, -0.6 pts, p=0.90) and better on
pin pad four/five, but on its pin pad six misses the adaptive weight fell to
0.03-0.2. Offline (`experiments/goal_geometry/wm_multihash_check.py` on the hash
study features): 4x12 vs 1x16 keeps more of a state's cells under resampling noise
(pin pad 0.69 vs 0.61, cheetah 0.77 vs 0.70, cartpole 0.89 vs 0.91) and over 0.5M of
drift (+0.06-0.11), with finer joint resolution (pin pad purity 0.997 vs 0.92).
Exploration-reward-off arm (e9630) stopped 2026-11-02 23:30: conclusion already
clear (can't drop Director's bonus); its last DMC seeds cancelled.

**Interim 2026-11-02 17:00 (all TCE variants, finished runs, late 3-4M;
`collapse_figs/tce_weekend_summary.md`, `weekend_matched.png`):** overall TCE 58% |
world-model hash 56% (-2.4 pts vs TCE, p=0.53, n=3-4; pin pad four/five +25/+28,
pin pad six 1/3 + one more solving at 3M) | TCE-anneal 52% | TCE-grow 51% | TCE on
plain SOM 50% | V+US-SOM 51% | OG 50% | **expl reward off 40% (-18.3, p<0.01)**: pin pad
five fails on 2/3 seeds, pin pad six 0/3 -> remaining no_gae_expl pin pad seeds 3-4
cancelled 2026-11-02 17:00 (DMC seeds kept).

**e9600-e9629 (no_gae_expl, adaptive TCE weight) CANCELLED 2026-11-01 13:00** at 0.6-2.6M:
pin pad four/five/six all 0 at 2.1-2.6M (every other arm solves four by 0.3M). Cause:
with the reconstruction reward off and no task reward yet the manager advantage is
exactly 0 (adv_mag 0), manager entropy sits at 0.8 > 0.5 target (entropy scale at its
1e-5 floor) and lean > 1, so TCE's lean controller drives its weight to the 0.001
floor -- nothing steers the manager. A controller interaction, not the intended test.
Relaunched as **e9630-e9659 (array 4784610): `no_gae_expl tce_wfix2`** = TCE at fixed
w = 2 (0.5M half-life) with Director's exploration reward off. Caveat: compare vs TCE
(adaptive w, 1-4 in practice) -- the weight scheme differs slightly too.

**V+SOM+TCE FINAL 2026-11-01 (e8600-e8629, 5 seeds, late 3.5-4.0M,
`collapse_figs/somtce_matched.png`):** pin pad 4 298, 5 236, **6 37 (1/5)**, cartpole 691,
cheetah 555, hopper 226; normalised 50% vs V+US-SOM+TCE 58%, V+SOM 53%, OG 50%. With
TCE the evenness (US-SOM) matters: same on pin pad four/five, but pin pad six 1/5 vs
4/5 and DMC 4-7 pts lower. Keep US-SOM.

**Decision 2026-11-01 01:00: keep US-SOM.** V+SOM+TCE (e8600, n=3-4, late 3.5-4.0M):
pin pad 4 297, 5 239, **6 46 (1/4 solved)**, cartpole 712, cheetah 562, hopper 206;
normalised ~51% vs V+US-SOM+TCE 58% (pin pads level on four/five; the gap is pin pad
six and DMC). Released e9500 (tce_hash) and e9600 (no_gae_expl) unchanged, on US-SOM.

**Queued HELD 2026-10-31 13:00:** e9500-e9529 (array 4781346, `tce_hash`: TCE with the
start side from a 16-bit SimHash of the per-state standardised deter) and e9600-e9629
(array 4781347, `no_gae_expl`: TCE with Director's reconstruction-error exploration
reward off). Codebook (US-SOM vs SOM) set from e8600 before release; both run in
parallel rather than stage 4 waiting on stage 3.

**TCE-grow FINAL 2026-10-31 09:00** (e8000-e8029, seeds 0-2 all tasks + pin pad six
seeds 3-4; hopper n=2), late 3.5-4.0M, `collapse_figs/tcegrow_matched.png`: pin pad 4
303, 5 260, **6 36 (1/5: seed 3 solved 189)**, cartpole 723, cheetah 566, hopper 243.
Normalised 52% vs TCE 58%, V+US-SOM 52%, OG 50%. Recovers pin pad four/five
(+7/+24 vs TCE) but loses the pin pad six discovery that made TCE worth having.

### Decision 2026-10-31 01:00: stage 2 uses the original TCE (0.5M half-life, adaptive w)

TCE-grow (e8000) at n=2-3 per task, matched 3.5-4.0M: pin pad 4 307, 5 254, **6 0
(0/2 finished + seed 2 at 0 at 2M)**, cartpole 704, cheetah 561, hopper 290;
normalised: pin pads 75/72/0% vs TCE 72/67/50%. Pin pad six sustained-50
crossing: TCE 4/5 (0.2, 2.3, 2.6, 2.9M), TCE-anneal 2/4 (3.2, 3.6M, both late),
TCE-grow 0/3. Lean climbs to 1.06-1.09 on pin pad six/cartpole as in TCE-anneal
(TCE ~1.04): slower forgetting -> later or no pin pad six discovery. Cancelled
TCE-grow seeds 3-4 except pin pad six (tasks 20, 26 kept to firm up the 0/n).
Released e8600-e8629 (array 4778377) = V + SOM (no evenness) + TCE (`fromto_dir`).

### World-model start-cell hash study (2026-10-30, offline, V100 jobs 4778374-6)

`experiments/goal_geometry/wm_hash_study.py` + `wm_hash_analyze.py`, figure
`collapse_figs/wm_hash_study.png`. The same real episodes (final policy of TCE
e6202 pin pad six, e6203 cartpole, e6204 cheetah) replayed through every 0.5M
milestone, so each start-cell candidate is computed for the SAME states under
each world model; 16 bits = 65,536 rows like today's start side.
Results: (1) every world-model key drifts: only 10-65% of states keep their cell
over 0.5M, the goal code (today) included (0.1-0.65, rising late). (2) The deter
SimHash is noisier than the codebook: the same checkpoint replayed again keeps
only 58-72% (data-centred) / 61-91% (per-state norm) of cells vs 82-91% for the
goal code, because the sampled posterior flips bits near the hyperplanes. (3)
Resolution: data-centred deter ~ goal code; per-state norm is 4-6x coarser on
DMC. (4) Posterior one-hot stoch hashes are pure noise (kept 0.00; the policy's
stoch is a sample). (5) A 16x16 image SimHash has no drift but is coarser on pin
pad (purity 0.81 vs 0.97). So the codebook already acts as the more stable,
noise-robust hash; a WM-hash arm is expected to be no better. Also explains part
of TCE-anneal's failure: with no decay most old counts sit in cells that no
longer mean the same state. Stage-3 arm (planned): `start_hash deter_norm`, 16
bits (stateless, the simplest WM key; data-centred would need a running mean).

### e7000–e7029: V+US-SOM+TCE-anneal (2026-10-29, array 4777562)

**Stopped 2026-10-30 11:00** after 14 complete: pending seeds 3-4 and the
just-started e7017-e7019 cancelled; e7011/e7014-e7016/e7020 left to finish.
Matched 3.5-4M (n=1-3): pin pad 4 295, 5 256, **6 0 (0/3; TCE 4/5)**, cartpole
707, cheetah 576, hopper 194; overall 49% vs TCE 58%, V+US-SOM 52%, OG 50%.
Late finishers: e7020 (pin pad six, seed 3) **solved, 200** -> pin pad six 1/4; e7015
cartpole 738, e7016 cheetah 507. Weight is not the cause (TCE's adaptive w was 1.3-3.3 on pin pad six); without
decay novelty stays 0.95 on pin pad six and lean rises to 1.14 (TCE ~1.04).

`director director_og wkr_ent_fixed wkr_v3 goal_som_line goal_even fromto_dir
fromto_anneal pubmatch`, 6 tasks x 5 seeds (`sbatch/pubtceanneal_params.txt`),
queued to fill A100 slots as e6200-e6229 (V+US-SOM+TCE, lean-1.0 controller)
finishes. Two changes vs TCE: counts never decay (half_life 0) and the strength is
a fixed w = 2 (no controller). Why: in e6200 w never annealed (median 1-4 the whole
run, rising to 4.3 on solved pin pad five) and the 0.5M half-life kept bonuses at
a steady state (policy novelty only 0.97 -> 0.87-0.95), so exploration pressure
stayed on after tasks were solved -- the likely cause of the 20-35 point cost on
pin pad four/five. Without decay counts only grow, bonuses shrink as 1/sqrt(n) and
with a fixed w the push fades: explore early, converge late. Hypothesis: keep the
pin pad six solves (3/4 in e6200) and recover pin pad four/five. Watch:
fromto/novelty falling over training, lean, returns vs V+US-SOM and V+US-SOM+TCE.

### Names (2026-10-29)

**US-SOM** (uniform-step SOM) = SOM-line + the class-step evenness loss
(`goal_som_line goal_even`, e2006-e2059 odd arm): every one-class step moves the
decoded goal by about the same amount. **TCE** (transition-count exploration; earlier called FDE) = the
from-to novelty term (`fromto_dir`): a per-state, critic-free push of the manager's
goal distribution toward start->goal transitions not yet experienced from the
current state, w * E_pi[1/sqrt(n+1)]. Not an entropy term: linear in pi, its
optimum alone is deterministic; with the 50% entropy controller it decides where
the manager's randomness goes (alpha*H + w*E_pi[b] = -alpha*KL(pi||q), q ∝
exp((w/alpha) b), but w/alpha is ~50-500 here, so q is very peaked). **TCE-anneal** = TCE with
no count decay and fixed w (`fromto_dir fromto_anneal`). So V+SOM+even = V+US-SOM,
V+SOM+even+from-to = V+US-SOM+TCE. The same scheme applies to state->action
transitions (worker or flat agent). Config block names are unchanged.

### e6200–e6229: from-to directed entropy, lean target 1.0, on V+SOM+even (2026-10-28, array 4775662)

Change vs e6100-e6129 (array 4775480, cancelled at ~1M, archived): lean target
1.3 -> 1.0. The 1.3 target was unreachable by construction (uniform-goal novelty
is already 0.90-0.96 and the maximum is 1.0, so lean <= ~1.05-1.1), so the
controller drove the weight to whatever cap it had: at cap 10 lean only reached
1.02-1.09 while returns dropped hard at ~1M (pin pad five 1/0 vs 236/211 at cap 1,
cartpole 459 vs 737, cheetah 366 vs 518, pin pad four 235/260 vs 261/293). Target
1.0 = the manager's goals at least as novel as random goals: pushes only where the
policy prefers already-tried goals (pin pad four/five sat at 0.92-0.96 at cap 1),
and the weight falls toward 0 where it is already above.

**Interim 2026-10-29, 4 seeds (3 on hopper), late 3-4M, vs V+SOM+even (5 seeds):**
pin pad 4 295 vs 317 (p=0.07) · 5 237 vs 272 (p=0.01) · **6 141 vs 0 (p=0.05;
solved on 3 of 4 seeds: 206, 0, 195, 164; seed 2 already at ~1.7M)** · cartpole 778
vs 744 · cheetah 582 vs 603 · hopper 231 vs 178. Normalized: pin pads +11.1 pts
(p=0.16), DMC +2.2 (p=0.44), all +6.6 (CI [+0.9,+11.2], p=0.10). Controller steady
(weight 0.1-4.6, lean ~1.0, manager entropy 0.50). Cost: pin pad four/five about
20-35 below. First pin pad six solves on this base (V+SOM+even 0/5, UCB-B table 0/4).

**FINAL 2026-10-30, 5 seeds (late 3-4M), V+US-SOM+TCE vs V+US-SOM (OG, V+SOM in brackets):**
pin pad 4 296 vs 317 (p=0.048) [271, 311] · 5 239 vs 272 (p=0.008) [210, 221] ·
**6 146 vs 0 (p=0.048; solved on 4 of 5 seeds: 206, 0, 195, 164, 165)** [69, 40] ·
cartpole 767 vs 744 [692, 770] · cheetah 585 vs 603 [511, 593] · hopper 246 vs 178
[333, 295]. Normalized: vs V+US-SOM pin pads +11.9 pts (p=0.053), DMC +2.4
(p=0.32), **all +7.1 (CI [+2.3,+10.8], p=0.046)**; vs OG all +7.9 (p=0.027), pin
pads +13.6 (p=0.041); vs V+SOM all +5.3 (p=0.24). Cost: pin pad four/five 20-35
below V+US-SOM (exploration pressure never annealed: w 1-4 all run) -> TCE-anneal
(e7000-e7029).

#### e6100–e6129 (lean target 1.3, cap 10; cancelled)

Change vs e6000-e6029 (array 4775275, cancelled at ~1M, archived): adaptive weight
cap 1.0 -> 10 (init 1.0). With proposals counted the table works (policy novelty
0.83-0.96, uniform 0.90-0.96, start-row evidence at decisions median 90-1000), but
the weight sat at the 1.0 cap throughout while lean stayed 0.92-1.05 (below 1 on
pin pad four/five: the manager prefers already-tried goals there, which is what
the reward favours) -- the push was too weak to steer. Returns at ~1M were normal
(pin pad four 261/293, five 236/211, cartpole 737, cheetah 518). Watch for return
loss on solved tasks at matched steps vs V+SOM+even.

#### e6000–e6029 (cap 1.0; cancelled)

Change vs e5000-e5029 (array 4775111, cancelled at ~1-1.5M, archived): the counts
now also include every real manager decision (code of the state where it decided
-> the goal it proposed, weight 1). Diagnosis of e5000: the table had strong
contrast where experience goes (experience-weighted row mass 270-2,250; reached
goals bonus 0.12-0.26, all goals 0.92-0.94), but the manager mostly proposes block
combinations real states never encode to, which are never reached, so they stayed
maximally novel (policy novelty 0.99, lean 1.02-1.07, adaptive weight pinned at its
cap): the term pushed toward unreachable goals. Counting proposals makes a goal
that is proposed but not reached fade. New metric fromto/row_mass_* (evidence at
decision states). Partial e5000 results at matched steps were level with
V+SOM+even (1-2 seeds). Renumbered to e6000+: the robot session uses e50xx.

#### e5000–e5029 (reached pairs only, own adaptive weight; cancelled)

(Renumbered: the other session's robot runs took e2990-e2995 at 12:26 the same
day; array 4775095 cancelled after ~1 min and its dirs removed. e5000+ is used to
stay clear of that session's rising numbers.)

e2960-e2967 (array 4774948) cancelled at ~0.5M: the directed term borrowed the
manager entropy controller's weight, which sits at only 0.004-0.08 (the manager is
near 50% entropy without help), so weight x c=4 was ~1/25 of the unit-scale
advantage signal and varied 20x by task; lean (E_pi / E_uniform) stayed
0.94-1.01, i.e. no direction. Now the term has its own AutoAdapt weight (mult,
inverse) holding lean at 1.3, init 0.1, range 1e-3..1.0 (cap = advantage scale),
vel 0.05. Counts/bins unchanged (start 4 x goal 2, pairs t-k->t, k 1..8, weight 1).
Watch: fromto/weight (at the cap = bonus too flat to reach 1.3), fromto/lean,
manager entropy ~0.5, returns vs V+SOM+even.

#### e2960–e2989 (borrowed entropy weight, cancelled)

Third launch. e2900-e2908 FAILED at startup (the run loop read/wrote the count
table with implicit device transfers, rejected by jax_transfer_guard='disallow';
the CPU smoke runs without the guard). Fixed with explicit device_get/device_put
and a guard test; e2930-e2959 (array 4774938) cancelled before running.

#### e2930–e2959 (pair_weight 1 relaunch, cancelled)

Relaunch of e2900-e2929 (array 4774874, cancelled within ~30 min) with each real
(from, to) pair counted as a full experience (`pair_weight` 1.0, was 1/8): if a
reward were in that combination it would have shown, so one pass makes it
explored. Otherwise identical; the original entry follows.

#### e2900–e2929 (original)

`director director_og wkr_ent_fixed wkr_v3 goal_som_line goal_even fromto_dir
pubmatch`, 6 tasks x 5 seeds, seed-major (`sbatch/pubfromto_params.txt`), A100, %8.
Reference: V+SOM+even (e2000-e2059). New `hrl/fromto.py`: counts of REAL pairs
(goal code of the state at t-k -> at t, k 1..8, weight 1/8, counted at environment
interaction by `FromToCounter` in the run loop, copied into `fromto/tab` every 10k
steps, half-life 0.5M, smear h 0.5); table start 4 x goal 2 bins/block (start 4
bins separates pin pad six prefixes, purity 0.94/0.89 last-2/3, vs 0.55/0.44 at 2
bins). The manager's entropy term becomes weight * [entropy + c * E_pi[1/sqrt(n+1)]]
with the 50% entropy controller's own weight (c 4.0); E_pi computed exactly by
contracting the start row with the per-block policy (no sampling). No imagination
tilt, no reward shaping. Idea: keep the same randomness but aim it at goal regions
not yet reached from the current state; the frontier (unseen transitions between
known states) extends step by step, which is what pin pad six needs.
Checks: fromto/lean (E_pi / E_uniform; >1 means leaning to novelty), fromto/mass,
manager entropy still ~0.5 normalized, speed vs V+SOM+even, pin pad six solves.

### e2800–e2829: table UCB-B, c 3.0, on V+SOM+even (2026-10-27, array 4773889)

**CANCELLED 2026-10-28** after 16 completed (seeds 0-2, part of 2) + 8 partial runs
(e2816-e2823, archived) to free the GPUs for the from-to arm (e2900). Late 3-4M,
seeds 0-2 (V+SOM+even in brackets): pin pad 4 304 (319), 5 259 (273), 6 0 (0),
cartpole 798 (740), cheetah 566 (611), hopper 299 (190). About level overall with
V+SOM+even: pin pads slightly lower, cartpole and hopper higher, cheetah lower;
the online pull faded from ~-0.25 to ~-0.13..-0.24 nats as the table filled. Not
continued: imagination-time tilts do not create new real experience (user's note
2026-10-28); exploration moved to the manager's entropy term (from-to).

Relaunch of e2700-e2729 with c 1.0 -> 3.0, everything else identical. e2700-e2707
(array 4773719) were cancelled at ~1M and archived: the online tilt fell to a pull
of ~-0.09 nats (gain 1.05-1.12) as the table filled with the drifting policy's
picks, vs the fit's -0.28 / 1.41 -- the offline buffer (one checkpoint's picks) is
again optimistic. The pull is roughly linear in c, so 3.0 targets ~-0.3. Decision
rule overnight: if the pull at 1-2M is still < 0.15 nats, raise c again; if > 0.6
or DMC drops below every V+SOM+even seed at matched steps, lower it.

#### (original c 1.0 entry) e2700–e2729: table UCB-B in imagination on V+SOM+even (2026-10-27, array 4773719)

`director director_og wkr_ent_fixed wkr_v3 goal_som_line goal_even ucb_imag_btab
pubmatch`, 6 tasks x 5 seeds, seed-major (`sbatch/pubucbtab_params.txt`), A100, %8.
References: V+SOM+even and V+SOM (e2000-e2059), no rerun. ImagCounts table, cell =
start code at 2 bins/block x goal code at 4 bins/block, Gaussian smear h 0.5 across
bins, 32 policy candidates, Gumbel tilt c 1.0. Why the evenness codebook: its class
steps are near-even (CV 0.38 vs 0.84 on SOM, block ratio 1.7 vs 4), so index bins
are even in goal space and the table needs no measured positions. Why a table: at
widths matching 2x4 bins the full-resolution buffer added nothing but sample noise
and ~30% cost (see e2630). h and c from a fast held-out offline fit
(`tools/collapse_study/ucb_table_fit.py`, probe episodes disjoint from the buffer's):
h 0.5 bonus spread 0.19 vs 0.06 at the old h 1.0; c 1.0 shift -0.28 (worst -0.41),
gain 1.41.
Hypothesis: faster discovery than V+SOM+even (pin pad five/six), no DMC loss.
Checks: speed ~ V+SOM, imag_ucb/novelty_gain ~1.3-1.4 and logp_shift ~-0.3 online,
matched-step returns vs V+SOM+even.

### e2630–e2659: full-resolution UCB in imagination (arm B) on V+SOM (2026-10-26, array 4772645)

**STOPPED 2026-10-27** after seed 0 (complete) + parts of seed 1 (9 cancelled, all
archived). Seed 0 late 3-4M: pin pad 4/5/6 285/251/0, cartpole 581, cheetah 550,
hopper 97 -> vs V+SOM DMC -14.3 pts (p=0.02, seed 0 only), pin pads -3.8. Why it
failed: the counts were far too sparse to mean anything. At full resolution almost
every start code is unique (cheetah: 63k distinct starts among 65k buffered picks;
pin pad four 24k), and h_state 0.5 only lets identical or one-step starts share
counts, so a typical start had 3-25 buffered picks near it; most candidates read
bonus ~1 and the tilt was mostly noise (online novelty gain 1.05-1.14 vs the fit's
1.3). The offline fit was optimistic: buffer and probe states came from the same
short rollouts, so probes had their own time-neighbours in the buffer. Also: one
buffered pick stands for ~2,700 real picks (sample noise), and the KDE cost ~30%
speed. Next: table counts (exact, every pick, ~free) on V+SOM+even, whose even
class steps make index bins even in goal space; fast held-out offline fit
(`tools/collapse_study/ucb_table_fit.py`). (Note: the other session's robot runs
also use e2604-e2608.)

Relaunch of e2600-e2629 (array 4772486, cancelled after 2h: 270k env steps/h vs
~650k for V+SOM, 2.4x slower; e2600-e2602 archived at ~0.58M, tilt already as
fitted: logp shift -0.20, gain 1.06-1.11). Fixes: the kernel's weighted squared
distance is now ONE augmented matrix product per buffer chunk (was several
materialized matrices), and kde_size 131072 -> 65536. Everything else identical.

#### (original entry) e2600–e2629

`director director_og wkr_ent_fixed wkr_v3 goal_som_line ucb_imag_kde pubmatch`,
6 tasks x 5 seeds, seed-major (`sbatch/pubucbkde_params.txt`), A100, %8. Reference:
V+SOM from e2000-e2059 (no rerun). New `ImagKDE` (hrl/explore.py): the arm-B cell
(start code x goal code) at the full 8 classes on all 16 axes, no bins. Counts are a
Gaussian kernel density over a 131k-row ring buffer of sampled imagined picks
(decaying, half-life 0.5M env steps, scaled to the true pick mass); 32 policy
candidates per decision, Gumbel tilt exp(c*bonus). Class distance along a block =
measured decoded distance (`goal_ae.class_positions`, EMA 0.01 per train step),
because on 36 V+SOM checkpoints it tracks where the worker actually ends up after
8 imagined steps better than class index on 35/35 (rank corr 0.88 vs 0.81).
Widths h_goal 0.75 / h_state 0.5 and c 1.5 from the offline fit
(`tools/collapse_study/ucb_kde_fit.py`): bonus spread among one state's candidates
0.10-0.20 on every task and stage; novelty gain of the pick ~1.3 (table arms at
c=3: 1.04-1.11); log-prob shift ~-0.3 to -0.45 nats (table c=10 at -0.5 to -1.2
hurt DMC).
Hypothesis: the tilt now actually changes which goals are tried; >= V+SOM on pin
pads (faster / more pin pad six solves) without the DMC loss of c=10. Checks:
train speed vs V+SOM in the first hour (cancel and shrink the buffer if >40%
slower), imag_ucb/* (pick_bonus, novelty_gain ~1.2-1.4, logp_shift), returns at
matched steps.

### e2000–e2059: SOM class-step evenness loss on the V base (2026-10-23, array 4769800)

Base V = `director director_og wkr_ent_fixed wkr_v3`, two arms, 6 tasks x 5 seeds,
seed-major with both arms per seed (`sbatch/pubsomeven_params.txt`), A100, %8:
- **V+SOM** = base + `goal_som_line` (SOM has not run on V before).
- **V+SOM+even** = base + `goal_som_line goal_even`: new `evenness_loss`
  (hrl/goal_ae.py), weight 1.0 within blocks and 1.0 across blocks. For 16 batch
  codes it sweeps each block through its 8 classes, decodes, and penalizes the
  squared CV of the 7 one-step goal distances (1 - cosine_max) per block, and
  of the per-block mean step across blocks.
Why: the SOM orders classes, but its end steps are ~0.5x an average step and
blocks differ ~4x in how far they move the goal (`ucb_kernel_plot.py`, 90 runs);
LiP cannot fix that (one-sided bound, penalty ~0.002 vs rec 6.4). Weight from an
offline sweep (`experiments/goal_geometry/even_sweep.py`: fresh goal AE on 32k
deter states of each task's OG+SOM seed-0 policy, 50k steps): at 1.0 step CV
0.69-1.36 -> 0.18-0.31, end steps 0.33-0.57 -> 0.69-0.89 of the mean, block ratio
2.4-6.8 -> 1.2-1.7, reconstruction -1..+12%, order kept (0.80-0.99); 10.0 costs
up to +72% reconstruction.
Hypothesis: evener geometry online (step CV ~0.3) at equal reconstruction and
worker goal reward; returns >= V+SOM. Checks every 4h: at 0.5M even loss on and
falling, geometry from the 0.5M checkpoint, rec / goal reward vs V+SOM (cancel
and rerun if broken); 1M/2M/3M matched scores, pin pad and DMC subsets.
**Interim 2026-10-26, 4 seeds (late 3-4M; V / V+SOM / V+SOM+even):** pin pad 4
312/305/320 · 5 278/276/270 · 6 40/50/0 · cartpole 747/782/720 · cheetah
529/607/600 · hopper 284/282/146 (n=3). Online geometry with the loss: step CV
0.22-0.5 (offline baseline ~0.9), end steps 0.66-0.89 of mean, block ratio
1.4-2.8; rec and codebook use equal to V+SOM. Even vs SOM: all -5.9 pts (p=0.065),
DMC -6.9 (p=0.073, cartpole lower in 3/4 seeds, hopper 146 vs 282), pin pads -5.0
(p=0.68, pin pad six: SOM 1 solve of 4, even 0). SOM vs V: +2.0 (p=0.55; cheetah
607 vs 529). Even geometry does not help returns so far and likely costs a little
on DMC. Slurm controller down from ~Oct 25 midday; 13 runs (e2047, e2048-e2059)
still queued, the 8 finished at 4M copied to the bucket but not yet deleted.
**FINAL 2026-10-27, 5 seeds (late 3-4M; V / V+SOM / V+SOM+even):** pin pad 4
312/311/317 · 5 278/221/272 (V+SOM seed 4 never solved five: 0) · 6 40/40/0 ·
cartpole 747/770/744 · cheetah 529/593/603 · hopper 284/295/178. Even vs SOM: all
-1.8 pts (p=0.63), DMC -4.4 (p=0.16, hopper), pin pads +0.8 (p=0.78). SOM vs V: all
-1.2 (p=0.85; DMC +3.2 p=0.20, pin pads -5.6 from the one failed seed). Verdict:
the evenness loss evens the geometry (step CV 0.85 -> 0.37, block ratio ~4 -> 1.7,
order and bin purity unchanged) but does not improve returns; not adopted. The
geometry is handled in the UCB counts instead (measured positions, e2630-e2659).
Figures: collapse_figs/someven_matched.png, ucb_kernel_geometry_someven.png,
even_train.png, ogv_matched.png.
Controller back 2026-10-26 10:12; e2047-e2052 failed at start on saion-gpu25 ("No
visible GPU devices", node still releasing GPUs of outage-stuck jobs), empty dirs
removed and restarted as array 4771522 (same e-numbers, literal restart).

### e2070–e2424: phone robot in the MuJoCo sim — command following, still balance, floor switches (2026-10-23, robot branch)

Flat DreamerV3, `robot [robot_command] robot_sim`, 65 Hz, paced to real time,
`sbatch/submit_sim_robot.sh` with `sbatch/sim_{cmd,still,cl}_r*.txt` (robot
checkout). Asked for Monday 2026-10-26; list and figures in
`/work/DoyaU/vasilache/work/realcmd/`. (e2078, e2079 are real-robot table demos
from another session.)

| batch | runs | question | expectation |
|---|---|---|---|
| cmd r1 | e2070–e2077 (V100, fit1 floors) | why does command following never train on the robot? full stick 4900 vs 1500/2500, carpet/table, product reward | if full stick is infeasible, slower commands track better |
| still r1 | e2086–e2097 (A100) | fit2 sim: carpet vs table; table rewards that stop the one-wheel pivot (wheel_penalty 0.6, still_speed 1000/500, +friction_comp) | still_speed keeps the wheels still at some cost in learning time |
| floor r1 | e2080–e2085 (P100, fit1 floors) | carpet 12 → table 25 → carpet: does the sim reproduce the robot's failure to re-learn after a move? | re-learning slower than a fresh table run |
| still r2 | e2098–e2107 (A100) | still_speed 2000, still 1000 phased in over 5 min, wheel_penalty 1.5/3 | ramp recovers the learning speed |
| cmd r2 | e2108–e2115 (V100, fit2) | current recipe on carpet vs table, friction_comp on/off | tracking on both floors; fc off as good or better |
| floor r2 | e2116–e2124 (P100/A100, fit2) | carpet 15 → table 25 → carpet, carried 0/10/20 s between floors | carrying (policy acting in the air) is what breaks re-learning |

Later batches (all fit2 sim, robot checkout `sbatch/sim_*.txt`): still r3
e2143–e2163, cmd r3 e2164–e2179 (hold, horizon, sigma, ramp), cmd r4
e2180–e2187 (full stick 2500/3500), floor r3 e2125–e2142 (recency, replay 1e6,
wd 1e-2/1e-1, train_ratio 128, beta2 0.99; e2125–e2127 invalid: the Recency
selector crashed the learner, fixed in 5eeb3b1, rerun as e2188–e2190), floor
r3b e2188–e2194, cmd r5 e2195–e2206 (combos), floor r4 e2207–e2224 (alternating
floors, 30-min carpet; wd, replay 1e6), floor r5 e2225–e2233 (L2-init).

**Final (2026-10-24, robot `docs/robot/SIM_COMMAND.md`).** Later rounds:
cmd r6 e2234–e2263, floor r6 e2264–e2287, floors refitted with rolling
stiction (carpet fit6, table fit5), cmd final e2362–e2369/e2401–e2404/e2413–e2416,
late collapse e2370–e2398, floor final e2405–e2412, recency e2417–e2424.
Adopted: `robot_command` horizon 2 s, friction_comp off, full stick 2500;
`robot` wheel_penalty 1.5, replay 1e6 (all experience). Command following
(min to forward corr 0.7, n=4): table 10.4 ± 2.2, stiction carpet
29.4 ± 11.3 (1e5) / 36.4 ± 15.1 (1e6); turns ~9–18. Late collapse on the
stiction carpet (bumper-min after min 10, n=8): 1e5 3.1 ± 2.8 (8/8 fell),
1e6 0.04 ± 0.1. Carpet→table→carpet (n=4): table re-learn 6.6 ± 0.7 (1e5) /
5.7 ± 1.5 (1e6); 2nd carpet visit falls 0.89 ± 0.94 bumper-min with 1e5, 0
with 1e6. Floor switch: wd, L2-init, replay 1e6 do not speed re-learning
(n=6); the real "never re-learns" is not reproduced. Recency 0.5 on top of
1e6: no gain (carpet fwd 32.2 ± 9.5), not adopted.

Interim (21:40): table stillness — wheel_penalty 1.5 cuts the median wheel speed
2662 → 59 mm/s (n=5) for 6.3 vs 5.2 min to balance; carpet unaffected (2.4 min).
Floor switch, minutes to re-learn the table after 15 min of carpet: baseline
6.9 ± 2.2 (n=5, fresh table 5.2), replay 1e6 4.5 ± 1.2 (n=5), wd 1e-1
3.6 ± 0.7 (n=3), recency 0.5 6.3 ± 2.2, beta2 0.99 5.2 ± 1.2, carry 0/10/20 s
no effect. Command following (min to forward corr 0.7, n=2): carpet base 32,
sigma 0.6 16.5, horizon 2 s 20.8; table base 18, horizon 2 s 11.5, ramp 1.0
11.8; full stick 2500 raises the carpet forward gain 0.45 → 0.77.

Early results (2026-10-23 evening): cmd r1 learns command following in the sim
with the current recipe (forward corr 0.82–0.95, turn 0.97 at 69 min); slower
full stick does not help. fit2 sim reproduces the real floors' behaviour: the
table policy pivots on one wheel (~3500 vs ~40 mm/s) as e2061/e2078 did, the
carpet one stands nearly still. still_speed 1000 stops the pivot (both wheels
< ~200) but takes ~10 min to balance (5 without). floor r1 does NOT reproduce
the failure: re-learning after the move takes 2.6 ± 1.1 min (fresh table 3.8),
back on carpet 1.2 min.

### e2425–e2608: phone robot sim — faster command learning, still table, sim vs robot (2026-10-26, robot branch)

Same setup as e2070–e2424 (robot checkout `sbatch/sim_*.txt`, report
`docs/robot/SIM_COMMAND.md` sections 7–8). Numbers taken by other sessions in
between (e2477–e2481 demos, e2494–e2495, e2511–e2602) are not these.

| batch | runs | question | result |
|---|---|---|---|
| fast r1 | e2425–e2450, e2463–e2464 | hindsight command relabelling / left-right mirroring of training batches | relabel 0.5 + mirror 0.5: forward corr 0.7 carpet 22.2 ± 4.7 vs 27.8 ± 5.1 min, table 12.1 ± 2.5 vs 17.4 ± 3.0 (n=4); adopted in `robot_command` |
| yaw r1/r2 | e2451–e2462, e2465–e2476 | gyro yaw-rate penalty for a still table robot | 0.1: still from ~10 min, balance 4.1 ± 0.4 vs 4.5 ± 0.4 min; no effect on carpet; adopted in `robot` |
| eq r1 | e2482–e2493 | balance point redrawn during training (sim policy e2468 drove and spun on the real table, e2478) | robust to a moved balance point (bumper 2% vs 10%), table 2x slower to balance |
| eq r2 | e2496–e2510 | + gearbox stiction 0.2 (closed-loop break-away, refit 0.227 vs stand 0.385) | stick 0.2 + redraw every 180 s: drift 227 ± 57 vs 519 ± 48 mm/s, turn 45 vs 229, table 6.6 ± 0.8 min; now `robot_sim` |
| eq r3 | e2603–e2608 | command table/carpet and carpet balance in the matched sim, for the robot | carpet balance 2.7–3.3 min and still at eq −1…+1° (all but e2505, late collapse); command fwd corr 0.7: table 19.5 ± 9.5 vs 11.6 ± 2.5, carpet 16.0 ± 2.0 vs 25.5 ± 4.3 min (n=2 vs 4); try e2503, e2608, e2604, e2605 |

### e1910–e1969: worker on DreamerV3 settings, on OG + fixed worker entropy (2026-10-22, array 4768718)

Base `director director_og wkr_ent_fixed`, plus one of two arms, 6 tasks x 5
seeds each, seed-major with both arms per seed (`sbatch/pubwkrv3_params.txt`),
A100, %8. Manager settings unchanged; horizon stays 100.
- **R = `wkr_v3_retnorm`**: worker return normalization percentile 5-95, floor 1.0
  (DreamerV3), the scale its fixed 3e-4 entropy is calibrated against.
- **V = `wkr_v3`**: R + no worker advantage normalization + worker EMA target
  critic (0.02 every step, slow-reg 1.0, no slow targets) + worker LaProp lr 4e-5,
  wd 0 on its own optimizer (`wkr_own_critic/advnorm/opt`, new, default off).
Why: fixed worker entropy (e1880–e1909) won big on pin pads but lost on DMC
(hopper −108, cheetah −57). Hypothesis: R recovers DMC while keeping the pin pad
gain; V at least as good as R. Compare to OG (e1230–e1289) and OG + fixed worker
entropy (e1880–e1909) with `compare_late.py wkrv3`.
-> R (or V) ≥ OG on DMC and ≈ e1880 on pin pads: new base; then re-run SOM,
mask and UCB-imag on it. V > R: ablate V's parts. Neither fixes DMC: consider
fixed worker entropy for discrete-action tasks only, or a higher DMC coefficient.
The UCB-imag array 4767281 (old base) stays on hold until this is decided.
**2026-10-24: V adopted as the base (as is); R cancelled after 3 seeds** (seeds 3-4
of R, e1946-e1950 / e1958-e1963, cancelled; e1946-e1950 archived partial). V stays to 5
seeds. 3-seed late means (R / V; OG; fixed ent): pin pad 4 310/308; 270; 321 · 5
278/280; 210; 283 · 6 72/101; 70; 129 · cartpole 733/684; 691; 705 · cheetah
452/537; 509; 463 · hopper 297/284; 335; 220. Why V: R keeps advantage
normalization, so |A| ~0.6 and the 3e-4 entropy is ~0.05% of it (worker goes
deterministic, cheetah -5.2 nats, as fixed ent); V's |A| is ~0.015-0.03 (returns
/ P95-P5 spread of 12-65 read from the checkpoints -- the floor 1 never binds), so
entropy is ~1% of |A|, the same regime as flat DreamerV3 (1-4%). Pin pads stay
near-deterministic, cheetah recovers. (`tools/collapse_study/wkr_ent_balance.py`,
`wkr_diag.py`.)
**V final, 5 seeds (late 3-4M; OG):** pin pad 4 312 (271), 5 278 (210), 6 40 (69),
cartpole 747 (692), cheetah 529 (511), hopper 284 (333). Normalized vs OG: pin pads
+6.6 pts (p=0.32), DMC +0.8 (p=0.67), all +3.7 (p=0.29). Vs fixed entropy: DMC
+6.4 pts (p=0.0015), pin pads -11 (p=0.065, pin pad six 40 vs 129), all -2.5 (p=0.53).

### e1880–e1909: OG with fixed worker entropy (2026-10-20, array 4767814) -- base-arm check, runs first

`director director_og wkr_ent_fixed pubmatch` (= OG with `worker_actent_adapt
False`, so the worker uses the fixed `imag_loss.actent` 3e-4; manager entropy
stays adaptive). 6 tasks x 5 seeds, pin pads first (e1880–e1894), then DMC
(e1895–e1909) (`sbatch/pubwkrent_params.txt`), A100 128G, `RUN_ENVS=4
DMC_PROPRIO=False`, %6; the UCB array 4767281 was throttled to 2 so this batch
gets the slots first, since its outcome decides the base for UCB/masking.
Why: on the robot (branch smartphone-robot-bridge, `hrl_robot_fast`) fixed worker
entropy was the biggest single gain (balance 0.49 -> 0.75, command 0.41 -> 0.67);
fixing the MANAGER's entropy hurt there, so only the worker changes. In OG the
worker controller holds normalized entropy at 0.50 for the whole run on pin pads
with a weight ~0.3 (pin pad four/five reach 271/411 and 210/352 of the
shortest-path return), while on DMC it is nearly off (weight 0.002–0.015,
entropy 0.56–0.62 sustained by minstd). Hypothesis: higher pin pad returns
(four/five closer to the optimum, more pin pad six solves), DMC unchanged.
Compare against OG (e1230–e1289), late 3–4M mean, exact permutation p.
-> if pin pads improve and DMC does not drop: adopt as the new base, re-run
SOM and the follow-ups on it; if DMC drops, consider it for pin pads only;
if nothing moves, keep OG. (OG+v3, e1300–e1329, also had fixed entropy but changed
seven things at once and lost, so it does not answer this.)
Watch: `tools/collapse_study/compare_late.py wkrent`.
**2026-10-20 16:55:** early read strongly positive -- e1880 pin pad four 330 at
1.33M and e1881 pin pad five 252 at 1.22M (250k-window means) vs OG 275 / 196 and
above every OG+SOM seed at the same step. The UCB-imag array 4767281 was put on
HOLD (its 6 running tasks requeue-held, ≤15 min lost) so this batch has all 8
GPUs (throttle 8). Release with `scontrol release 4767281` once this batch has
nothing pending -- or cancel it if fixed worker entropy becomes the new base.

**Result (2026-10-22, all 30 done; 3-4M mean ± sd over 5 seeds, exact permutation p vs OG).**

| task | OG | OG + fixed worker entropy | p |
|---|---|---|---|
| pinpad_four | 271 ± 9, 5/5 @0.20M | **320 ± 10**, 5/5 @0.15M | 0.008 |
| pinpad_five | 210 ± 12, 5/5 @0.30M | **283 ± 13**, 5/5 @0.35M | 0.008 |
| pinpad_six | 69 ± 94, 2/5 @2.27M | 131 ± 119, 3/5 @1.60M | 0.29 |
| cartpole | 692 ± 32 | 689 ± 108 | 0.98 |
| cheetah | 511 ± 38 | 454 ± 38 | 0.06 |
| hopper | 333 ± 82 | **225 ± 29** | 0.02 |

Big, clean gain on the pin pads (four and five above every OG and OG+SOM seed;
six solved earlier and more often), a loss on DMC (hopper −108, cheetah −57).
On DMC the fixed 3e-4 is ~10x below what the controller settled at (0.002-0.015),
and the worker still uses OG's mean/std return normalization, whereas DreamerV3's
fixed 3e-4 is calibrated against percentile normalization with a floor of 1.
-> not adopted as-is; next: the worker on DreamerV3 settings (e1910–e1969).

### e1820–e1879: OG + SOM + UCB inside imagination, c=3, arms A / B (2026-10-20, array 4767281)

`director director_og goal_som_line ucb_imag_{a,b} ucb_imag_c3 pubmatch`, 6 tasks
x 5 seeds per arm, A (e1820–e1849) all seeds first, then B (e1850–e1879)
(`sbatch/pubucbimag_c3_params.txt`), A100 128G, `RUN_ENVS=4 DMC_PROPRIO=False`,
%8; names in `bench_droplist.txt` so the bench watchdog does not adopt them.
Mechanism (`hrl/explore.py:ImagCounts`, `agent.mgr_ucb_imag_c`): at every
manager decision **in imagination training** (~2,048 per update, ~512M per run
vs ~500k real), draw 8 policy samples and pick one with the Gumbel rule (weights
exp(c·bonus)), bonus 1/sqrt(n+1) from a table of IMAGINED picks, decaying
(half-life 0.5M env steps; the codebook drifts) and smeared one class wide over
SOM neighbours. The manager trains on the picked goal with no importance
correction (a fully corrected tilt would leave the expected update unchanged;
the bias is the point). Env-time UCB off. A = goal code at 8 bins (8^8 = 16.7M
cells); B = (start-state SOM code, 2 bins) x (goal, 4 bins) = 16.7M cells,
i.e. "rarely tried from here". Why: env-time UCB (e1430–e1459) added nothing
over SOM, and goal discovery happens in imagination, which it never touches.
Hypothesis: earlier pin-pad sequence discovery and ≥ OG+SOM late scores; B ≥ A
on the pin pads. Compare to OG+SOM (e1330–e1419) and OG+SOM+UCB (e1430–e1459).
-> if `imag_ucb/novelty_gain` ~1 past 300k, raise c; if A and B still trail
OG+SOM on DMC by 1M, the count tilt in imagination is a dead end -> scored
Gumbel-MuZero version over the 8 candidates.
**First attempt at c=10 (array 4766820, e1760–e1819), cancelled 2026-10-20.**
e1760–e1771 ran 0.1–1.5M (archived, replay skipped); the rest never started.
Every DMC run fell below the full OG+SOM 5-seed range (250k-window mean, this
vs OG+SOM mean [min–max]): cartpole e1763 202 vs 504 [338–593] @0.58M, cheetah
e1764 219 vs 333 [297–399] @0.52M, hopper e1765 1 vs 53 [6–92] @0.53M; seed 1
the same at 0.1M; pin pad four e1760 221 vs 262 [238–276] @1.46M; pin pad five
e1761 better (213 vs 155 [0–203]). Diagnostics behaved as designed (gain
1.07–1.23, logp shift −0.35 to −1.2 nats), so the pull was too strong, not
broken; c=3 (`ucb_imag_c3`) cuts it roughly threefold.
Watch: `python tools/watch_pubucbimag.py`.

### e1430–e1459: OG + SOM + UCB (2026-10-15, array 4762301)

`director director_og goal_som_line mgr_ucb pubmatch`, 6 tasks x 5 seeds,
seed-major (`sbatch/pubucb_params.txt`), A100 128G, `RUN_ENVS=4
DMC_PROPRIO=False`, %8. UCB = tilted sampling among 8 manager candidates,
`mgr_ucb_c` 10, `select_bins` 4 (the only setting with valid prior runs,
e706–e717; c=20 runs e660–e675 used the retired argmax rule), with OG's
`mgr_expl_weight` 0.1 (e706–e717 used 0.15) and SOM alone, not SOM+LiP.
Compared against OG (e1230–e1289) and OG+SOM (e1330–e1419).
Hypothesis: the selection-time count bonus adds exploration without changing
the manager's objective; expected gain on cheetah (e714/e715 beat every
Director seed) and on the long pin pads. Status: queued.

### e1330–e1419: SOM / LiP / SOM+LiP on `OG`, queued early (2026-10-09, array 4751562)

Queued behind e1300–e1329 to hold queue age; base is `OG` (`director
director_og pubmatch`) unless OG+v3 wins the comparison above, in which case
`director_og` is swapped for `mgr_expl_perc002` in `sbatch/pubgae_params.txt`
for every task not yet started (the launcher re-reads PARAMS at task start)
and started ones are relaunched. Tags, each layered on the base:
SOM = `goal_som_line`; LiP = `goal_lipvq_prod lip_relu goal_vq_f32`;
SOM+LiP = `goal_som_lipvq_line_prod lip_relu goal_vq_f32` (resolves identical
to the benchmark's `som_lip director_og` + `pubmatch`). The SOM arm keeps the
default SiLU trunk (ReLU belongs to the LiP tag). New block `goal_vq_f32`.
Order: seed-major, then SOM/LiP/SOM+LiP, then the 6 tasks (e1330–e1347 seed 0,
... e1402–e1419 seed 4). 90 runs, A100 128G, `RUN_ENVS=4 DMC_PROPRIO=False`.

### Result, e1197–e1214 (2026-10-07 04:45): Director's 16x64 update shape

Mean return over 3–4M (3 seeds), vs the same config at 4x32 (e1071–e1094):

| task | 4x32 | 16x64 | sustained-50 crossing (16x64) |
|---|---|---|---|
| Pin Pad Four | 278 ± 11 | 274 ± 3 | 0.15M x3 (4x32: 0.05M) |
| Pin Pad Five | 236 ± 8 | 216 ± 2 | 0.40–1.05M (4x32: 0.05–0.35M) |
| Pin Pad Six | 65 ± 91 | 0 ± 0 | never (4x32: 1/3 at 1.7M) |
| cartpole swingup | 692 ± 27 | 716 ± 28 | |
| cheetah run | 433 ± 6 | 467 ± 3 | |
| hopper hop | 322 ± 67 | 266 ± 53 | |

**Reading.** With the published Director's update shape the fix still holds
the sequence on Pin Pad Four/Five (6/6 seeds to 4M); discovery is slower on
Five, and no seed solves Six. Control Suite within seed noise of 4x32
(cheetah slightly up, hopper slightly down). Runs are ~2.4x faster in wall
time (~5 h per 4M on A100: training is ~21% of wall time vs ~85% at 4x32).
At equal gradient updates (0.25M) our 4.2M-param Director matches or beats
the 53M-param published Director on Pin Pad Four/Five and cartpole.
Figures: `26_04_HRL-paper/figures/motivation/size6m_vs_published{,_samples}.png`
(also in `collapse_figs/`). Note: e1197–e1204 also name another session's
`cartpole_rt` runs; ours are the `*_director-director_og_s*` dirs.

### e1197–e1214: director_og with TF Director's update shape (launched 2026-10-06, array 4744957)

To compare like for like with the published Director curves, `director_og`
now trains on 16x64 = 1024 samples per update at replay ratio 64, i.e. one
update per 16 env steps (0.25M updates over 4M), exactly TF Director's
`train_every 16 / batch_size 16 / replay_chunk 64`. Everything else unchanged:
size6m networks, 4M steps, lr 1e-4, `hrl_repval_grad False` (the WM fix),
real replay rewards. `bs4x32` (layer last) reproduces the earlier 4x32 runs.
All six tasks x 3 seeds, A100, 128G (`job_logs/dirbatch_*.tsv`): e1197–99
pinpad_six, e1200–02 pinpad_five, e1203–05 pinpad_four, e1206–08 cartpole,
e1209–11 cheetah, e1212–14 hopper. Compare against e1071–e1094 (same at 4x32)
and the published Director. The batch-length-64 study e1095–e1112 was stopped
here with e1111/e1112 (hopper s1/s2) unfinished at 0.96M / 0.58M.

### Result, e1080–e1094 (2026-10-04 02:30): the fix on the other benchmark tasks

`wm_norepgrad steps4m` vs the benchmark's `director_og` baselines e919–e936,
3 seeds each, 4M steps. Mean +- std over seeds of each seed's mean return in
3–4M (`tools/collapse_study/transfer_summary.py`; the paper's table is generated
by `26_04_HRL-paper/figures/motivation/make_collapse_table.py`):

| task | director_og | wm_norepgrad | note |
|---|---|---|---|
| pinpad_five | 1 ± 1 | **236 ± 8** | 3/3 hold to 4M (cross-50 0.05–0.35M); baselines find then lose by ~1M |
| pinpad_six | 1 ± 1 | 65 ± 91 | 1/3 finds it at 1.7M and holds (194); 2/3 never find it. Discovery, not collapse |
| cartpole swingup | 640 ± 42 | 692 ± 27 | |
| cheetah run | 513 ± 78 | 433 ± 6 | lower; all 3 fix seeds below 2 of 3 baselines |
| hopper hop | 253 ± 63 | 322 ± 67 | |

**Reading.** The fix carries to Pin Pad Five unchanged. Pin Pad Six stays
unsolved for a different reason (the sequence is rarely found at all). On the
Control Suite nothing is resolved with 3 seeds; cheetah is the one task where
the change may cost return.

Run notes: these were launched on V100/P100 and moved to A100 mid-run from
their own RUN_DIR (`tools/collapse_study/migrate_to_a100.sh`, `auto_migrate.sh`);
64G jobs hit host OOM near 3.6M (in-RAM replay) and were resubmitted at
120/128G by `keep_alive.sh`. e1083 (pinpad_six s0) ran as two jobs on the same
RUN_DIR for ~11 min on 10-03 16:23 (keeper/migration race, since fixed), so a
few episodes around 1.5M are logged twice; it scores 0 throughout. Figures:
`/work/DoyaU/vasilache/work/collapse_figs/wmfix_{pinpad4,transfer}.png`; paper
section 3.3 (`26_04_HRL-paper` commit 979dfce).

### e1060–e1067: reset one component of a collapsed run (2026-10-02)

**Question.** Why does `director_og` never re-find the pinpad sequence once it
has lost it? Take the collapsed controls e1057–59 at their ~1.17M checkpoint
(with replay), re-initialise ONE component — weights, optimizer state,
normalizers, slow targets — and continue to 1.6M. Recovery after a reset says
that component's state is what blocks rediscovery. Reset done offline by
splicing a fresh step-0 checkpoint of the same seed into the run's checkpoint
(`tools/splice_reset.py`; the in-run `run.reset_regex` path trips ninjax when
it re-calls `_init_params`, and is kept only as a no-op marker check).

| reset | runs | score after reset, 50k bins (+0 → +0.42M) |
|---|---|---|
| nothing | e1060 / e1061 | 33 0 8 0 … 0 / 0 5 1 0 … 0 |
| **manager** | e1062 | **122 180 125** 1 24 8 6 5 7 |
| manager | e1063 / e1067 | 21 2 0 … 0 / 11 2 22 0 3 0 … |
| goal AE | e1064 / e1065 | 24 1 1 0 2 … / 0 0 0 1 5 0 … |
| worker | e1066 | 0 0 2 53 0 0 2 0 0 |

(First-bin 20–30s in several arms are one or two lucky episodes of the old
policy; a 50k bin holds ~25 episodes.)

**Reading.** Only a fresh manager re-found the sequence, and only on 1 of 3
seeds — immediately (≤50k steps, score up to ~230 per episode) — then lost it
again ~0.15M later. The second loss has the original collapse's signature in
the same bin: worker goal reward 0.45 → 0.57, manager entropy 0.51 → 0.61.
Resetting the goal AE or the worker never helped; doing nothing never helped.
So (i) the collapsed manager's own state is part of why it cannot recover — a
fresh one can re-find the sequence through the same, already-drifted world
model, worker and goal AE — but (ii) recovery is not reliable (1/3), and (iii)
whatever causes the loss is still active and re-fires. Small samples (1–3
seeds per arm); treat as directional.

Figure: `/work/DoyaU/vasilache/work/collapse_figs/reset_scores.png`.

## BENCHMARK COMPLETE — 252/252 cells (2026-09-25)

14 arms x 6 tasks x 3 seeds, every cell at its target step count. Means of the
per-seed late-20% windows.

| arm | cartpole | cheetah | hopper | pp4 | pp5 | pp6 |
|---|---|---|---|---|---|---|
| **`dreamerv3`** | **868** | **901** | 319 | 381 | 206 | 0 |
| `dreamerv3 size50m` | 858 | 857 | 310 | **402** | **219** | 0 |
| `director` | 654 | 226 | 0 | 46 | 0 | 1 |
| `som_lip` | 707 | 426 | 79 | 159 | 5 | 0 |
| `director mgr_expl_perc01` | 700 | 379 | 64 | 110 | 42 | 0 |
| `som_lip mgr_expl_perc01` | 711 | 340 | 66 | 156 | 0 | 0 |
| `director mgr_expl_perc002` | 599 | 220 | 68 | 122 | 2 | 0 |
| `som_lip mgr_expl_perc002` | 707 | 292 | 61 | 101 | 0 | 0 |
| `director director_og` | 637 | 515 | 260 | 0 | 0 | 1 |
| `som_lip director_og` | 717 | 513 | 279 | 75 | 34 | 0 |
| `director director_og size50m` | 660 | **726** | 266 | 1 | 12 | 2 |
| `som_lip director_og size50m` | 714 | 603 | **323** | 1 | 10 | 0 |
| `director mgr_expl_perc002 size50m` | 728 | 391 | 114 | **270** | **101** | 0 |
| `som_lip mgr_expl_perc002 size50m` | **741** | 302 | 120 | 203 | 75 | 0 |

(bold = best flat and best hierarchical arm per column)

### What the benchmark answered

**1. Flat DreamerV3 beats the hierarchy on five of six tasks, at both scales.**
Best hierarchical arm as a fraction of the best flat arm: cartpole 0.85,
cheetah 0.81, pinpad_four 0.67, pinpad_five 0.46, pinpad_six undefined (all
zero). The ordering in \citet{hafner_deep_2022} does not reproduce here.

**2. The single exception is hopper_hop.** `som_lip director_og size50m`
reaches 323 against 319 for flat `dreamerv3` and 310 for `dreamerv3 size50m` --
a tie, and the only column where a hierarchy is not behind. `director
director_og size50m` has a seed at 456, the highest single-seed hopper number
in the benchmark. This is the one place the hierarchy earns its complexity, and
it is also the task where plain `director` scores exactly 0.

**3. Pin Pad Six is unsolved by everything**, flat included, at both scales and
at 4M steps. It should be dropped from future comparisons rather than reported
as a hierarchy failure.

**4. Model scale does nothing for the flat agent and a lot for the hierarchy.**
`dreamerv3` vs `dreamerv3 size50m` is within noise on all six tasks (868/858,
901/857, 319/310, 381/402, 206/219, 0/0) at 11x the parameters. Every
hierarchical arm improves with scale, some sharply: `director director_og`
cheetah 515 -> 726, `director mgr_expl_perc002` pinpad_four 122 -> 270 and
pinpad_five 2 -> 101.

**5. Open question (i) — which arm is "DirectorV3" — has no single answer, at
either scale.** At `size6m` `som_lip director_og` is the best compromise: it is
the only arm strong on dense tasks (717/513/279) while non-zero on sparse ones
(75/34). At `size50m` the split hardens instead of closing -- `director_og`
wins dense (cheetah 726) and is dead on sparse (pp4 1, pp5 12), while
`mgr_expl_perc002` wins sparse (pp4 270, pp5 101) and gives up cheetah (391).
The paper cannot name one arm "the hierarchy at matched scale" without choosing
which half of the benchmark to represent. **This is a decision for the author,
not a measurement.**

**6. Open question (ii) — the 0.02 exploration floor — is scale-dependent, and
it holds on both trunks.** `director mgr_expl_perc002` pinpad_four 122 -> 270
and pinpad_five 2 -> 101 going from size6m to size50m; `som_lip
mgr_expl_perc002` 101 -> 203 and 0 -> 75. At size50m both cross the sustained-50
bar on 3/3 seeds on pinpad_four, against 2/3 and 1/3 at size6m. The 09-13 entry
calling 0.02 a dead end was measured only at size6m and is corrected: at 4.19M
parameters the manager never produces an exploration signal worth protecting;
at 45.6M it does.

### Cost

2026-09-04 to 2026-09-25, 252 runs, roughly 302M env steps. Peak concurrency 24
GPUs (8 each on gpu-a100/v100/p100); the last week ran on A100 alone because
`size50m` is a 24 GB model and the V100/P100 cards are 16 GB.

### Confirmed: the 0.02 floor works at size50m and not at size6m (2026-09-21)

226 of 252 cells. `director mgr_expl_perc002 size50m` has finished pinpad_five
and the scale-dependence flagged on 09-19 is real, not seed noise:

| task | `perc002` size6m (complete) | `perc002` **size50m** | flat size50m |
|---|---|---|---|
| pinpad_five | 0 / 6 / 0 → **2** | 108 / 191 / 3 → **101** | 337 / 0 / 319 → 219 |
| pinpad_four | 142 / 0 / 225 → 122 | 375 / 227 / (1 running) | 402 |
| cheetah | 408 / 106 / 147 → 220 | 380 / 421 / 373 → **391** | 857 |
| cartpole | 521 / 649 / 628 → 599 | 723 / 734 / 726 → **728** | 858 |

101 on pinpad_five is **2.4x the best size6m hierarchical arm** on that task
(42, `director mgr_expl_perc01`) and 46% of flat, where every size6m HRL arm
sat below 20%. Cheetah and cartpole improve too, and with far tighter seed
spread (373-421 against 106-408 at size6m).

**The 09-13 "0.02 is a dead end" entry is wrong as stated** and should be read
as "0.02 does nothing at size6m". The floor sets how small an exploration
return has to get before it stops being normalized; at 4.19M parameters the
manager apparently never produces a signal worth protecting, and at 45.6M it
does. That is a statement about when the exploration bonus becomes useful, not
about the floor value itself.

**`som_lip director_og size50m`** finished cheetah at 634/574/601 (603) against
~726 for `director director_og size50m`. At size6m the two trunks were level on
cheetah (513 vs 515); at size50m the Director trunk is ahead. The trunk
ordering is not stable across scale, so neither "SOM/LiP is better" nor the
reverse should be claimed without saying at which size.

### size50m in progress: the 0.02 floor may be scale-dependent (2026-09-19)

210 of 252 cells. Only `dreamerv3 size50m` is complete across all six tasks;
the other four size50m arms are part-way, so what follows is provisional and
flagged as such.

**The one that should change our minds.** `director mgr_expl_perc002 size50m`
-- the 0.02 exploration floor I recorded as a dead end on 09-13 -- is producing
the best hierarchical pinpad numbers in the benchmark:

| task | `...perc002` **size6m** (complete) | `...perc002` **size50m** (partial) | flat size50m |
|---|---|---|---|
| pinpad_four | 142 / 0 / 225 | **375** / ~0 | 402 |
| pinpad_five | 0 / 6 / 0 | **108 / 191** / ~9 | 337 / 0 / 319 |

At size6m the 0.02 floor did nothing on pinpad_five (0/6/0). At size50m two
seeds read 108 and 191, against 42 for the best size6m arm on that task. The
"0.02 is no better than no floor" conclusion was drawn entirely at size6m and
may not carry: it is plausible that the floor only matters once the model is
large enough to make use of the exploration signal. Seed variance is large
(pinpad_four is 375 and ~0), so this needs its remaining seeds before it is
more than a hypothesis. **Do not cite the 09-13 dead-end entry without this
caveat.**

**`director director_og size50m`**, still partial: cartpole complete at
688/638/653 (660), cheetah 684/774/719 (~726, against 857 for flat -- the best
hierarchical cheetah anywhere in the benchmark), hopper 456 / ~344 / 1 with a
third seed that has produced nothing yet, and pinpad_four complete at 0/3/0.
The dense gains hold at scale; the sparse failure holds too.

**`som_lip director_og size50m`** has one to two seeds per cell so far: cheetah
634/~593, hopper 229/~236, cartpole 712. Below the Director trunk on cheetah at
this size, which is the opposite of the size6m ordering -- another reason to
wait for seeds before drawing the size50m picture.

### `som_lip director_og` is the best hierarchy, and it answers the open question (2026-09-17)

Ten arms complete, 196 of 252 cells. Means of the per-seed late-20% windows:

| arm | cartpole | cheetah | hopper | pp4 | pp5 | pp6 |
|---|---|---|---|---|---|---|
| `dreamerv3` | 868 | **901** | **319** | **381** | **206** | 0 |
| `dreamerv3 size50m` | 858 | 857 | 310 | 402 | 219 | 0 |
| `director` | 654 | 226 | 0 | 46 | 0 | 1 |
| `director mgr_expl_perc01` | 700 | 379 | 64 | 110 | 42 | 0 |
| `director director_og` | 635 | 515 | 260 | 0 | 0 | 1 |
| `som_lip` | 707 | 426 | 79 | 159 | 5 | 0 |
| `som_lip mgr_expl_perc01` | 711 | 340 | 66 | 156 | 0 | 0 |
| **`som_lip director_og`** | **717** | **513** | **279** | 75 | 34 | 0 |

**The dense/sparse trade-off recorded on 09-14 was a property of the Director
trunk, not of the og hyperparameters.** `director director_og` buys dense
performance and gives up every pinpad (0 / 0 / 1). `som_lip director_og` gets
the same dense numbers -- cartpole 717 vs 635, cheetah 513 vs 515, hopper 279
vs 260 -- and keeps sparse performance (75 / 34 / 0). The goal autoencoder is
what survives the switch to `meanstd` normalization.

It is the best hierarchical arm on all three dense tasks and the only one that
is simultaneously strong there and non-zero on pinpad. It still trails flat
DreamerV3 everywhere: 0.83 of flat on cartpole, 0.57 on cheetah, 0.87 on
hopper, 0.20 on pinpad_four.

**Recommendation for the paper, not yet acted on:** the figure's "DirectorV3"
is `director mgr_expl_perc01`, chosen when the exploration floor was the only
thing that made the hierarchy work at all. On complete data `som_lip
director_og` beats it on five of six tasks (717/513/279/75/34 against
700/379/64/110/42) and is the natural single arm to carry the name. Changing
which arm the paper calls DirectorV3 is a scientific choice, so it is flagged
rather than made.

### `director director_og` complete on all six tasks (2026-09-15)

56 cells done. The whole arm has landed, so the trade-off recorded yesterday
can be stated with three seeds everywhere. Means of the per-seed late-20%
windows, against flat DreamerV3 at the same size:

| task | flat `dreamerv3` | `director director_og` | ratio |
|---|---|---|---|
| cartpole | 868 | 635 (664/572/668) | 0.73 |
| cheetah | 901 | 515 (524/603/419) | 0.57 |
| hopper_hop | 318 | **260** (165/319/296) | **0.82** |
| pinpad_four | 381 | 0 (0/0/1) | 0.00 |
| pinpad_five | 206 | 1 (2/0/0) | 0.00 |
| pinpad_six | 0 | 1 (0/0/2) | — |

Hopper is the closest any hierarchical arm has come to the flat agent at this
scale, and it is the task where plain Director scores exactly 0. The sparse
column is unchanged: `director_og` produces nothing on any pinpad.

**One sparse result did move.** `som_lip director_og` finished pinpad_five at
52 / 3 / 48 -- the first non-zero pinpad_five from any og arm, against 2/0/0
for the Director trunk. It is still a fifth of flat (206), but it says the goal
autoencoder and the og hyperparameters are not simply additive: the SOM/LiP
trunk keeps something on the sparse task that the Director trunk loses.

**size50m, single seeds so far, and the numbers are the best HRL results in the
benchmark**: `director_og size50m` cheetah 774 at 4M (against 515 at size6m and
901 for flat), hopper 456 (against 318 for flat), cartpole 688. Three of the
six tasks now have a hierarchical arm at or above the flat agent at 50M
parameters. Hold judgement until the other two seeds land -- one seed produced
the 2026-09-10 hopper claim and this is the same exposure -- but if it holds,
the story changes from "the hierarchy never wins" to "the hierarchy needs both
Director's hyperparameters and the larger model".

### director_og trades sparse for dense (2026-09-14)

48 cells complete. `director director_og` finished cheetah and both smaller
pinpads, and the two directions are opposite:

| arm | cheetah | hopper | pinpad_four | pinpad_five |
|---|---|---|---|---|
| flat `dreamerv3` | **901** | 318 | **381** | 296/0/321 |
| `director` | 226 | 0 | 0/0/139 | 0 |
| `director mgr_expl_perc01` | 379 | 64 | 222/3/104 | 128/0/0 |
| `director director_og` | **515** (524/603/419) | 242* | **0/0/1** | **2/0/0** |
| `som_lip director_og` | 468* (498/553/354) | 240* | 3/105/195* | 52/20/18* |

\* not all three seeds at 4M yet.

On the dense tasks `director_og` is far ahead of every other HRL arm -- cheetah
515 against 379 for the best exploration-floor arm and 226 for plain Director,
and hopper around 242 where plain Director scores exactly 0. On the sparse ones
it is the **worst** arm we have run: pinpad_four 0/0/1 complete, against
0/0/139 for plain Director and 222/3/104 with the floor. It did not merely fail
to help, it removed what little the other arms had.

That is a coherent story rather than noise. `director_og` swaps `perc` return
normalization for Director's `meanstd` with a `1e-2` floor on every stream
including the exploration return, which is the opposite of the change that
rescued pinpad in the first place (`mgr_expl_perc01`, floor 0.1 on a `perc`
normalizer). The og recipe is tuned for tasks where the extrinsic return is
informative; on a task whose extrinsic reward is identically zero until the
goal is reached, it puts the manager back where it started.

**Scale still does nothing for the flat agent.** `dreamerv3 size50m` is now
complete on five tasks and matches `size6m` within noise everywhere: cartpole
858 vs 868, cheetah 857 vs 901, hopper 310 vs 318, pinpad_four 402 vs 381,
pinpad_five 337/0/319 vs 296/0/321.

**For the paper:** the figure's DirectorV3 arm is `director mgr_expl_perc01`.
If the headline is "the best hierarchy we can build at matched scale", that is
now `director_og` on dense tasks and `mgr_expl_perc01` on sparse ones, and no
single arm wins both. Worth a decision before the figure is final.

### The floor value is settled: 0.1, not 0.02 (2026-09-13)

36 cells complete. Both `mgr_expl_perc002` arms finished on the dense tasks, so
the three-point comparison the 0.02 batch was launched to make is now closed.
Means of the per-seed late-20% windows:

| arm | cartpole | cheetah | hopper |
|---|---|---|---|
| `director` (no floor) | 654 | 226 | 0 |
| `director mgr_expl_perc002` (0.02) | 599 | 220 | — |
| `director mgr_expl_perc01` (**0.1**) | **700** | **379** | 64 |
| `som_lip mgr_expl_perc002` (0.02) | — | 292 | 61 |
| `som_lip mgr_expl_perc01` (**0.1**) | — | **340** | 66 |

**0.02 is not a smaller version of the same benefit -- it is no benefit.** On
cartpole and cheetah it lands within noise of having no floor at all (599 vs
654, 220 vs 226), while 0.1 gains +7% and +68%. The measurement that produced
0.02 (median observed exploration-return range 0.167, minimum 0.034) argued for
a floor just under the smallest range seen; what that actually does is leave
the stream unnormalized in exactly the regime the floor exists to fix. Read
`mgr_expl_perc002` as a dead end and use 0.1.

**Scale does not help the flat agent on cheetah.** `dreamerv3 size50m`
completed at 853 / 852 / 866 (mean 857) against 907 / 897 / 900 (mean 901) for
`dreamerv3` at `size6m` -- 11x the parameters, slightly worse. Whatever limits
these runs on cheetah, it is not model capacity.

One oddity worth watching: plain `som_lip` pinpad_four reads 137 / 245 / 94
with one seed crossing 50, better than `som_lip mgr_expl_perc002` (74/160/71)
and comparable to `som_lip mgr_expl_perc01` (302/57/108). Pinpad_four seed
variance is large enough that none of these three separate.

### The exploration floor on cheetah, both trunks (2026-09-12)

`director` cheetah completed at 234 / 123 / 320 (mean 226, late-20%). Against
the same arm with the exploration floor, `director mgr_expl_perc01` at
433 / 480 / 223 (mean 379), that is the clearest single-factor comparison we
have on a dense task: +68% from giving the manager's exploration return its own
normalizer floor. Both remain far below flat DreamerV3 at 901.

Scheduling note: the A100 partition became contended on 2026-09-11 -- we were
held to 3 of our 8 GPUs for about six hours, recovering to 5. The five size50m
arms can only run there (24 GB model, 16 GB cards elsewhere), so the projected
finish moved from 09-19 to 10-03 at 3 GPUs. It returns to ~09-25 at 5 and
~09-20 at 8, so it recovers without intervention if the squeeze keeps easing.
`sbatch/bench_forecast.py` now projects from the GPUs actually held rather than
from our quota.

### Pinpad, all complete cells (2026-09-11)

Read as the sustained-50 crossing plus a late-20% window, never the final
last-15. 20 cells are now complete at 3 seeds.

| arm | pinpad_four | pinpad_five | pinpad_six |
|---|---|---|---|
| `dreamerv3` | **383 / 380 / 380**, crosses 0.11–0.19M on 3/3 | 296 / 0 / 321, crosses 2/3 | 0 / 0 / 0 |
| `director` | 0 / 0 / 139, crosses 0/3 | 0 / 0 / 0 | — |
| `director mgr_expl_perc01` | 222 / 3 / 104, crosses 1/3 (0.78M) | — | 0 / 0 / 0 |
| `som_lip` | — | 1 / 0 / 15 | — |
| `som_lip mgr_expl_perc01` | 302 / 57 / 108, crosses 3/3 but at 0.64–1.09M | 0 / 0 / 0 | 0 / 0 / 0 |

Flat DreamerV3 is the only arm that solves pinpad_four reliably -- three seeds
within 3 points of each other, all crossing before 0.19M. The exploration floor
is what lets the hierarchy reach it at all (`som_lip mgr_expl_perc01` crosses on
all three seeds, `som_lip` alone on none), but it crosses 3-6x later and lands
at a third of the score. Pinpad_five separates the same way: flat gets 2 of 3
seeds, every HRL arm gets nothing. **Pin Pad Six remains 0.0 for every arm**,
which is why it should not be read as evidence about the hierarchy.

*Correction to the 2026-09-10 entry, which said 9 cells were complete: the
count was 20. The check compared the last SCORE step against the target, and a
pinpad episode is 2000 steps, so the final partial episode goes unscored and
the last score lands ~11k steps short -- just under the 0.99 threshold. Cell
completion is measured from `metrics.jsonl`, which is what `bench_coverage.py`
has always used; only the ad-hoc summary was wrong.*

### director_og beats flat DreamerV3 on hopper (2026-09-10)

First time in this benchmark that a hierarchical arm has beaten the flat agent
on any task. One seed, so read it as a signal and not a result.

| task | flat `dreamerv3` (3 seeds) | best other HRL arm | `director_og` 6m | `director_og` **size50m** |
|---|---|---|---|---|
| hopper_hop | 334 / 278 / 343 | 117 (`+perc01`) | 164 @2.9M, 81 @2.4M | **451** @3.7M |
| cheetah_run | 907 / 897 / 900 | 480 (`+perc01`) | **524** done, 545 @2.8M | 662 @3.0M |
| cartpole | 858 / 873 / 874 | 726 (`+perc01`) | 417 @0.5M (early) | — |
| pinpad four/five/six | 381 / 296 / 0 | 302 / 128 / 0 | 27 / 3 / **0.0 done** | — / 3 / 0.0 |

Late-20% windows. The size50m hopper number is the one that matters: 451
against 318 for flat at the same task, where every earlier HRL arm scored 0.0
or double digits. Cheetah moves the same way and stays behind flat (662 vs
901), and pinpad does not move at all -- `director_og` finished pinpad_six at
4M steps with a late window of exactly 0.0, the same as everything else.

Not put in the paper yet: one seed on the arm that carries the claim. The other
two size50m seeds are queued; revisit when they land.

**Newly complete cells** (all 3 seeds at target): `dreamerv3`,
`director mgr_expl_perc01` and `som_lip mgr_expl_perc01` on all three DMC
tasks. The two `perc01` arms are indistinguishable from each other on cartpole
(713/661/726 against 713/719/702) and both trail flat everywhere.

### Standings at 2026-09-09 07:00 (73 of 107 at target, 76%)

Pinpad read with the sustained-50 crossing plus a late-20% window, never the
final last-15.

**Pin Pad Six is unsolved by everything.** Flat DreamerV3, Director and SOM/LiP
all score 0.0 on all three seeds, at `size6m` and at `size50m`, and
`director_og` is still 0.0 at 2.6–3.0M steps. No arm has ever crossed 50 there.
It is not a discriminating task at this budget and should not be read as
evidence about the hierarchy.

**Flat DreamerV3 wins every completed cell, including the sparse ones.**

| task | dreamerv3 | director | director+expl0.1 | som_lip+expl0.1 |
|---|---|---|---|---|
| cartpole | 869 | 528/703/642 | 704/565 | 745/691 |
| cheetah | **910** (910/908/911) | 339/202/406 | 420/484/103 | 382/62/415 |
| hopper_hop | 319 | 0.0/0.0 | 65/65/28 | 74/145/14 |
| pinpad_four (late-20%) | **381** (3/3 cross by 0.19M) | 0/0/110 | 222/3 | 302/57 |
| pinpad_five (late-20%) | 296/0/321 (2/3) | 0/0/0 | 128/0/94 | 0/0/0 |
| pinpad_six | 0.0 | 0.0 | 0.0 | 0.0 |

Cheetah is the cleanest read: flat is at 910 on all three seeds while no HRL arm
exceeds 484. On pinpad_four flat crosses 50 by 0.11–0.19M on every seed; the
best HRL arm crosses at 0.64M on one seed and never on the other.

**`director_og` is the first HRL arm to move the DMC numbers**, and it is early
(1–2 seeds per cell, 4M-step runs at ratio 64, so far less gradient work than
the 1.1M/ratio-256 arms):

- cheetah: 442 at 2.95M (s0), 482 at 1.11M (s1), and **657 at 2.64M at
  `size50m`** — the best cheetah any hierarchical arm has produced here, against
  339/202/406 for plain `director` at the same size.
- hopper_hop: 178 at 1.48M and 95 at 0.95M, against 0.0 for plain `director` on
  both finished seeds. Every HRL arm before this scored 0 on hopper.
- pinpad: no effect. 0.0 on four and six, 10.2 late-window on five.

Step-matched rather than compute-matched this is already ahead: at 1.11M env
steps `director_og` s1 reads 482 on cheetah having used a quarter of the
replayed samples of the ratio-256 arms. Hold the conclusion until three seeds
land, but the DMC direction is the opposite of everything before it.

### e919–e954: TF Director's own hyperparameters on our networks (2026-09-08)

`director` + `director_og`, 6 tasks x 3 seeds at `size6m` (arrays `4709678`
a100 12 / `4709679` v100 4 / `4709680` p100 2) and the same matrix at `size50m`
(array `4709681`, 18). Networks are held fixed inside each set — the point is
to vary the hyperparameters, not the model.

**These replace e865–e900, which are void.** Those ran with the worker entropy
controller as a single shared SCALAR multiplier; Director keeps one per action
dimension (TF `agent.py:297-300`). A scalar holds only the MEAN normalized
entropy at 0.5, so a saturated dimension offset by a high-entropy one leaves it
still — and e865 logged `wkr_actent_std` 1.44–1.67 around a mean of 0.55, so
the dimensions were nowhere near uniform and the two controllers were not the
same experiment. Fixed 2026-09-08 (one adapter per action head, shaped by
`space.shape`), covered by `embodied/tests/test_worker_actent_parity.py`
(10 assertions, including the TF config file itself), and the eight started
runs were deleted rather than kept — about 1.7M env steps discarded.

Note the shape rule differs from Director's line for a reason: TF writes
`shape[:-1] if discrete` because its onehot spaces carry the class axis inside
`shape`, while ours keep classes in a separate field. Stripping an axis here
would collapse a multi-dimensional discrete head to a scalar — the same bug
again, in a different place.

Transcribed from `code/director/embodied/agents/director/configs.yaml`:

| Director | ours in this block |
|---|---|
| `actent {mult, target 0.5, min 1e-5, max 1e2, vel 0.1}`, `actent_norm/perdim True` | `manager_actent_adapt: True` + the matching `manager_actent_*` |
| `retnorm {std, decay 0.999, max 1e2}` | `retnorm`/`mgr_retnorm`/`mgr_expl_retnorm` `{meanstd, rate 0.001, limit 1e-2}` |
| `advnorm {mean_std, decay 0.99, max 1e8}` | `advnorm {meanstd, rate 0.01, limit 1e-8}` |
| `slow_target True, _update 100, _fraction 1.0, adv_slow_critic True` | `slowvalue {rate 1.0, every 100}`, `manager_slowtar True`, `imag_loss/repl_loss.slowtar True`, `slowreg 0.0` |
| `*_opt {lr 1e-4, wd 1e-2 kernel}` | `opt`/`goal_opt`/`ac_opt` lr 1e-4, wd 1e-2 |
| `discount 0.99` | `horizon: 100` (our other arms use 333) |

Two mappings are not one-to-one: Director's `max` floors the divisor at `1/max`
(so `max: 1e2` is our `limit: 1e-2`), and their `decay` is our `rate = 1 -
decay`. Their `std` divides without subtracting the mean while our `meanstd`
returns both, but the offset is discarded on every advantage path in
`hrl/losses.py`, so the two are equivalent here.

**Two differences remain and cannot be closed by config** (worker entropy was
the third until 2026-09-08; `worker_actent_adapt` now runs the same normalized
per-dimension controller at target 0.5 on the worker, which matters here
because switching `retnorm` to `meanstd` rescales the worker's advantage and
the fixed 3e-4 was calibrated against `perc`):

- **Optimizer family.** Director is Adam (`eps 1e-6`, global-norm clip 100);
  ours is LaProp (`eps 1e-20`, AGC 0.3). `lr` and `wd` are matched; `eps` and
  the clipping rule are not comparable across the two.
- **Network shapes**, held at `size6m` deliberately.

**What it tests.** Every HRL arm so far has trailed flat DreamerV3 on every
task, with the manager collapsed to ~1.5 of 16.64 nats. This is the arm that
gives the manager back everything Director gave it — the entropy controller,
per-stream std normalization, advantage normalization, and a hard periodic
target network — while holding size and the goal AE fixed. -> If it closes the
gap to flat, the deficit was our DreamerV3-flavoured actor-critic settings, not
the hierarchy. -> If it does not, the hierarchy itself is the problem at this
scale, and `director_og` rules out the most obvious confound.

### e829–e864: exploration floor 0.02, set from measurement (2026-09-07)

`director` and `som_lip` with `mgr_expl_perc002`, 6 tasks x 3 seeds, arrays
`4707513` (a100, 24) / `4707514` (v100, 8) / `4707517` (p100, 4). Third point on
the floor axis, against the unmodified arm (1.0) and the 0.1 arm.

**The value comes from `mgr/range_expl`, not from arithmetic.** Across 39 runs
past 200k steps the exploration return's unclamped 5–95 range is:

| arm | n | min | p25 | median | p75 | max |
|---|---|---|---|---|---|---|
| baseline (floor 1.0) | 24 | 0.034 | 0.096 | **0.167** | 0.216 | 0.481 |
| floor 0.1 | 15 | 0.056 | 0.082 | **0.115** | 0.164 | 0.506 |

Sparse tasks (pinpad/hopper) sit lower than dense ones: median 0.090 against
0.137 in the 0.1 arm. **At floor 0.1, four of fifteen cells were still clamped**
— both `pinpad_four` runs, `dmc_hopper_hop`, and one cheetah, with ranges
0.056–0.076. Those are exactly the tasks where lowering the floor produced the
largest gains, so the remaining headroom sits where it matters.

0.02 is ~40% below the lowest range ever observed (0.034), so nothing clamps at
launch, while still guarding a genuine collapse toward zero. Lower would sit
inside the noise floor of a stream whose per-step reward is ~5e-3.

**Correction to the 2026-09-06 entry**, which said the 0.1 arm was "still
clamped": that came from four early runs where the range estimate had not
settled. With the full set it is 4 of 15, not all — 0.1 landed near the median
of the distribution and fixed most cells. The earlier estimate of 0.15–0.5,
derived from the per-state reward spread, was about 2x too high; the lambda-
return damps that spread more than assumed. This is why the metric was added.

**Also on 2026-09-07:** the baseline (non-exploration) `director`/`som_lip`
runs still early or unstarted were dropped, keeping the seven already past 900k
so the control retains its seed coverage. `bench_droplist.txt` stops the
watchdog resurrecting them.

### Standings at 2026-09-07 08:30 (38 of 90 finished, 63 with scores)

Mean last-15 over the seeds started; (n seeds, lowest step reached).

| task | dreamerv3 | director | som_lip | director+expl | som_lip+expl |
|---|---|---|---|---|---|
| `dmc_cartpole_swingup` | **865.6** (3) | 624.2 (3) | 691.8 (3) | 704.0 (1) | 744.5 (1) |
| `dmc_cheetah_run` | **909.2** (2) | 280.8 (3) | 373.9 (3) | 481.3 (2) | 232.0 (2) |
| `dmc_hopper_hop` | **278.7** (2) | 0.3 (2) | 48.7 (2) | 88.6 (2) | 142.2 (1) |
| `pinpad_four` | **382.0** (3) | 23.6 (3) | 128.0 (3) | 326.0 (1) | 250.0 (1) |
| `pinpad_five` | **99.1** (3) | 0.0 (3) | 6.7 (3) | — | 0.0 (1) |
| `pinpad_six` | 0.0 (2) | 0.0 (2) | 0.0 (2) | 0.0 (2) | 0.0 (2) |

**The exploration floor now helps across tasks, not just one.** Comparing each
HRL arm against its `+expl` pair: director gains on pinpad_four (23.6 -> 326.0),
cheetah (280.8 -> 481.3) and hopper (0.3 -> 88.6); som_lip gains on hopper
(48.7 -> 142.2) and pinpad_four (128.0 -> 250.0). Five of six comparable cells
improve. The single regression, som_lip+expl on cheetah (232.0 against 373.9),
is two partial runs at ~870k steps. This is now repeated evidence rather than
one striking cell, and it is the strongest result in the batch.

**Flat DreamerV3 still leads every task.** The gap narrows a lot with the
exploration fix but does not close. Since the manager is known to be collapsed
onto ~1.5 of 16.64 nats under the fixed `actent`, the honest reading is that
this batch does not yet test "hierarchy vs flat" -- it tests one particular
degenerate manager against flat.

**`pinpad_six` is unsolved by everything**, two seeds per arm, all at ~1M steps,
all exactly 0.0. Whatever the six-pad sequence needs, none of these agents has
it, and that includes the flat agent that solves pinpad_four at 382.

### Packing runs onto one GPU: measured and rejected (2026-09-05)

A run uses 2.4 GB of an 80 GB A100, which looks like 97% waste. It is not.
Four runs packed onto one A100 reach **21.6 aggregate env-fps against 24.2 for
a single run** — 0.89x, slightly *slower* in total, with each run crawling at
5.4 fps. Memory was never the constraint; the card is already compute-saturated
by one run, and `nvidia-smi`'s `compute_avg` of 0.97 meant what it said.
SLURM also cannot subdivide a GPU here (`GresTypes = gpu,mic`, no MPS or shard
type), so packing inside one job was the only route and it does not pay.

`sbatch/run_benchmark_packed.sbatch` is kept with the measurement in its header
in case a smaller model or shorter imagination horizon changes the arithmetic.
**One run per GPU stands.**

A 1.26x reading taken at ~1000 steps was warmup, not signal — the runs had not
finished filling replay or settled after JIT. Do not trust a throughput number
from the first minutes of a run.

---

## 3. Dead ends (don't retry)

- `mask_sparsity_mode` **`sample`** / **`reinforce`**; fixed-weight sparsity→0 (F1).
- `mask_topk` hard budgets — strangle the policy at every K (e2/e4/e6, ≤100).
- `goal_duration_reg ≥ 0.1` — magnitude domination collapse (§7).
- One-sided priced costs as sparsity/length levers: `goal_edit_cost` any magnitude
  (e70–e77), `goal_edit_cost_ach`/`prob_ach` (e78/e81), switch-cost-only (rails K to max).
- `variable_goal_block_rew` without a duration prior (e62: 216, duration drifts 2.5).
- Duration-entropy bonus or min-hold floor as no-prior collapse fixes (e63/e64: ≤181).
- `mgr_reward_agg=sum` as a sparse-task rescue (e181 dead) or general improvement (e66).
- Combined-recipe sparse-task rescues that keep masks on: τ_d=8 (e182/e184), 10× mgr_expl
  (e183) — all dead at 0.6M while comparators learned.
- Entropy-only masking at BIG scale (e145: railed 0.72–0.80 + goal-KL divergence).
- `hrl_auto` fully-adaptive targets as a transfer fix (e126–e138: interior but dead).

---



---

## 4. Config flags & metrics reference

All flags default to DreamerV3/pre-HRL behavior.

- **Masking:** `use_masked_goals`, `mask_sparsity_mode {prob,sample,reinforce,none,entropy,prob_entropy}`,
  `mask_sparsity_target/_max/_fixed_weight`, `mask_topk`, `mask_actent_*` (entropy
  anti-collapse), `mask_kl_enable` + `mask_kl_*` (KL-to-sparse-prior, off by default),
  `mask_perblock_credit`, `perblock_edit_cost`, `mask_sparsemax`.
- **Durations:** `variable_goal_length`, `goal_duration_{min,max,target,reg,fixed}`,
  `goal_duration_adapt(_max)`, `goal_duration_lagrange(_impl,_min,_max,_vel,_init,_tol)`
  (own loss key `goal_duration_prior`; mutually exclusive with adapt),
  `variable_goal_block_rew`, `goal_duration_relabel_truncated` (default `True`;
  hindsight-relabels a block-pooled hold's duration class when `imag_length` cuts
  it short — see §7), `goal_switch_cost`, `goal_edit_cost(_ach)`,
  `manager_actent_duration_target`.
- **Struct:** `goal_struct_weight`, `goal_struct_target {deter,feat}`,
  `goal_struct_loss {mse,margin}`,
  `goal_struct_adapt(_init,_max,_min,_target,_vel,_one_sided)` — `_target` is a
  `goal/struct_loss` setpoint (default 0.005 as of 2026-07-14, was 0.01 before),
  dual-ascent by default: grows while loss is above target, shrinks while
  below. `_one_sided` (default `False`) drops the shrink branch — scale still
  grows on violation but holds rather than relaxing once cleared. See §7 for
  the three-revision history (a corr-based 0.97 target was tried and reverted
  the same day after e171/e175 showed BIG-scale runs never reach it; one-sided
  was tried and reverted back to dual-sided the same day).
- **Worker:** `worker_timed_goals` (countdown conditioning, 07-13).
- **Manager misc:** `mgr_cond_goalcode`, `mgr_cond_achieve`, `mgr_reward_agg {mean,sum}`,
  `mgr_expl_weight`.
- **Implicit sparsity:** `impl_sparsity_mode {none,reinforce}` + `impl_sparsity_target(_init,_vel,_one_sided,_min,_max)`
  (F18: catastrophic in every cell tested — leave `none`). **`goal_soft_reuse_adapt` +
  `goal_struct_adapt` are now `True` by default (2026-07-22)**, target 0.5 / 0.01
  respectively, ratcheted at the BIG-scale rate (`goal_soft_reuse_target_vel: 3.9e-6`) —
  the e286/e290 recipe (§2), currently the best-performing cell in the project (both
  above their Director baseline late in training). Override to `False`/old targets for a
  clean baseline; override `goal_soft_reuse_target_vel` to `1.0e-6` at small scale. See
  `dreamerv3/configs.yaml` `defaults.agent` for the exact shipped values. `goal_delta_mode` +
  `goal_delta_clip` (07-16, F18 follow-up, mutually exclusive with
  `use_masked_goals`): differentiable reuse via additive sigmoid-vote combination
  with the previous goal code, see §7. Carry field `skill_probs` (delta mode
  only) does double duty: it's the soft pre-sample distribution the NEXT
  decision's votes get added to (so stickiness scales with how confidently a
  block was last chosen, not a flat 1.0), and it also feeds `mgr_cond_goalcode`'s
  next-step conditioning instead of the collapsed one-hot. `goal_reuse_adapt`
  (recommended) / `goal_reuse_weight` (fixed ablation) (07-16, targets the
  DECODED goal directly rather than code identity, see §7): own loss key
  `goal_reuse`, metrics `goal/reuse_sim_mean` + `goal/reuse_adapt_scale_mean`
  (adapt mode); compatible with any goal-generation mechanism (plain, masked,
  joint, delta). Gradient reaches `manager_pol` (via the code's
  straight-through gradient) but NOT `goal_dec`'s own weights — blocked via
  `_decode_goal_no_decoder_grad` (`.values`/`.write()`-based parameter
  freeze, verified in isolation, `test_freeze_grad.py`). `goal_reuse_target`
  (adapt mode, default 0.9) is the similarity setpoint a dual-ascent Lagrange
  multiplier holds, `inverse=True` sense (push up when below target).
  `goal_reuse_target_init`/`_vel` (07-16) ratchet the target itself (`agent.Ratchet`,
  same mechanism as `impl_sparsity_target_init/_vel`) from `_init` up to
  `goal_reuse_target` over training instead of imposing the final target from step 0;
  default `_init == goal_reuse_target` (no-op). Mutually exclusive with
  `goal_reuse_weight` (raises if both set). Forces `mgr_cond_decgoal` on (also
  un-gated from `use_masked_goals` this session — was over-restricted the same
  way `mgr_cond_goalcode` was before the delta-mode fix).
- **Template env knobs** (`run_v3_prior_vargoal_{small,big_a100,short_a100}.sbatch`):
  `RECIPE={vark_masked,mask_fixedk,plain_vark}`, `DUR_TARGET`, `DUR_MODE={fixed,lagrangian}`,
  `MASK_MODE`, `STRUCT_W`, `STRUCT_ADAPT`, `WORKER_TIMED_GOALS`, `MGR_REWARD_AGG`,
  `MGR_EXPL_W`, `MGR_FREQ`, `SEED`, `RUN_STEPS`, `RUN_DIR` (fixed = resumable),
  `GOAL_DELTA_MODE`, `GOAL_DELTA_CLIP`, `GOAL_REUSE_WEIGHT`, `GOAL_REUSE_ADAPT`,
  `GOAL_REUSE_TARGET(_INIT,_VEL)`, `VARIABLE_GOAL_BLOCK_REW` (big_a100 only so far,
  2026-07-23), `GOAL_DURATION_RELABEL_TRUNCATED` (default `True`, big_a100 only),
  `IMAG_LENGTH` (big_a100 only; was hardcoded 16, now overridable — watch for OOM
  above 16 at BIG scale, untested).
- **Key metrics:** `goal/mask_frac_mean`, `goal/mask_prob_mean`, `goal/struct_corr`,
  `goal/rec_mean`, `goal/mgr_duration_mean/std`, `goal/mgr_switch_rate`, `wkr_goal_rew`,
  `wkr_ent/action`, `mgr_extr_rew(_block)`, `mgr_extr_adv`, `epstats/reward_rate`,
  `mgr_duration_lagrange_scale_mean`, `goal/mask_actent_scale_mean`,
  `goal/struct_adapt_scale` (pilot), plus §1's derived blk/step.

### Infra gotcha: WORK is set by the login profile (2026-08-15)

The watchdog was moved between partitions and, on its first pass in the new
job, **resubmitted all 32 finished runs at once**. Cause: the cluster's login
profile exports `WORK=/work`, the sbatch wrapper is `#!/bin/bash -l`, and the
script's `WORK="${WORK:-/work/DoyaU/vasilache/work}"` therefore kept `/work`.
Every glob became `/work/e510_*` instead of
`/work/DoyaU/vasilache/work/e510_*`, every probe returned "no run directory",
and "no run directory" reads as "the run died".

Caught within a minute; the 32 jobs were cancelled before any started, so no
run directory was touched and no data was lost. Two fixes:

1. The variable is now `WD_RUNS_DIR`. This is the **second** collision of the
   batch after `GROUPS` (bash builtin) silently emptied the launcher's loops.
   Generic environment names are not safe in scripts that run under a login
   shell on this cluster.
2. A pass now **aborts without acting** if fewer than half the experiments have
   a run directory under the configured root. A missing mount, a wrong root or
   an unreadable filesystem all look exactly like "every run died", and the
   difference is the scale — no plausible failure kills 32 runs between two
   30-minute passes. Verified by re-running under the exact login-shell
   conditions that broke it: `done=32 resubmitted=0`.

The deadline was also extended to 2026-08-17T06:00 in the same restart: the
original 08-16T12:00 predates the last eight runs' finish, and a late failure
there would have cost a cell its fourth seed for want of a resume that needs
minutes, not a full run.

### Infra gotcha: the score collector averaged unfinished runs (2026-08-13)

`collect_scores.py --at-step N` took, per run, the last 15 episodes recorded at
or before N. For a run that had reached 700k of a 4M target that silently
returns its 700k score and lets it into the cell mean as a finished seed. Read
two hours into round 3 it produced hopper `som_line` = **573.7 ± 436** from two
finished seeds at ~810 and one that had barely started, and every arm's mean
was depressed the same way.

Fixed with `--min-frac` (default 0.99): runs short of that fraction of
`--at-step` are dropped and **listed** rather than averaged in, so the exclusion
is visible in the output instead of silent. Same class of error as the watchdog
one the day before — **an automated read has to check that a run reached the
step it is being read at, not just that a number exists there.**

### Infra gotcha: a run does not stop on `run.steps` exactly (2026-08-12)

The driver advances in chunks and checks the step counter between them, so a
run ends a few thousand steps *short* of its target, not on it. Round 1, all
targeting 4M, finished between **3,995,992 and 3,998,592**; the e502–e509
baselines did the same.

This bit `sbatch/watchdog_e510_e557.sh`, whose "is it done" test was
`step >= 0.999 * RUN_STEPS` = 3,996,000. e542 ended at 3,995,992 — **eight
steps under** — so the watchdog correctly followed its rule and resubmitted a
finished run to collect them, taking a GPU slot to do it. Caught at the next
check-in, the job cancelled, and `DONE_FRAC` lowered to **0.995**, which clears
the whole observed spread while staying far above any genuinely partial run
(one round is 27h, so nothing lands accidentally within 0.5% of target).

Worth stating as a general lesson for anything that automates on a step count:
**compare against what runs actually reach, not against what they were asked
for.**

### Run-cost / logging flags (added 2026-08-09)

None of these change what training computes; they only add or remove bookkeeping, so runs
that differ only in these values stay comparable.

| Flag | Default | Effect |
|---|---|---|
| `run.save_every_steps` | `500000` | Permanent checkpoint every N env steps under `logdir/ckpt_milestones/<step>/` (agent params + step, no replay). Never pruned; copied to the bucket by the archiver. `0` disables. |
| `run.log_video` | `True` | Stack worker 0's frames into an episode video for the logger. `False` in the A100 launch script. |
| `agent.goal_struct_diag` | `False` | `goal/struct_corr*` diagnostics: an O((batch_size·batch_length)²) similarity matrix **per train step** (64 per env step at train_ratio 64). Enters no loss. |
| sbatch `PREALLOC` | `True` | `--jax.prealloc`: take the GPU allocation once instead of growing it. |
| sbatch `LOG_OUTPUTS` | `jsonl,wandb` | `scope` dropped — it wrote ~400MB of episode video per run that nothing reads. |

Resuming from a milestone for analysis:
`--run.from_checkpoint <run>/logdir/ckpt_milestones/000000500000`.

### Where the 4M-step wall time actually goes (measured 2026-08-09)

A 4M-step BIG run takes **~26–27 h** on one A100 (40–42 env fps). Timer shares
are now logged as scalars (`timer/<section>/frac` in `metrics.jsonl`), and they
say the budget is not recoverable from bookkeeping:

| Section | Share of wall time |
|---|---|
| waiting on the jitted train step (`jaxagent_policy` + `jaxagent_train`) | ~0.85–0.90 |
| replay sampling (`replay_sample`) | 0.007 |
| episode logging (`logfn`) | 0.001 |
| logger writes, nvsmi, psutil, checkpointing | ~0.000 |

GPU compute utilisation is 0.90. Everything the run does outside the train step
adds up to under 1.5%, so the four run-cost defaults above are worth **~2%
together** (42.15 vs 41.29 env fps, A/B on one node) --- real, but not a route
to 24 h. Two further things were measured and rejected:

- **One process per env** (`run.debug False`): *slower*, 36.4 vs 40.0 fps,
  GPU 0.79 vs 0.90 --- piping 64x64 observations costs more than stepping DMC
  inline.
- **XLA command buffers / latency-hiding scheduler**
  (`--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUDNN,CUSTOM_CALL`,
  `--xla_gpu_graph_min_graph_size=1`): 40.2 vs 40.0 fps, i.e. nothing.

Getting under 24 h therefore requires changing something that *is* a parameter
(train_ratio, batch, imag_length, or the step budget), or splitting one run
across 2 GPUs --- which does not help throughput here, since the 8-GPU quota
already runs all 8 seeds concurrently.

- 11-25 surprise array C (4831342, h0632-h0661) done: done cap 8 + surprise = 58% of max vs 58% for done cap 8; no task significant (p >= 0.32). Not worse, so US-SOM array D (4831343) keeps surprise. Plot: collapse_figs/misc/goalsur_matched.png.
- 11-25 h0708-h0737 (array 4837421, params sbatch/goalhold_b20_params.txt): V + US-SOM + hold worker done cap 8, NO surprise, 6 tasks x 5 seeds, 4 envs, proprio off. Pairs with D (h0662-h0691, same + surprise) to isolate surprise under US-SOM. Shares the 8 A100 slots with D.
- 11-25 h0708-h0737 (4837421) CANCELLED before any task started (user: only US-SOM + surprise finishes). Numbers void.
- 11-25 h0738-h0767 (array 4837438, sbatch/goalhold_b21_params.txt): V + HiTS timed subgoals (block goal_hits): manager picks goal + duration 1..8, worker sees countdown, worker paid ONLY at the deadline (1 if cos >= 0.8 x running ceiling, else 0), deadline terminal for the worker critic; real switches on replay; no surprise, no US-SOM. Hypothesis: timing control closes the gap to DreamerV3 on cheetah / pin pad four. Compare vs done cap 8 (h0602-h0631) and V. Decision rule (user): if D (US-SOM + surprise) beats done cap 8 + surprise at p<0.05, rerun HiTS on V + US-SOM; else keep V + HiTS. CPU smoke: durations 1-8 (mean 4.2), deadline hit 12-30% early.
- 11-25 HiTS h0738-h0767 STOPPED (8 ran to 2.1-3.8M, 22 never started; archived): far below V on every task (pin pad four 64 vs 344, cartpole 417 vs 798, cheetah 223 vs 608, hopper 1). Cause: the 0/1 deadline reward is too sparse. Deadline hit rate in imagination 1-45%, on real replayed holds ~1% (cartpole 0.8%, hopper 5% imag): the worker never learns to reach goals, so the manager has no control. HiTS itself relies on hindsight relabeling for this. Next: graded deadline reward or relabeling.
- 11-25 h0768-h0797 (array 4839777, sbatch/goalhold_b22_params.txt, afterany D 4831343): HiTS with GRADED deadline reward (goal_hits goal_hits_cos: cos_max paid only at the deadline, terminal there). Base decided when D finishes: if D (US-SOM + surprise) beats done cap 8 + surprise at p<0.05, insert `goal_som_line goal_even` after wkr_v3 in the params file before tasks start; else V. Watcher wakes at 0.5M/1M/2M of the most advanced run to stop it early if broken.
  - **Stopped 11-27 at 1M (2 runs, archived):** HiTS-cos also fails. Pin pad four 40-110 at 1M vs done cap 8 271-347 already at 0.5M; pin pad five ~0. Worker reaches the goal on time in 14-18% of imagined holds and 0-1% on replay (cos at deadline 0.41-0.44 imag, 0.06-0.09 replay, tau ~0.67). Reward only at the deadline is too sparse for the worker even when graded. Queue moves on to mgr_h800 (4841664) then DV3 matched (4841620).
- 11-26 h0798-h0812 (array 4841595, sbatch/goalhold_b23_params.txt): done cap 8 + US-SOM WITHOUT surprise, DMC only (cartpole, cheetah, hopper) x 5 seeds. Separates US-SOM from surprise: at D's halfway US-SOM+surprise led done cap 8+surprise on cheetah (705 vs 639, p=0.05), hopper (432 vs 321), cartpole (819 vs 779). HiTS-cos (4839777) now waits for this array too; its base is decided from this array vs done cap 8 (h0602-h0631).
  - **Result 11-27 (3.5-4.0M, n=5):** US-SOM no surprise vs done cap 8: cartpole 819 vs 801 (p=0.54), cheetah 703 vs 653 (p=0.04), hopper 299 vs 277 (p=0.68); pooled DMC +2.9 pts of max, p=0.15. With surprise the gain is larger (pooled DMC +7.1 pts, p=0.002; all 6 tasks +4.6, p=0.32). Not clearly better alone -> per the rule HiTS-cos (4839777) runs on V, released unchanged. mgr_h800 (4841664) was started early to fill idle slots, now throttled to 4.
- 11-28 h0873-h0897 (array 4843363, sbatch/goalhold_b26_params.txt): settle the simplest best model. (a) done cap 8 + US-SOM without surprise on pin pad four/five/six x 5 seeds (h0873-h0887), the missing half of the no-surprise arm; (b) 5 extra hopper seeds (5-9) each for US-SOM with and without surprise (h0888-h0897), since the only surprise gain is hopper 399 vs 299, p=0.056 at n=5. Expected: if no-surprise US-SOM matches on pin pads and the hopper gap shrinks at n=10, the simplest best model is done cap 8 + US-SOM. DV3 matched (4841620) now waits for this array and mgr_h800.
  - **Result 11-29 (3.5-4.0M; hopper n=10, others n=5):** surprise adds nothing on top of done cap 8 + US-SOM. With vs without: four 352/346, five 303/290, six 50/96, cartpole 831/819, cheetah 721/703, hopper 359/323 (n=10). Pooled over 6 tasks -0.7 pts of max, p=0.97 (stratified permutation); AUC 0-4M +0.2 pts, p=0.92; sustained-50%/80% crossings mixed (surprise faster on hopper/six, slower on four/five). The earlier hopper gap (399 vs 299) shrank to 359 vs 323 at n=10. **Simplest best recipe = done cap 8 + US-SOM, no surprise.** Shaped batch 4843521 released unchanged on it.
- 11-28 h0898-h0927 (array 4843521, released 11-29, sbatch/goalhold_b27_params.txt): timed goals with potential-shaped worker reward (config goal_timed_shaped: manager picks goal + duration 1..8, countdown to worker, no done-at-reach; worker r_t = cos(g,s_t) - cos(g,s_t-1), zero bootstrap at the deadline, so each hold pays the match at its end = HiTS objective, but dense). Six tasks x 5 seeds on the base recipe. Params currently US-SOM without surprise; edit before release if surprise or mgr_h800 wins (h0873-h0897, 4841664). Hypothesis: keeps done cap 8's dense signal but makes the worker predictable in time; expected >= done cap 8 + US-SOM. DV3 matched (4841620) waits for it.
  - **Stopped 11-30 at ~1M (8 runs h0898-h0905 archived; h0906-h0927 never started):** potential-shaped timed goals fail like HiTS-cos. At matched steps vs done cap 8 + US-SOM: pin pad four 18/99 vs 321-357, five 0 vs 0-300, cartpole 304 vs 627-735, cheetah 212 vs 487-525, hopper 11 vs 15-175; every task below the base's worst seed. Worker goal reward ~0.05/step vs ~0.3 for the base, advantage magnitude 0.03 vs 0.2 early: the per-step difference signal is too weak/noisy for the worker. Without done-at-reach the worker learns far slower. DV3 matched control (4841620) started on the freed GPUs.
- 11-26 h0813-h0842 (array 4841620, sbatch/goalhold_b24_params.txt, after D, 4841595, HiTS-cos): DreamerV3 control matched to our HRL runs: lr 1e-4 (opt + ac_opt) and horizon 100 (block dv3_lrh); weight decay stays 0. Full 6 tasks x 5 seeds. Question: is our faster early rise vs DreamerV3 (e123x, lr 4e-5, horizon 333) due to the hierarchy or to lr/horizon?
  - **Interim 11-30 (27/30 done; cartpole/cheetah/hopper n=4):** matched lr/horizon makes DV3 much stronger on DMC, so the answer is partly lr/horizon. vs done cap 8 + US-SOM (no surprise): four 379 vs 346 (p=0.01), five 244 vs 290 (0.89), six 0 vs 96 (0.17), cartpole 860 vs 819 (0.03), cheetah 877 vs 703 (0.01), hopper 322 vs 323 (0.98); mean % of max 61 vs 64. Figure: compare_paper.py only og dv3m usn -> collapse_figs/misc/paper_vs_ours_only_og_dv3m_usn.png. Redo at n=5 when the last 3 finish. Held h0450-h0452 (4824792) cancelled and archived 11-30.
- 11-26 h0843-h0872 (array 4841664, sbatch/goalhold_b25_params.txt, after D/4841595/HiTS-cos; DV3 control 4841620 now waits for it): done cap 8 + manager horizon 800 (block mgr_h800, agent.manager_horizon): the manager's per-step continuation is rescaled to gamma_m = 1-1/800, so an 8-step hold is discounted 0.99 like one fixed-K Director decision; worker keeps horizon 100. Since the 11-14 SMDP fix the goal-hold manager only looked ~100 env steps ahead vs ~800 for V/OG. Compare vs done cap 8 (h0602-h0631).
  - **Result 11-28 (3.5-4.0M, n=5):** not better than done cap 8 on any task: four 353 vs 348 (p=0.48), five 295 vs 302 (0.36), six 1 vs 28, cartpole 760 vs 801 (0.10), cheetah 610 vs 653 (0.12), hopper 272 vs 277 (0.91). Recipe keeps the default manager horizon; mgr_h800 dropped.
- 11-30 h0928-h0937 (array 4848490, sbatch/goalhold_b28_params.txt, pin pad six only): **frozen real worker.** Start from h0875's 4M checkpoint (done cap 8 + US-SOM, the pin pad six seed that never scored; worker reaches ~83% of goals) with the manager replaced by a fresh seed-N init (tools/make_frozen_worker_ckpt.py via sbatch/run_make_frozen_worker_ckpt.sbatch, job 4848476; the in-run run.reset_regex path crashes in ninjax, smoke 4848466). Arm h0928-h0932 (`frozen_worker fwsrc_sN`): world model, goal AE and worker frozen from the first update, reward + continue heads still train (new agent.freeze_model_train_heads). Control h0933-h0937 (`fwsrc_sN` only): same start, nothing frozen. GPU smoke 4848480: frozen deltas exactly 0, reward head and manager update. Question: with a good, fixed worker, does a fresh manager find the six-pad sequence? Reference: the recipe solves 2/5 seeds (h0881 sustained-50 at 2.9M, h0887 at 1.6M; 3-4M means 197/251). -> arm >= 4/5 seeds solved: the manager can search; failures come from co-adaptation of worker/goal space/world model. -> arm ~2/5 or worse: the manager-level search (exploration/credit) is the bottleneck, so tests 2-4 (instruction, soft attention, goal memory) target the right place. Control vs arm separates "fresh manager on a trained base" from "frozen base".
  - **Result (12-01, all 10 done, archived):** frozen arm 0/5 seeds ever scored (h0928-h0932: max score 0 over 4M; worker still reaches 40-70% of goals, frozen deltas exactly 0). Control 3/5 solved: h0933 (s0) sustained-50 at 1.12M, last-500k mean 259; h0936 (s3) at 2.30M, 249; h0935 (s2) at 3.64M, 83; h0934/h0937 never. A fresh manager on the trained base, with everything still learning, beats the original recipe run (h0875 never scored). Reading: freezing the worker/goal space/world model *prevents* sequence discovery, so the fixed-worker idealisation fails; co-adaptation of the worker is needed, not harmful. Neither pre-registered branch fits cleanly: the manager alone cannot search on a fixed base, but restarting just the manager helps (3/5 vs the recipe's 2/5, same seeds' base).
- 11-30 h0938-h0967 (array 4848505, sbatch/goalhold_b29_params.txt, seed-major, pin pad six + cheetah x 5 seeds per arm, each on done cap 8 + US-SOM): manager-side tests. (a) `mgr_hist5` (h0938/39, +6 per seed): manager also sees its last 5 issued goal codes, stored in replay as mgr_hist so imagination starts from the real history. (b) `mgr_attn8` (h0940/41, ...): manager also emits soft weights over the 8 deter groups (softmax(2 z), z from a bounded-normal head, std 0.1-0.5); worker sees them, its reward and the reach test use a weighted cosine_max; 0.02 x normalized weight entropy charged per decision. (c) `mgr_instr8` (h0942/43, ...): manager also picks 1 of 8 instructions; worker sees it; classifier q(c | s_t, s_t+1, goal) on states only; worker bonus 0.1 x clip(log q + log 8, +-log 8); no task reward to the worker; fixed entropy bonus 3e-3 on the instruction head. CPU smokes (debug, pin pad six + cheetah, all three on) clean. Comparators: recipe pin pad six h0875/78/81/84/87 (2/5 solved, sustained-50 at 1.6M/2.9M) and cheetah h0799/0802/0805/0808/0811 (703 at 3.5-4M); DV3 matched cheetah 877. Expected: (a) little change on pin pad six (progress is visible in the state) unless the manager repeats goals; (b) more pin pad six solves if focusing on position helps; weights should leave uniform (attn_ent < 0.8); (c) instr/acc_real well above 0.125 and instr/swap_kl > 0 mean the channel carries meaning; cheetah gain toward 877 would mean the goal channel lacked intention. Branches: an arm that solves pin pad six >= 4/5 or cheetah >= 800 gets 10 seeds; an arm whose meaning checks stay at chance (acc ~0.125, attn_ent ~1, usage_ent ~0) collapsed and is reported as such.
  - **12-01 soft-mask pin pad cancelled:** h0940 (s0, done) and h0946 (s1) sat at ~1-3% goal reach and worker reward ~0.01 from 50k steps on, score 0; cheetah attn runs normal (h0941 714). Cancelled the queued pin pad attn tasks h0952/h0958/h0964 (4848505_14/20/26). Suspected cause: the reach test used the weighted match against the plain running ceiling. Replaced by h0968-h0972 (array 4849939, sbatch/goalhold_b30_params.txt, `mgr_attn8_rw`, commit 7bfef6f): same weights, but "reached" uses the plain match as in the recipe; weights shape only the worker reward. Expected: reach ~0.7-0.85 like the other arms; if reach still collapses, the manager points weights at parts the worker cannot control.
  - **12-02 fixed soft mask cancelled:** h0968 (s0) still fell to ~2% plain goal reach from 75k steps on (0.02 at 0.48M; recipe h0887 ~0.79), worker reward 0.05-0.3, attention concentrating on 1-2 groups (attn_max 0.74). So the old reach test was not the cause: the worker learns the weighted match and stops matching the rest. Cancelled the whole array 4849939 (h0969-h0972 never started); soft mask is dead on pin pad six, fine on cheetah (h0941 714, h0947 689, h0953 847). No relaunch; the GPUs go to h0973-h0997.
  - **12-01 instruction pin pad cancelled:** h0942 (s0, done) and h0948 (s1, 3.6M) score 0; goal reach fell from 0.73 to 0.1-0.3 by 600k while the instruction bonus stayed ~0.17/step, as large as the goal reward (classifier acc 0.25-0.34 vs 0.125 chance). Cancelled h0954 (running, 92k) and queued h0960/h0966 (4848505_16/22/28). Replaced by h0973-h0977 (array 4850045, sbatch/goalhold_b31_params.txt, `mgr_instr8_c02`): bonus coef 0.02 instead of 0.1. Expected: reach stays ~0.7-0.85; cheetah instruction runs (coef 0.1) unchanged.
  - **12-02 weak instruction result:** h0973-h0976 finished 4M at 0 on pin pad six (h0977 at 3.4M, 0), never a nonzero episode; reach stayed normal (0.77-0.86) but classifier accuracy only 0.14-0.21 (chance 0.125): one 8-way channel carries almost nothing. Recipe seeds h0878/81/84/87 first scored at 1.2-2.9M. Cheetah instruction (coef 0.1, last 500k): h0949 719, h0955 657, h0961 688, h0967 692 (recipe 703). Verdict: no help.
  - **12-02 two-row instruction:** h0998-h1002 (array 4851707, sbatch/goalhold_b33_params.txt, `mgr_instr8x2_c02`, commit 5814fca): two independent 8-way rows (6 bits, DIAYN-like), bonus summed over rows, coef 0.02. Pin pad six, 5 seeds. Expected: classifier acc per row well above 0.125 and at least one seed scoring; if acc stays near chance the channel idea is dead.
  - **12-03 two-row instruction result:** pin pad six 1/5: h0999 221 (last 500k; solved), h0998/h1000/h1001/h1002 0. Per-row classifier acc stayed 0.14-0.22 (chance 0.125), no better than one row. Reach normal (0.63-0.85). Verdict: the channel still carries almost nothing; widening it did not help. Recipe 2/5 (h0881 224, h0887 255; h0878/h0884 had only stray single episodes, 0 sustained), so 1/5 vs 2/5 is not distinguishable.
  - **12-03 abstain + time-spread novelty result (h0978-h0997, array 4850466):**
    - Abstain (`mgr_abstain`), pin pad six: h0978 0, h0982 0, h0986 0, h0990 231 (first score 2.1M), h0994 0 -> 1/5 (recipe 2/5: h0881 crossed sustained 50 at 2.95M, h0887 at 1.75M; abstain h0990 at 2.45M). Abstain fraction stayed low, 0.04-0.15 per row (chance at init 0.11).
    - Abstain, cheetah (last 500k): h0979 692, h0983 766, h0987 771, h0991 703, h0995 699 -> mean 726 (recipe 703).
    - +-4 novelty spread (`mgr_expl_win4`), pin pad six: h0980/84/88/92/96 all 0 -> 0/5.
    - +-4 spread, cheetah: h0981 709, h0985 674, h0989 746, h0993 773, h0997 711 -> mean 723.
    - Verdict: neither helps pin pad six exploration: abstain 1/5 and spread 0/5 vs recipe 2/5 (n=5, not distinguishable for abstain). CORRECTION 12-03: earlier lines here said 'recipe 4/5'; that counted first nonzero episode, not sustained solving. Recipe is 2/5 by sustained-50 and late-500k.
- 12-03 h1003-h1062 rare-reward replay oversampling (`replay_rew30`, commit 9e1a563): 30% of training sequences drawn uniformly from sequences containing a step with reward > 0, rest uniform (DreamSmooth 2311.01450 / TransDreamer 2202.09481 recipe; `embodied/core/selectors.py:RewardMix`). Motivation: unsolved recipe seeds h0878/h0884 completed the six-pad sequence 1-4 times and never repeated it; replay (5e6, never evicts, uniform, train_ratio 64) replays a late success only ~2-60 times. Dense-reward DMC flags almost every sequence, so it is ~uniform there.
  - h1003-h1032 (array 4852931, sbatch/goalhold_b34_params.txt): recipe + replay_rew30, full panel 6 tasks x 5 seeds, pin pad six first.
  - h1033-h1062 (array 4852932, sbatch/goalhold_b35_params.txt): matched flat DreamerV3 (`pubmatch dv3_lrh`, horizon 100, lr 1e-4) + replay_rew30, same order. Compare to recipe h0799-h0887 panel and DV3 matched h0813-h0842.
  - Expected: pin pad six solved > 2/5 (sustained-50 crossing earlier), pin pad four/five unchanged or earlier; DMC unchanged. Risk: overfitting the world model to a handful of rewarding sequences.
  - **12-03 reward-head probe (tools/reward_head_probe.py, acecd6e; /work/.../reward_head_probe/):** scripted correct six-pad walks fed through each checkpoint. Unsolved h0884 (final and 2M milestone, after its 1.56M success), h0878 and h0875 predict ~0 (max 0.14) at the completion step, 0/70 hits (>5); manager extrinsic critic also flat. Solved h0887 predicts 10 on 101/101 of its own completions, never on wrong-order walks ending on pad 6, but only on 6/70 exact scripted walks vs 67/68 when the walk starts on pad 3 like its own route: its reward model is route-specific, not the sequence rule. Confirms the replay hypothesis: a single success leaves no trace in the reward head or critic.
- 12-04 h1063-h1067 (array 4853948, sbatch/goalhold_b36_params.txt): recipe (done cap 8 + US-SOM, no replay_rew30) on pin pad six, 5 seeds from scratch to 6M steps (`steps6m`). Question: is our 2/5 at 4M a budget artefact? Director paper Sec. 3.1 / Fig. 5 shows pin pad curves to ~6M+ (5-seed mean) and says Director "discovers the correct sequence in all four environments". Report solved count + sustained-50 crossing at 4M and 6M. DV3 rew30 array 4852932 held (scontrol hold) to give these priority; h1033/h1034 keep running. Both are slightly above the recipe on cheetah (+20-23), within seed noise. All goal reach normal (0.7-0.9); no degenerate runs.
  - **12-05 6M result:** pin pad six solved 3/5 at 6M vs 1/5 of the same seeds at 4M. Mean 5.5-6M: h1063 0, h1064 0, h1065 245, h1066 148, h1067 254 (mean 129; published Director ends at ~43 at 5.8M). First score: h1065 0.94M, h1066 3.52M, h1067 3.73M; h1063/h1064 never scored. Verdict: part of the 4M miss is budget, the rest is discovery luck (2/5 seeds never find the sequence in 6M).
- **12-05 rare-reward replay result (h1003-h1032, array 4852931):** recipe + replay_rew30 vs recipe (late 3.5-4M, 5 seeds, permutation p): pin pad four 344 vs 346 (p=.94), five 274 vs 290 (p=.21), six 0 vs 96 (0/5 solved, and no seed ever scored once, vs 3/5 that scored in the recipe; p=.17), cartpole 795 vs 819 (p=.35), cheetah 719 vs 703 (p=.19), hopper 331 vs 299 (p=.64). Verdict: no help. On pin pad six oversampling cannot act before a first success, and no seed found one. On DMC the threshold (reward > 0) matches almost every step, so the block is a no-op there.
  - DV3 + rew30 (array 4852932): h1033/h1034 pin pad six 0 and 0 (h1034 scored once at 2.6M). DMC rows 15-29 (h1048-h1062) cancelled 12-05 before starting: no-op on DMC (see above), would only repeat dv3m. Pin pad rows h1035-h1047 running.
  - **12-06 DV3 + rew30 pin pad result (vs dv3m, late 3.5-4M, 5 seeds):** four 380 vs 379 (p=.86); five 325 vs 244 (p=.07; all 5 seeds cross 50 by 1.3M vs 4/5 by 3.2M); six: h1037 solved (crossed 50 at 3.0M, late ~221), h1033/h1034 0, h1035/h1036 preempted at 1.3M/1.6M and requeued. First flat-DV3 pin pad six solve in any of our runs. Contrast: rew30 did not help our hierarchical agent (0/5 on six). Open question: does the flat agent's pin pad six failure come from replay rather than from lacking a hierarchy? Finish h1035/h1036 before concluding.
  - **12-07 CORRECTION (both entries above):** rew30 flags sequences by env reward only (replay.py:99; the manager's exploration bonus is never stored in replay), and RewardMix is plain uniform until the first flagged step. So it cannot affect the FIRST discovery of the pin pad six sequence. Recipe + rew30 0/5 never scored = 5 recipe reruns with different RNG streams, not "rew30 hurts". DV3 + rew30 first-scored on 3/5 (h1034 2.61M, h1036 2.14M, h1037 1.94M) vs plain DV3 0/5: also luck before the first reward; rew30 can only help consolidation after it (2 of the 3 went on to solve). Pooled at 4M, seeds that ever scored: ours 5/15 (recipe 4/5, rew30 0/5, 6M seeds 1/5 by 4M), DV3 3/10. Discovery is a lottery for both; 5 seeds cannot separate them. The "pin pad edge may be replay" reading is withdrawn.
  - **12-06 final:** h1035 0, h1036 solved (crossed 50 at 2.2M). DV3 + rew30 pin pad six 2/5, mean 94 +- 129, vs dv3m 0/5 (p=.44) and our recipe 2/5, 96 (same seeds count). With rare-reward replay the flat agent matches our hierarchical agent on pin pad six at 4M and beats it on five (325 vs 290). The pin pad advantage of the hierarchy over matched flat DV3 may come from replay sampling, not from the hierarchy. Recipe + rew30 was 0/5 (no seed ever scored), so the hierarchy does not combine with it.
- **12-07 pin pad six: discovery vs keeping (tools/pinpad_discovery.py, all 262 HRL pubmatch runs to 4M + 15 DV3):** never a rewarded episode 174 (66%); found then lost 17 (6%; 14 of them had 1-18 rewarded episodes then nothing, 3 real collapses h0039/h0249/h0705); first find after 3.5M 11 (censored); solved 60 (23%). Discovery failure is ~87% of failures. Given a find with time left, 78% solve, median 0.54M from first find to sustained-50. Cumulative discovery 5/17/25/34% by 1/2/3/4M (steady rate, so more steps help). G family (goal_hold_done) discovers less: 22/93 vs 66/169 (Fisher p=.014; confounded by date). DV3 same profile (11/15 never). Implication: rew30 can address <= 6% of runs; novelty-prioritised replay (or surprise priority) is the only replay change acting before the first reward. Detecting 34% -> 50% discovery needs ~15-20 seeds/arm. h1128-h1137 cancelled 12-07 (user).
- 12-07 h1138-h1192 (array 4858359, sbatch/goalhold_b39_params.txt, commit e285344; afterany:4854753): pin pad six DISCOVERY test, 4M. Arms on the recipe (G + US-SOM): `mgr_h800` (manager horizon 800 env steps, as fixed-K Director), `replay_mgrtd` (new: half the batch prioritized by the manager's replay-side TD error |ret_extr - V_extr| + 0.1 |ret_expl - V_expl|, spread over each decision's hold; before the first reward this is novelty priority, after it the rewarded sequence dominates), both; seeds 0-14. Base = recipe seeds 5-14 (seeds 0-4 exist 3x: h0875-87, h1063-67 cut at 4M, h1003-07 rew30 = identical until a first reward, 7/15 found). Seed-major order: after all seed-9 rows finish every arm has 10 seeds (stop point). Primary metric: share of runs with a first reward by 4M; secondary: solved (sustained-50) and found-then-lost. Hypotheses: variable-goal runs find the sequence half as often as fixed-8 runs (21% vs 43%, 12-07 analysis) because the manager horizon is ~100 vs ~800 env steps -> h800 raises discovery; TD priority raises discovery (novelty phase) and removes found-then-lost.
  - **12-09 interim + reprioritized:** solved (found and kept) at 4M: td 5/7 (first finds 0.27-1.28M), base 3/10 (seeds 0-4 h0875-87 + 5-9), both 1/8, h800 0/9 (finds of 1-4 episodes only). Fisher td vs h800 p=0.005, td vs base p~0.15, h800 vs base p~0.2. h800 does not raise discovery and cancels td's gain. Preemption pushed 13 rows of seeds 3-7 back into the queue. User 12-09: finish td vs base to 15 seeds each first; h800 and both rows HELD (scontrol hold 11 14 15 19 21 23 25 51 53; requeuehold 47 49), release later with `scontrol release 4858359_<row>`.
  - **12-10 FINAL td vs base, 15 seeds each, 4M:** found 10/15 vs 5/15 (Fisher one-sided p=0.072, two-sided 0.14); solved 7/15 vs 3/15 (one-sided p=0.12); late 3-4M return 101 vs 37 (permutation p=0.08). td first finds 0.27-3.3M; td found-not-kept 3 (h1166 one hit at 3.3M, h1178 solved then dipped, +1), base 2. Base seeds 0-4 are the older h0875-87 runs (same config). Verdict: TD better on every measure, passes the pre-set bar one-sided -> new recipe = recipe + `replay_mgrtd`, b40 launched. Figure collapse_figs/discovery/pp6disc_td.png. h800/both rows still HELD.
- 12-10 h1193-h1217 (array 4865534, sbatch/goalhold_b40_params.txt, commit 3070fc7): recipe + `replay_mgrtd` on pin pad four, pin pad five, cartpole, cheetah, hopper, seeds 0-4, 4M (pin pad six already has 15 seeds). Compare against the recipe rows of h1068-h1127 (12-08 FINAL table). Hypothesis: TD priority helps the sparse pin pads and costs nothing on dense DMC; expected pin pad four/five >= 346/290, DMC within noise of 819/703/299.
  - **12-11 interim (late 3.5-4M, td vs recipe):** pin pad four 352 vs 346 (n=3), pin pad five 304 vs 290, cartpole **718 vs 819 (p=0.01, td seeds 711-730)**, cheetah 719 vs 703, hopper 424 vs 323 (p=0.08). Recipe refs are old runs (h0798-h0896). 6 rows left (heavy preemption).
- 12-11 h1218-h1220 (array 4867108, sbatch/goalhold_b41_params.txt, commit 08504b0): recipe WITHOUT td on cartpole, seeds 0-2, current code. Hypothesis: separates td from code drift since h0798; if these reach ~819, td costs cartpole ~100; if ~720, it is drift.
  - 12-11 20:40: HELD (scontrol requeuehold 4867108_0-2) to free GPUs for b42; release with `scontrol release 4867108_<t>`. h1218/h1219 at ~0.4M.
- 12-11 b40 rows 0 1 20 22 23 24 (h1193 h1194 h1213 h1215 h1216 h1217) CANCELLED at user request (TD will be redone with importance weights if b42 works). Cartpole TD diagnosis from h1215 replay: pole upright (cos 0.994) but |action| 1.07 in the balance phase (54% of steps |a|>0.9); the small-control factor (4+(1-u^2))/5 ~0.8 explains 720 vs 820. Worker action entropy late 0.93 (TD) vs 0.31 (recipe). Hypothesis: TD priority over-samples swing-up/fall states (high manager TD), starving calm balance states.
- 12-11 **Control-rate test, jumpy macro-action agent** (branch `feat/jumpy-macro`, worktree `code/dreamerv3_jumpy`; design: artifact "Variable-time macro-action world model"). Pin pad four with `env.pinpad.rate` n in {1,2,4}: each action moves 1/n cell, episode length and countdown x n, so every rate covers the same physical time. Budget 1.5M base steps (steps x n), equal gradient updates per physical second at every rate.
  - Baseline h1229-h1237 (array 4867371, sbatch/jumpy_b01_params.txt): the recipe (b40 blocks minus replay_mgrtd) + `rate{n}` (horizon 100n, train_ratio 64/n). Goal length stays 8 steps, i.e. 8/n cells. Hypothesis: score and first-find time degrade as n grows. (First submit 4867358 on V100 OOM'd at start; pub* recipe is A100-only.)
  - Jumpy h1238-h1246 (array 4867373, sbatch/jumpy_b02_params.txt, commit on feat/jumpy-macro): `jumpy jrate{n}` = dreamerv3/jumpy.py, all times in base units (tau 0.25-32, horizon 100, 8 goals x 4 jumps, cosine code M=8), batch_length 64/128/256 for the no-grad target pass. Hypothesis: learning curves vs physical time match across n (the test the user set). Seeds 1-2 of both arrays held until seed 0 looks healthy.
  - **12-12 VOID h1238-h1246** (cancelled at 260k, h1238 archived): goal autoencoder collapsed to uniform codes (fixed KL weight 1 vs per-dim-mean reconstruction), so every goal was the mean state and the worker's end cosine sat at 0.002; score 0 while baseline h1229 scored 60-90 at the same step. Fix: Director's adaptive KL (target 10 nats) + summed reconstruction, new metric goal/self_cos.
  - **12-12 VOID h1300-h1308** (array 4867397, cancelled ~430k, archived): goal AE healthy now (self_cos 0.87, KL 10) but score 0, worker end_cos 0.01. Diagnostic from its checkpoint: imagined deter norm 6.4 at start, 16 after 4 jumps, ~200 after 32 (ungated residual jump output), which crushes the cosine reward. Fix: GRU-style gated, tanh-bounded jump output.
  - **12-12 VOID h1309-h1317** (array 4867413, cancelled ~450k, archived): norms now bounded (10 vs real 6.4) but score 0; worker near max entropy, end_cos 0.02-0.04, jumps shrank to the 1-step minimum; h1309 manager entropy collapsed to 1.5.
  - **12-12 VOID h1318-h1326** (array 4867417, cancelled ~620-820k, archived): HER weight 0.1 -> 1.0, jump/macro_sens ~1 (jump depends on macro). Score 0. Manager exploited hallucinated reward: imagined mgr/R 1.9 per goal (ret 59) vs real jump/R_mean 0.003; manager entropy collapsed to 1.4. Cause: worker samples continuous codes no action sequence produces, jump reward readout extrapolates.
  - **12-12 VOID h1327-h1335** (array 4867423, cancelled ~610-840k, archived): realized macros fixed the hallucination (imagined mgr/R 0.04 per goal) but the worker never learned: entropy at max, end_cos 0.006-0.02, score 0-2. The 40-dim continuous cosine code + argmax gives the worker no usable gradient on 5 discrete actions.
  - Jumpy rerun 5: h1336-h1344 (array 4867426 %2, sbatch/jumpy_b07_params.txt, blocks `jumpy jrepeat jrate{n}`): agent.jumpy.macro=repeat, worker picks one discrete action + duration (the constant-action subset of the same code; jump model input unchanged).
  - **12-12 VOID h1336-h1344** (array 4867426, cancelled ~610-870k, archived): worker entropy collapsed to 0.02-0.26 (HER 1.0 on the agent's own replay = self-imitation); max score 0, no pad ever hit.
  - Jumpy rerun 6: h1345-h1353 (array 4867571, now %1, sbatch/jumpy_b08_params.txt): HER 0.1, jrepeat worker entropy 3e-3. 12-12 at 590k: score 0 (max 0), worker entropy 2.5 (no collapse), imagined end_cos 0.05 vs the baseline worker's per-step goal reward 0.17-0.30 (reach frac 0.77-0.86): the manager's goals sit far from anything reachable (cos to start 0.02-0.08).
  - **12-12 h1345 final (1.5M, rate 1, seed 0): score 0, max 0.** Rows h1346-h1353 cancelled unrun. Imagined end_cos fell to 0.012; the manager seems to be paid (goal-AE exploration reward on jump-model states) for steering into states the model gets wrong.
  - Flat jumpy diagnostic h1357-h1362 (array 4867754 %1, sbatch/jumpy_b10_params.txt, `jumpy jrepeat jflat jrate{n}`, seeds 0-1, rates 1/4/2): no manager/goals, repeat-action macros trained on the jump model's predicted task reward with gamma^tau. Hypothesis: if the variable-time jump model is sound it learns pin pad four at every rate with similar curves vs physical time; failure would point at the jump model, success at the goal layer.
  - Seconds-scaled baseline h1354-h1356 (array 4867592 %1, sbatch/jumpy_b09_params.txt): recipe + `rate4 srate4` (goal cap 32 steps, imag_length 64 = same 8 base-step goals in physical time), seeds 0-2. Hypothesis: recovers the rate-1 score (~300) if the 4x failure is only the goal length in steps.
  - **Baseline interim 12-12 (seed 0):** rate1 h1229 313 at 1.5M (done), rate2 h1230 325 at 3M (done), rate4 h1231 0 (max 10) at 5.1M/6M. The fixed 8-step goal fails at 4x as predicted. Seed 1 (final): rate1 h1232 284, rate2 h1233 0.3 late mean (max 10) at 3M, so 2x is already fragile (1/2 seeds). h1229-h1233 archived. Seed 2 rate1 h1235: late 355, sustained-50 at 336k (h1229: 321, 240k). **Seconds-scaled rate4 h1354** (goal 32 steps, imag 64; array 4867592): late 0.4, max 10 at 6M, 15 scoring episodes: scaling the goal length to seconds does NOT rescue 4x. h1229/h1235/h1354 archived. Rate2 seed 2 h1236: late 305, sustained-50 at 1.76M (2/3 seeds at 2x). Seconds-scaled seed 1 h1355 cancelled at 1.8M (late 1.0, max 20) to free the GPU; srate4 h1356 unrun.
  - **12-12 flat jumpy h1357 stopped at 672k (array 4867754 cancelled, h1358-h1362 unrun):** zero reward ever in replay, while flat DreamerV3 (e1236/e1248/e1260) first scores at 216k/48k/216k. Actions are held ~12 steps on average (runs up to 69), mostly pushing into walls. Not a jump-model verdict yet: exploration with long holds. Control b11 (array 4867986, %1): h1363 = same but tau fixed at 1 step (`jtau1`), h1364 = tau_hi 4 (`jtau4`), rate 1. Hypothesis: h1363 finds reward like DV3 (<250k); if it does not, the flat jumpy actor/model pipeline itself is broken.
  - **12-12 h1363 (1-step holds) stopped at 672k, b11 cancelled (h1364 unrun):** finds reward at 16k and 11 times in total, but never learns (late 0, max 10); DV3 averages 70/295 over 500-700k. Worker entropy stays at max (3.03), imagined returns ~1e-5 under a return scale floored at 1, so the 3e-3 entropy bonus (10x DV3, set in `jrepeat`) swamps the advantage. b12 (array 4868052, %1): h1365 = h1363 + `jent4` (wkr_ent 3e-4 = DV3), h1366 = flat full holds + `jent4`. Hypothesis: h1365 learns like DV3; h1366 then tests variable holds.
  - **12-12 h1365 stopped at 688k, b12 cancelled (h1366 unrun):** same as h1363: reward found 9 times from 16k, never learned, worker entropy pinned at max (3.03) even at 3e-4, imagined returns ~2e-5. Model size equals the DV3 baseline (deter 1024, units 128), so the gap is in the jumpy reward/actor path. b13 (array 4868158): h1367 = h1365 + `jrewrssm` (imagined reward read from the RSSM's own one-step reward head at the jump end state instead of the jump readout; exact at tau 1). Hypothesis: learns like DV3 if the jump reward readout is the culprit.
  - **12-12 h1367 stopped at 688k, b13 done:** same failure with the RSSM reward head, so the readout is not the cause. Cause found by comparing with DV3 e1236: DV3 also sits at max entropy until ~250k, then escapes because its critic is also fit to real replay returns (repval, 0.3) — imagined returns there were 0.045 at 300k vs ~4e-5 here. The jumpy worker critic only ever saw imagined returns. Fix: `jrepval` = replay lambda-return loss on the flat worker critic (scale 0.3). b14 (array 4868234, %1; first submit 4868230 crashed at start on a loss-shape bug, fixed): h1368 = 1-step holds + jrepval, h1369 = variable holds + jrepval (both jent4). Hypothesis: h1368 learns like DV3 (> 50 by ~600k); h1369 then answers whether variable holds help.
  - **12-13 h1368 at 1.04M:** replay value is positive (repval ret mean 0.003, max 0.11) but the imagined return stays ~2e-5 and worker entropy at max, 9 scoring episodes: the value does not carry into imagined states. h1369 cancelled unrun. b15 (array 4868366, after h1368 ends, %1): h1370 = h1368 + `jimgrssm` (imagination steps the RSSM itself, i.e. DV3's imagination inside the jumpy actor-critic), h1371 = variable holds + jrepval. Hypothesis: h1370 learns like DV3; if so, the jump model's imagined states are the remaining fault.
  - **12-13 RESULT h1370 (DV3 imagination inside the jumpy actor-critic + repval): late 318, sustained-50 at 288k** (DV3 e1236/e1248 average 70/295 over 500-700k). So the jumpy worker, critic and replay value are sound; the jump model's imagined states are the fault. h1368 final: late 0.4 at 1.5M. Its one-step jump errors are small (kl 0.48 < RSSM dyn 1.03), but chained imagined states barely move (start-end cosine 0.82 vs 0.40 under the RSSM) and drift in norm (8.9 vs 6.7): compounding error, since the jump model was only ever trained one jump from a real state. h1370 stopped at 672k (answer clear), h1371 unrun.
  - b16 (array 4868441, %2): `jchain` = 8 chained jumps of one duration, each from the previous PREDICTED state, matched (deter MSE + stoch KL) to the real state at its end. h1372 = 1-step holds + jrepval + jchain, h1373 = variable holds + jrepval + jchain. Hypothesis: h1372 approaches h1370; h1373 then tests variable holds.
  - **12-13 b16 stopped at ~650k:** h1372 (1-step + chain): drift reduced (start-end cos 0.66, norm 5.3) but still no learning (entropy at max, imagined ret 4e-4, 7 scoring episodes). h1373 (variable holds + chain): imagined return 12.1 with real score 0 and worker entropy collapsed (-0.5), i.e. the policy exploits a hallucinating jump model (chain kl at jump 8 = 2.6). A learned jump model is not usable as the imagination engine at this budget.
  - b17 (array 4868481, %2) = the control-rate test without a jump model: `jroll` executes each macro (held action, duration from the worker) inside the RSSM step by step during imagination (masked dmax-step loop, reward summed with gamma^dt per step), tau in [0.25, 8] base units, 16 macros per rollout; plus jrepval, jent4, flat. h1374 rate1, h1375 rate4, h1376 rate2. Hypothesis (the user's test): same learning curve in seconds at all rates, unlike the fixed-step baseline (rate4 0/2 seeds). **Interim 12-13:** h1374 (rate1) 373 at 752k, first score 112k, takes off at ~200k (best jumpy result so far, above baseline 321/355 late at 1.5M); worker holds 1.8 base units on average. h1375 (rate4) at 1.09M steps = 272k base-equivalent: 5 scoring episodes, imagined return 0.04 and rising, not yet taken off (rate1 had at 200k base). **Final 12-13:** h1374 (rate1) late 378, sustained-50 near 200k: beats the baseline (321/355). h1375 (rate4) cancelled at 2.46M steps = 615k base: 6 scoring episodes in total, 0 since; worker entropy collapsed (-0.69) on a value that grew without reward (imag ret 0.47). Cause: hold range 0.25-8 base units, and at rate1 anything under 1 rounds up to 1 step, so rate1 explored with longer holds in seconds than rate4 (rate4 random holds averaged ~1 base unit = 4 steps). h1376 (rate2) cancelled at 80k.
  - b18 (array 4868563, %2): same as b17 + `jtaulo1` (holds 1-8 base units at every rate, i.e. an identical option set in seconds). h1377 rate4, h1378 rate2, h1379 rate1. Hypothesis: rate4 and rate2 now track rate1 on the seconds axis. **Interim 12-13 09:30 JST:** h1378 (rate2) 375 at 720k base, takes off ~300k base (rate1 h1374 ~200k), so 2x works (fixed-step baseline 2/3 seeds). h1377 (rate4) at 432k base: 0, 10 scoring episodes, entropy 0.88 falling. **12-13 11:00 JST:** h1378 (rate2) done-ish: 381 at 1.46M base. **h1377 (rate4) took off at ~800k base: 250 (last 20) at 864k base.** All three rates learn with the same seconds-based options; take-off in base time is ~200k / ~300k / ~800k for rate 1/2/4, so 4x is learned but slower. Fixed-step baseline finals at rate4: h1231 0, h1234 18.7 (max 180), h1237 0.5, i.e. 0/3 seeds.
  - b19 (array 4868679, %1, starts after h1378): seeds 1-2 of the same three arms, h1380-h1385 (r4, r2, r1 per seed). Raise the throttle to 3 once b18 ends.
    - 12-13 17:00: h1382 (r1 s1) done, late 379, sus-50 at 192k (archived). Running: h1380 (r4 s1) took off at 1168k sec-steps, last 250; h1381 (r2 s1) 348, sus-50 304k; h1383 (r4 s2) just started.
    - 12-13 18:10: h1381 (r2 s1) done, late 351, sus-50 304k (archived). h1380 (r4 s1) late 263 at 1472k, still running; h1384 (r2 s2) started.
    - 12-13 18:16: h1380 (r4 s1) done: late 271, last 300, sus-50 1168k sec-steps (vs 816k seed 0); learns, but slower at 4x (archived). h1385 (r1 s2) started; all three seed-2 rows running.
    - 12-13 20:52: h1385 (r1 s2) done: late 315, sus-50 400k (archived). h1384 (r2 s2) 346, sus-50 656k; h1383 (r4 s2) just taking off (last 30 at 912k).
    - 12-13 22:14: h1384 (r2 s2) done: late 381, sus-50 656k (archived). h1383 (r4 s2) sus-50 976k, late 227 at 1216k; last row.
  - **b19 FINAL + 3-seed verdict (12-13 23:30 JST, all archived).** h1383 (r4 s2): late 303, sustained-50 at 976k. Late mean (last 20%) / sustained-50 crossing in base (seconds) steps, seeds 0/1/2:
    rate1 h1379/h1382/h1385: 378/379/315 (mean 357); 432k/192k/400k.
    rate2 h1378/h1381/h1384: 379/351/381 (mean 370); 352k/304k/656k.
    rate4 h1377/h1380/h1383: 357/271/303 (mean 310); 816k/1168k/976k.
    Fixed-step Director baseline: rate1 3/3 seeds learn, rate2 2/3, rate4 0/3. **Verdict: with holds set in seconds (jroll + jtaulo1), the macro agent learns pin pad four at 1x, 2x and 4x on every seed; 1x and 2x match, 4x reaches ~85% of the level and takes off ~2.5x later in seconds.** Not yet fully rate invariant: the 4x gap is in time to first learn, likely because each imagined macro at 4x costs 4x more RSSM steps and the replay window covers 4x less time.
  - **12-14/15 uncertainty-aware jump model (user request; branch feat/jumpy-macro, commits acecdc2 revert + e1386e3).** Reverted to the design writeup (DCT macros, manager + worker, learned jump model in imagination; removed repeat/flat/realize/repval/rew_rssm/img_rssm/roll/taulo1); kept chained-jump training. New jump: same RSSM state; each head predicts a per-feature Gaussian over the end deter (beta-NLL) + end stoch prior from (mean, log-std); the log-std is fed to the next jump, so uncertainty carries along a chain; `jens` = 5 heads, reward minus unc_pen x head disagreement (design eq. 16; MOPO/PLDM). Basis: TD-VAE (likelihood jumps keep predictable factors sharp, only the unpredictable go wide), PlaNet overshooting / Farebrother 2026 (self-conditioned chain on a batch fraction, stop-grad targets), Luo & Li 2026 (endpoint-conditioned readouts). Blocks `jprob`, `jens`, offline test `joffline` (dreamerv3/jumpy_offline.py, sbatch/run_jumpy_offline.sbatch: frozen enc/dyn + replay of a finished run, only the jump trains; chains of 8 jumps at 1/4/16 base units vs the 1-step RSSM rollout).
  - Data runs for the offline test (frozen code 3b418f3 in ../dreamerv3_jumpy_data, replay kept): h2201 rate1, h2202 rate4 (array 4872873; jroll recipe, learns pin pad four). Numbering: the goalhold session took h1386-h1389 and h2000-h2005 at the same time; jumpy now uses h2201+ (h1386/h1387 jumpy submissions 4872826 cancelled at 18 min, deleted).
  - h2201 done 12-15 02:35 (2h35, ~1.49M steps, late score ~380). Offline jump-model test array 4873005 (%2) on h2201's ckpt+replay, 30k updates each: h2203 point jump, h2204 +chain, h2205 +chain+prob, h2206 +chain+prob+ens5. Hypothesis: prob/ens give calibration ~1 along the chain and lower error on the sharp half than the wide half; ens disagreement higher for random macros than real ones.
  - Offline results (30k updates, last-5-log means; mse = end-deter error after k chained real-action jumps, roll = 1-step RSSM with the same actions). Chain loss is the big win: off1 mse_8 0.177 (h2203 point) -> 0.087 (h2204 chain), z KL_8 23 -> 4. beta-NLL 0.5 (h2205/h2206) gives a sigma that sorts features (sharp half 3-9x lower error) and grows with jump length (0.08 at 1 step -> 0.16 at 16+), but is 2.5-10x overconfident and shrinks along the chain. Ensemble (h2206) lowers mse a bit (0.090 -> 0.069 off1_8).
  - h2207 = h2206 with plain NLL (beta 0, block jnll0), h2208 = h2206 rerun with new metrics (cov = frac |err|<sigma, ideal 0.68; rcal = mean err / mean var), array 4873111. beta 0 is far better: mse halves (off1_8 0.069 -> 0.035, off16_8 0.072 -> 0.037), cov at the first jump 0.76/0.65/0.66 (tau 1/4/16) vs 0.60/0.48/0.49, at jump 8 0.47/0.56/0.62 vs 0.26/0.30/0.35 (still somewhat overconfident along the chain); sharp half 7-24x lower error than wide half (corrected 12-15; was misquoted as 25-50x); random-macro disagreement about 2x real (0.044 vs 0.022 off1). Against 1-step RSSM rollout: jump worse at 1-step jumps (0.035 vs 0.006 after 8), equal at 4 (0.034 vs 0.031 after 32 steps), better at 16 (0.037 vs 0.063 after 128 steps). Reward readout error small in all.
  - RL test array 4873190: h2209 jrate1 jchain jprob jens jnll0 (unc_pen 1) vs h2210 jrate1 jchain (writeup + chain only), pin pad four 1.5M, seed 0. Caveat: earlier writeup-style DCT jumpy runs did not learn pin pad (h1327), so h2210 may be flat.
  - h2211 (array 4873422): h2207's recipe offline on the 4x data run h2202 (done 06:57, 6M steps, late score ~345). Same seconds give the same answer: at 1 s-unit sigma 0.060 (4x) vs 0.075 (1x), mse_8 0.031 vs 0.035; at 4 units sigma 0.104 vs 0.097, mse_8 0.035 vs 0.034; coverage 0.59-0.66 (better than 1x along the chain). Per-step buckets: a single 4x step has sigma 0.044 vs 0.075 for a 1x step. So sigma scales with seconds, not steps. (16-unit jumps need clips > 256 at 4x; not measured.)
  - RL result (1.5M steps, done 08:41): h2209 late-20% mean 0.1, h2210 0.0; no episode >= 50 in either (b19 jroll recipe: 315-379). Neither learns. Imagined reward is near zero (jump R_mean 0.001), so the failure is on the policy/exploration side of the writeup design (DCT worker + manager), as in h1327, not the jump model. In h2209 sigma grew along imagined chains (0.03 -> 0.09) and the disagreement penalty made the manager's imagined return negative (-1 to -2.4). Next diagnostic, prepared but not launched: side branch feat/jumpy-unc-repeat (h1373 recipe jrepeat jflat jent4 jrepval jchain + jprob jens jnll0, row h2212), to see whether the uncertainty jump stops the h1373 exploitation.
  - **12-15 b20 (array 4874688, 4 A100, code 3b28b27 frozen in ../dreamerv3_jumpy_b20, pin pad four rate1 1.5M seed 0).** Audit of jumpy.py found: no exploration critic (novelty return truncated at 8 goals, no baseline), novelty paid on sampled noisy jump states, novelty return undiscounted, goal reward per jump (favours short jumps), HER mislabels mixed-action macros as repeats, no manager replay value. New blocks: `jexplv` (expl critic), `jmrepval` (manager critic fit to real-reward lambda-returns on replay, valid because discounting is per second), `jfix` (novelty on jump mean, discounted, goal reward x tau, HER only constant macros), `jpenwkr` (penalty on worker only). Rows: h2212 flat + uncertainty jump (h1373 recipe + jprob jens jnll0; does the penalty stop h1373's hallucination exploit?); h2213 hierarchical repeat + uncertainty jump + jexplv jmrepval jfix; h2214 = h2213 + jpenwkr; h2215 hierarchical with jroll (RSSM imagination, control: does the hierarchy itself learn?). Reference: flat jroll b19 rate1 late 315-379.
  - **12-15 b20 first read (~1h, then all 4 rows preempted and requeued):** h2215 (hierarchical + jroll + fixes) LEARNS: last-20 mean 330 at 443k, 74/216 episodes scoring, manager R 0.9, expl critic 0.47 (first hierarchical jumpy run to learn pin pad; flat b19 jroll reference 315-379). h2212 (flat + uncertainty jump) stalled: 0/168 scoring at 299k, worker entropy -0.83, mean jump 30 s (the max). Cause: penalty is per jump while later jumps are discounted by gamma**tau, so the longest jumps minimise the discounted penalty. h2212 cancelled + archived; replaced by h2216 = h2212 + `jpentau` (penalty x duration), array 4874804, code e081e98 frozen in ../dreamerv3_jumpy_b21. h2213/h2214 only at 56k.
  - **12-16 b20 second read (rows resumed 11:18 JST after 7h preempted/pending):** h2215 (hier + jroll) 342 last-20 at 688k, 194/336 scoring, still the only hierarchical learner. h2213 (penalty in manager return) manager collapsed (entropy 1.6), 0/224 scoring at 409k: cancelled + archived. h2214 (worker-only penalty) 2/216 scoring at 385k, worker entropy -0.66, mean jump 6.2 s. Confound vs h2215: jroll caps jumps at 8 s, the jump-model rows allow 32 s (and wrew_tau pays cosine x tau, favouring long jumps). h2216 cancelled before it started. b22 (array 4875482, code fb3ed23 frozen in ../dreamerv3_jumpy_b22): h2217 = h2214 + jpentau + jtau8 (1-8 s like jroll), h2218 = flat + uncertainty jump + jpentau + jtau8.
  - **12-16 13:45 JST: h2215 DONE (1.5M): last-20 360, 602/744 episodes scoring, archived. First hierarchical variable-duration jumpy agent to learn pin pad four (flat b19 jroll 315-379).** Jump-model imagination still fails everywhere: h2214 8/360 scoring at 662k (cancelled, archived); h2217 4/264 at 534k; h2218 (flat) 0/168 at 337k, worker entropy falling under the penalty alone. b23 (array 4875646, code 9ef5a35 frozen in ../dreamerv3_jumpy_b23): `jhybrid` = worker learns from jroll imagination (exact, short), manager from the jump model (long horizon), same policies, each keeps its own losses. h2219 hybrid + penalty x tau in the manager return; h2220 hybrid, no penalty (jpen0).
  - **12-16 15:15 JST:** h2219 1/200 scoring at 412k, h2220 1/192 at 396k (h2215 had 74 by 443k): the worker's imagination is not the fault; the manager trained in the jump model is. h2217 43/688 scoring at 1.38M, last-20 0, imagined jump reward still 0.001 although real rewards occur: the jump reward readout does not pick up rare rewards. h2218 (flat jump) 0/584 at 1.18M: cancelled + archived. h2221 = hybrid + `jrewrssm` (imagined reward from the RSSM reward head at each jump end) + jpen0, array 4875772 from the b23 frozen tree.
  - **12-16 17:05 JST:** h2217 DONE (1.5M): 48/744 scoring, last-20 3, archived. h2219 1/488 at 990k: cancelled + archived. h2220 15/480 at 976k (last-20 1), h2221 0/264 at 537k: both left running. b25 (array 4876982, b20 frozen tree, code 3b28b27): h2222/h2223 = h2215 config (hier jroll + jexplv jmrepval jfix) on seeds 1 and 2, to check that h2215's learning replicates.
  - **12-16 18:40 JST: h2215 REPLICATES.** h2222 (s1) last-20 354 at 891k, 381/440 scoring; h2223 (s2) last-20 354 at 822k, 319/408 scoring; both left running to 1.5M. h2220 DONE: 29/744 scoring, last-20 0. h2221 (jrewrssm) 2/544 at 1.09M: cancelled. Both archived. Every variant whose manager imagines through the learned jump model fails (h2212-14, h2217-21); hierarchical + jroll learns on 3/3 seeds.
  - **12-16 20:45 JST: focus = make the uncertainty jump model work (user).** h2222/h2223 finished 355/357 (archived). Correction: `jump/R_mean` is the REAL reward in the training windows, not the prediction; offline (h2203-h2211, dense-reward h2201 data) the jump reward head is accurate on reward windows (abs err 0.01-0.06). Episode timeline: h2215/h2222 score ~0 at first, then take off at 100-300k; every jump-model run scores a few times by chance in the first 100k, then drops to 0. Hypotheses: (A) sparse data: with only a few reward events the jump reward head / imagination never sees reward (exploration problem); (B) policy learning through the jump model fails even with data (model exploited, off-distribution macros). b26 (array 4877159, code 57fe0b6 frozen in ../dreamerv3_jumpy_b26, 128G for replay prefill): `jdiag` logs the offline jump eval (open-loop chains of real macros: error, calibration, 1-step rollout comparison, reward readout error on reward windows) during RL; `jwarm` starts from h2222's replay + trained 1-step WM (jump model and policies fresh). h2224 = h2217 config + jdiag (baseline); h2225 = + jwarm (learns -> A, fails -> B); h2226 = flat unc jump (h2218) + jdiag + jwarm; h2227 = h2215 jroll + jwarm (control: warm start works).
  - **12-16 23:10 JST: b26 stopped (user freed GPUs for the finals session), all archived.** h2224 (scratch) 1/288 scoring at 577k: cancelled earlier. h2225 (hier jump, warm) 367/472 scoring, peak last-20 172, last-20 133 at 893k. h2226 (flat unc jump, warm) peak 70, last-20 8 at 901k (rises then collapses). h2227 (jroll control, warm) 362 by 479k. Read: with reward in the data the jump-model agent learns (cause A, bootstrapping reward/exploration, confirmed) but reaches about half the step-by-step level and is unstable. jdiag: single 4-step jump error 12-50x the 1-step rollout, calibration ~1.9 (overconfident), head disagreement 0.049 random vs 0.039 real macros. Next (user 12-16): return to the original 12-11 plan in plain steps (lossy macro actions with log length bins, sampled decode, worker outputs macros), keep uncertainty; artifact rewritten, not implemented. Warm-start data kept at /work/.../jumpy_warm_src/h2222.
  - **12-17 JST: paper 1, step 1 (macro codec in the real envs, no learning, CPU on intel, no h-number).** Branch feat/jumpy-paper1 (dreamerv3_jumpy), `dreamerv3/paper1/{macro,stage1_envs,stage1_plot}.py`, 5 unit tests pass. M=8, matched bins, 6 start states x 16 decodings, lengths 1-128, 5 envs (pin pad four + cartpole from replay h2201/h0840; ant maze M, breakout, crafter scripted). Pass: decoded macros with length <= 8 end exactly at the real end point in all 5 envs. Beyond 8, end error / real displacement grows smoothly: at 16 / 128 = pin pad 0.15/0.41, cartpole 0.06/0.15, ant 0.17/0.95, crafter 0.06/0.51, breakout 1.2/0.7 (fast paddle + jittery scripted policy, the worst case). Shared-noise (coherent) discrete sampling: mixed, kept independent. Bugs fixed on the way: DV3 cartpole replay actions are unclipped (34% outside +-1, encode the clipped ones); dm_control step counter survives state restores (reset mid-rollout); ALE RAM reads stale, paddle read from screen; crafter regenerates the world on reset. Note kappa=10 still errs ~1/1400 steps at exact lengths in crafter (17 actions). Figures: /work/DoyaU/vasilache/work/paper1/stage1/.
  - **12-17 ~02:00 JST: paper-1 datasets, plain DreamerV3 (`dreamerv3 pubmatch`, size6m, 1 V100 each, Route-A native conv, frozen worktree dreamerv3_jumpy_data @79a0eb9, sbatch/run_jumpy_data_dv3.sbatch).** Finals' runs for these tasks are days away (their advice: launch your own). h2228 crafter: died at import (Route-A clone lacked `crafter`; installed crafter 1.8.3 + opensimplex), relaunched as **h2231** crafter_reward 2e6 steps job 4877511. **h2229** atari_breakout 4e6 steps, 64x64, actions needed, job 4877508. **h2230** loconav_ant_maze_m 3e6 steps, train_ratio 64, replay 3e6, 128G, job 4877509. Hypothesis: world models good enough for the offline jump-model stages (replay + 500k milestone checkpoints); RL score is secondary. Early speed ~9 h / 13 h / 17 h to finish. h2230 died at 19 min: GPU OOM loading the report kernels with XLA mem fraction 0.9; archived. Launcher default now 0.75; relaunched as **h2232** ant maze (same settings), job 4877521. 12-17 09:40: h2231 crafter COMPLETED (2e6, 8.6 h, last-20 score 5.1); kept in /work with replay for the offline stages. At that time h2229 breakout at 3.5M milestone, last-20 score 186; h2232 ant maze 1.8M, score 0 (data still usable for coverage). 09:43: h2229 breakout COMPLETED (4e6 agent steps, 8.75 h, last-20 score 176); kept with replay. h2232 ant maze ETA ~16:00 JST. 15:28: h2232 ant maze COMPLETED (3e6, 14.1 h); score 0 in all 992 episodes (never reached the goal), replay 11G kept. All three data runs done; WM checkpoints + replay for pinpad, cartpole, breakout, crafter, ant maze now available for stages 0/2.

12-17 evening: **h2233** pin pad four plain DV3 data run (2e6, V100, job 4878569) so pin pad has a plain-DV3 WM like the others. **Paper-1 stage 0** (feat/jumpy-paper1, `paper1/stage0.py`, analysis jobs p1s0_*, no h-number): 16 envs x 1500 steps with the trained policy, probes on posterior state, open-loop WM with true actions. Probe error (MLP) / predict-mean: cartpole angle 0.002 / 0.49 rad; breakout paddle 2.2 / 35 px; crafter local-view mix 0.086 / 0.26 TV (absolute xy not readable, as expected from an egocentric view); **ant maze 0.26 / 0.35 m = probe fails, because the h2232 policy barely moves (whole spread ~0.35 m) -> h2232 data is NOT usable for coverage, earlier note was wrong.** Stepped-WM error at L=1/8/32/128: cartpole angle .002/.004/.011/.14; breakout 3/6/10/11 px; crafter .09/.13/.21/.28. Figure /work/.../paper1/stage0/stage0_summary.png.
12-17 20:00 JST: **Paper-1 stages 2+3, first full run** (feat/jumpy-paper1 861992b, `paper1/stage2.py`, jobs 4878640-42 cartpole/breakout/crafter, V100, no h-number, 1 seed). One residual MLP predicts (h, z) at t+L in a single pass, from the exact actions (stage 2, L<=8) or the macro code (stage 3, L<=128), trained on the newest 1M replay steps filtered through the frozen WM; tested on 32 fresh envs x 1500 steps, read through the stage-0 probes. Pass mark set beforehand: probe error <= 1.05x the WM stepped L times (one sample), every L<=8. **Cartpole PASS, Crafter PASS, Breakout FAIL at L=1-6** (exact actions 1.29/1.25/1.17/1.11/1.05 at L=1/2/3/4/6, 1.02 at 8; macro code 1.15/1.14/1.10/1.08/1.05/1.00). Macro vs stepped WM at L=32/128: cartpole angle 0.54/0.05, crafter view 0.86/0.79, breakout paddle 1.02/1.14. Against the mean of 8 WM samples the jump is worse in Breakout at every L and about level (0.85-1.07) in the other two for L<=8. Macro code costs nothing vs exact actions at L<=8. Caveats: cartpole's long-L win is helped by the policy always ending balanced; crafter/breakout z loss overfits (val rises in the second half of training); in Breakout the jump's latent error is LOWER than the WM's from L=4 on while its paddle error is higher, so the normalised latent loss underweights the paddle. Figure /work/DoyaU/vasilache/work/paper1/stage2/stage2_summary.png.
  - 12-17 ~21:15 JST, Breakout follow-up (4878667 breakdown of the saved model, 4878668 retrained on 3M replay steps x 100k updates, 1 seed). **The L=1-6 failure comes from reading out z as its single most likely value, not from the paddle being underweighted in the latent loss (the guess in the entry above is wrong).** Exact actions, 3M data, L=1: jump 3.29 px; jump h + real z 2.39 (floor 2.29); real h + jump z 3.12; jump h + full z probabilities 2.82; stepped WM 2.96 (mean of 8 samples 2.63). 3x data removes most of the overfitting (val h 0.080 -> 0.031, val z 1.59 -> 1.43) and lowers the argmax ratio from 1.28/1.24/1.10/1.06/1.03 to 1.11/1.11/0.99/0.96/0.94 at L=1/2/4/6/8: still FAIL at L=1-2 under the pre-set rule. With z probabilities in place of the argmax every evaluated L in 1-8 is <= 1.0x the single-sample WM (0.95/0.97/0.90/0.89/0.88) but 1.07/1.11/1.02/1.00/1.00x the mean of 8, which is the fairer comparison for an averaged prediction. This readout was chosen AFTER seeing the failure, so it only counts once checked the same way on cartpole and crafter (not done yet). Macro at L=128 stays worse than the WM (1.12x).
  - 12-17 late, same readout on all three (4878736 cartpole, 4878737 crafter, saved models re-scored, no training): with the full z probabilities **stage 2 passes the 1.05x mark at every tested L<=8 in cartpole (max 1.00 exact / 1.01 macro), crafter (0.99 / 0.99) and breakout with 3M data (0.97 / 1.00)**; breakout on 1M data is borderline (1.06 / 1.05). The readout is neutral to slightly better in crafter and slightly worse than the argmax in cartpole (still passing). Against the mean of 8 WM samples at L<=8: cartpole 0.88-1.14, crafter 0.99-1.03, breakout 3M 1.00-1.14. Stage 3 (macro beats the single-sample WM from L=16): cartpole and crafter yes at every L; breakout yes for L=12-64 (0.91-0.96), no at 96/128 (1.01/1.10). The readout rule was chosen after the first Breakout failure; 1 seed each.

12-18 02:00 JST: **h2233 pin pad data run done** (2M steps, score ~380). Paper-1 stages 0/2/3 on it (jobs 4878897/98, P100, 1 seed): stage 2/3 mark met at every L<=8 (macro, full z: 0.92x the stepped WM at L=1, 0.47x at 8, 0.18x at 128). **h2234** (4878915, P100, 3M steps) = new Ant Maze data run: overhead camera (camera 0) + `env.loconav.explore 0.5` (+1 for every new 0.5 m floor cell per episode), because the h2232 ant never moved; score 9 -> 28 cells per episode in the first 0.4M.
  - **Paper-1 stage 4 (spread per feature), three attempts, 1 seed.** Pass mark fixed beforehand, every L in 1-128 on test episodes: coverage of +-1 sigma in [0.63,0.73] and mean (err/sigma)^2 in [0.80,1.25].
  - `stage4` (frozen guess, spread from its own training residuals; 4878812-14): FAIL in cartpole/crafter/breakout, too confident with length.
  - `stage4c` (spread from older replay the guess never saw; 4878850/92/93/99): cartpole 13/14 lengths (miss: L=1, coverage .739), crafter 11/14 (misses L=32/96/128 by .001-.008, too cautious; from L=64 on no better than a constant spread on likelihood at 96), **breakout 0/14, pin pad 0/14**. Likely cause: the older replay is another policy (breakout early training scores 3-10 vs ~170 at the end), so the errors there are not the errors at test time: too small a spread in breakout, far too large in pin pad.
  - `stage4b` (guess + spread trained together; 4878825/90/900, breakout 4878891 still running): plain likelihood / beta-NLL 0.5 pass pin pad 14/14 / 14/14, but cartpole 2/14 / 8/14 and crafter 2/14 / 4/14 (too confident, same overfitting). Question "do averaging losses cause the weak spots?": cartpole pole at L=12, joint/frozen 1.00 [.98,1.02], beta 0.98 [.96,.99]; stepping the WM with the macro's own actions / with the real actions 1.31 [1.26,1.36], jump / that 0.76. So by the pre-set rule both count, but the loss explains ~2% and the macro's lost detail explains the rest.
  - `stage4b` breakout done (4878891, 2h): calibration 3/14 (plain) and 4/14 (beta 0.5). Paddle at L=128: joint/frozen 0.98 [.95,1.02], beta 0.97 [.94,1.005]; macro's own actions in the WM / real actions 2.93 [2.67,3.19], jump / that 0.38. So at the weak spot the macro's lost detail is the cause; the loss is not shown to be one. Joint training does make the paddle guess 5-10% better at L<=32 (0.90-0.95x), so joint guess + separately fitted spread is worth trying if the split works.
  - **Next (launched 12-18, rule unchanged):** `split.py` holds out a random 20% of the SAME chunks; guess trained on 80%, spread on the 20% (`stage4c --unseen`), also for exact actions (`--kind raw`). Guess must meet the 1.05x mark again. Jobs (split, guess, spread macro, spread raw): cartpole 4879065-68, crafter 4879069-72, pin pad 4879073-76, breakout 4879077-80. Out: paper1/split.
  - **12-18 03:00 split results (guess on 80%, spread on a random 20% of the same chunks; out paper1/split; 1 seed): the spread mark is met at pin pad 14/14, crafter 14/14, cartpole 13/14 (L=1 .762, too cautious), breakout 9/14 lengths (L=16-64: coverage fine, .69-.70, but ratio 1.26-1.34 = rare large errors).** Spread beats a constant one on likelihood at every length and game. The guess still meets 1.05x at every L<=8 in all four (max 1.01). Exact-action model (`--kind raw`, trained for L<=8 only; ignore its rows beyond 8): passes at all six lengths in pin pad, cartpole, breakout; crafter rerun 4879161 (broken GPU on saion-gpu09).
  - **Running:** (a) jointly trained guess + spread on the held-out 20% (`stage4b` on paper1/split, then `stage4c --guess`; pin pad 4879162/63, cartpole 4879164/65, crafter 4879184/4879185, breakout 4879168/69). Rule set before: switch to the joint guess only if its probe error / plain guess is <= 0.97 on average over games, lengths and probes, no probe is worse with its whole interval above 1, and no game passes fewer lengths. (b) New world-model seeds, plain DV3 on P100, same settings as seed 0: **h2235** pin pad s1 (4879183), **h2236** crafter s1 (4879172), **h2237** breakout s1 (4879173), **h2238** cartpole s1 (4879174), **h2239-h2242** the same four with seed 2 (4879175-78). Cartpole uses lr 1e-4 and horizon 100 like its source h0840, but 2M steps instead of 4M. Purpose: 3 seeds of every stage 0-4 result.
  - 12-18 10:00: **h2234** Ant Maze at 2M: episode score ~1700-1850 since 1.6M. Not a bug: once the ant reaches the goal the original task pays +1 on every later step (episode does not end, 3001 steps), plus the new-cell bonus. Coverage ~18 one-metre cells per episode (was ~4), so the data now covers the maze. Seeds at 10:00: cartpole s1/s2 ~850, pin pad s2 350 at 2M (s1 restarted, 0.16M), crafter 3-4 at 1.2-1.4M, breakout 21/79 at 10M/8M frames.
  - 12-18 11:40: **joint guess + held-out spread: REJECTED by the pre-set rule** (jobs 4879162-69, 4879184/85). Probe error joint/plain averaged 0.973 (> 0.97); cartpole angle at L=96 worse (1.026 [1.002,1.048]); lengths passed fall (cartpole 13->11, crafter 14->13, breakout 9->7, pin pad 14->14). It does help the Breakout paddle at L<=32 (0.87-0.96) and gives better likelihood almost everywhere. Final stage-4 method stays: plain guess (stage 3), spread on the random 20% held out.
  - **b18 FINAL (seed 0, 1.5M base each):** rate1 h1379 late 378, sustained-50 at 432k base; rate2 h1378 late 379, at 352k; rate4 h1377 late 357, at 816k. Same final level at all rates (vs fixed-step baseline: 321-355 / 2 of 3 seeds / 0 of 3 seeds); rate4 is ~2x slower to take off. b19 throttle raised to 3 at 14:00 JST 12-13. b18 archived.

- 12-11 h1221-h1228 (array 4867235, sbatch/goalhold_b42_params.txt, commit b44a0aa): recipe + `replay_mgrtd` + `replay_is06` = importance weights (1/(N P))^0.6 / batch max per replayed sequence on every loss (fixed beta, R2D2's value). Cartpole seeds 0-2, pin pad six seeds 0-4. Hypotheses: cartpole back to ~820 (small-action balancing returns); pin pad six keeps most of TD's discovery gain (TD 10/15 found, base 5/15). Compare to TD h1195-h1210 and pin pad six TD h1139-h1190.
  - 12-12 cartpole DONE: mean over 3.5-4M h1221 780, h1222 764, h1223 845 = 796 (recipe 819, TD alone 718). IS recovers most of the cartpole loss (3 seeds). Pin pad six so far: h1224 250, h1225 240, h1226 0 at 4M; h1227 found (250 at 3.6M); h1228 running.
  - 12-12 pin pad six DONE: 4/5 found (TD 10/15, base 5/15). Mean 3.5-4M: h1224 252, h1225 251, h1226 0, h1227 243, h1228 256 = 200 (TD 110, recipe 47). Sustained-50 crossing 0.9/2.0/2.4/2.4M. Verdict: IS keeps TD's pin pad gain and fixes most of the cartpole loss; b43 panel stands.
- 12-11 h1251-h1272 (array 4867390 — renumbered from h1229-h1250 before start: the jumpy session took h1229-h1238), sbatch/goalhold_b43_params.txt): the full 5-task panel for TD + importance weights (recipe + `replay_mgrtd` + `replay_is06`): cheetah, hopper seeds 0-4, cartpole seeds 3-4 (0-2 = b42), pin pad four/five seeds 0-4; pin pad six = b42. Queued ahead of the b42 verdict so it runs over the weekend; total A100 use capped at 5 (user needs 3 for another branch) by scratchpad governor gov43.sh (b42 throttle 5, b43 throttle = 5 - live b42 tasks). Target: all done by Mon 12-14 12:00 CET. Compare against recipe h1068-h1127 and DV3/OG as in the 12-08 FINAL table. Hypothesis: matches TD on pin pads (352/304), recovers cartpole to ~820, DMC within noise of the recipe.
  - 12-14 DONE (all 22 at 4M, archived). Mean 3.5-4M, TD+IS vs our agent / TD: pin pad four 345 vs 346/352, five 298 vs 290/304, six 200 vs 47/110 (b42), cartpole 770 vs 819/718, cheetah 717 vs 703/719, hopper 284 vs 323/424. Mean % of max 69% (ours 61%, TD 66%, DV3 55%, OG 50%). Verdict: IS keeps the pin pad six gain, halves the cartpole loss, but loses TD's hopper gain (TD hopper n=4 only). Figure collapse_figs/misc/paper_vs_ours_only_rec_td_tdis_dv3_og.png.
- 12-14 **FINALS** (plan: docs/FINALS_PLAN.md; user away until 2027-01-12, full supervision autonomy). Arms: ours = TD+IS recipe (`... pubmatch replay_mgrtd replay_is06`), Director (DreamerV3 backbone) = `director director_og pubmatch`, DreamerV3 = `dreamerv3 pubmatch`, plus Director paper curves (digitized). Phase 1 = array **4872823** (sbatch/finals_params.txt, h1386-h1535, seeds 0-4, `%4` A100, `RUN_ENVS=4 DMC_PROPRIO=False`), in order: ant maze M/L/XL (ours, og, dv3), Breakout + Montezuma 50M (`dir_atari` = 64x64 as in Director), Crafter, pixel DMC reacher hard / pendulum swingup / quadruped run / walker run. Phase 2 = array **4872824** (sbatch/finals_seeds59_params.txt, h1536-h1745, seeds 5-9 on all non-Atari tasks + the 6 old tasks), `afterany:4872823`. Smoke-tested all env types x arms on intel first (all reached training). Hypothesis: ours >= og on all tasks and clearly ahead on ant maze L/XL, Montezuma and pendulum swingup (paper Director at 4M: XL 10, pendulum 5); dv3 near 0 on ant maze L/XL. Atari speed unmeasured (est. ~4 days/run).
- 12-15 **FINALS phase 3 = RSS Stage-2 promises**, array **4872875** (sbatch/finals_rss_params.txt, h1746-h2005), afterany:4872824, %8, `RUN_ENVS=4 DMC_PROPRIO=False`. A (rows 0-89): 10-seed ladder, seeds 5-9 of W (`director_og wkr_ent_fixed wkr_v3 pubmatch wkr_lr4e5` = paper W lr), G (+ goal_hold_*), US-SOM (+ goal_som_line goal_even) on the 6 RSS tasks. B (90-109): evenness on Reacher Hard, US-SOM vs G+SOM (no goal_even), seeds 0-9. C (110-259): W leave-one-out, seeds 0-4: W-eta (no wkr_ent_fixed) and new blocks wkr_v3_{noret,nocrit,noadv,noopt} (each = wkr_v3 minus one setting; config-verified, CPU-smoked). Compare C against W seeds 5-9 (same code), not the October e19xx seeds. Hypotheses: steps W, G, US-SOM significant on the aggregate at 10 seeds (IQM); evenness helps Reacher Hard; the W pin pad gain comes mostly from the fixed eta + no advantage normalization. Cheetah oracle manager NOT queued (needs design).
- 12-06 h1128-h1137 (array 4855736, sbatch/goalhold_b38_params.txt): matched flat DV3 on pin pad six to 6M, 5 seeds without (h1128-32) and 5 with replay_rew30 (h1133-37). Compare with recipe at 6M (3/5, mean 129 at 5.5-6M, h1063-67). Expected: plain DV3 stays 0/5; DV3 + rew30 >= 2/5. If DV3 + rew30 matches 3/5, our pin pad claim must be stated against plain replay only.
- 12-05 h1068-h1127 (array 4854753, sbatch/goalhold_b37_params.txt): the two Stage-2 confound controls promised in the RSS abstract (27_RSS-paper Sec. VI), 6 tasks x 5 seeds each, 4M.
  - A, h1068-72/78-82/... (first 5 of each task block): G at Director's worker lr, `goal_hold_* + wkr_lr4e5` (d8 used 1e-4). Separates the goal-ending rule from the lr change bundled into G. Compare with d8 (h06xx) and V (e19xx, lr 4e-5). Expected: most of G's +8% survives.
  - B (second 5 of each task block): G + SOM without evenness, `goal_som_line` without `goal_even`. Separates order from evenness on the G base. Compare with d8 and usn. Expected: close to usn on cheetah (the order carries the cheetah gain on the W base); hopper is where they may differ.
  - **12-08 FINAL (all 60 done, archived; late 3.5-4M, 5 seeds; rec = G+US-SOM h0875-87/h08xx, d8 = G alone):**
    cartpole rec 819 / d8 801 / A 754 / B 793; cheetah 703 / 654 / 604 / 680; hopper 299 / 277 / 334 / 306;
    pin pad four 346 / 348 / 350 / 353; five 290 / 302 / 296 / 245 (one B seed never crossed); six solved 2/5 / 1/5 / 0/5 / 0/5.
    Worker lr (A vs d8): 1e-4 is better on DMC (cartpole -47, cheetah -50 at 4e-5); A vs rec p=.03 cartpole, p=.008 cheetah. So part of G's DMC gain over V is the lr, not the ending rule.
    Ordering alone (B vs d8): cheetah +27, cartpole -8. Evenness (rec vs B): cheetah +23 (p=.10), cartpole +25 (p=.37), pin pad six 2/5 vs 0/5 (discovery noise, see 12-07 discovery entry). No arm differs on hopper (sd ~90).
  - **12-07 pin pad interim (late 3.5-4M, 5 seeds, vs d8):** A (old lr): four 350 vs 348 (p=.84), five 296 vs 302 (p=.48), six 0/5 vs 1/5. B (G+SOM, no evenness): four 353 (p=.70), five 245 +- 137 (one seed never crossed 50; p=.79), six 0/5. No pin pad difference; DMC running.
  - **12-01 abstain manager + time-spread exploration: h0978-h0997 (array 4850466, sbatch/goalhold_b32_params.txt, commit 2ff301b), seed-major, pin pad six + cheetah x 5 seeds each.** (a) `mgr_abstain`: manager skill head (8 rows x 9 classes); class 0 keeps that row of the CURRENT state's code (goal-encoder argmax), classes 1-8 pick as usual; the manager also sees the current state's code; normal decoder decodes the merged code; worker reward and reach test unchanged; no sparsity penalty. Log `goal/abstain_frac` (1/9 at init). Hypothesis: grounding goals in the current state's code gives more goal reuse and helps cheetah. (b) `mgr_expl_win4`: goal-AE exploration reward max-pooled over +-4 steps (imagination and replay), so states around a novel event (on a pad, not just its edge) count as novel. Hypothesis: more pin pad six seeds find the sequence. Compare with the recipe (h0875/78/81/84/87; cheetah 703).
  - **12-01 oracle-manager test (tools/oracle_manager.py, CPU, results in /work/.../oracle_manager/results.json):** scripted manager issues the next correct pad's goal (most frequent goal code of real on-pad states, decoded) to the trained 4M worker in the real env, 10 episodes. Failed seeds h0884 and h0934 (h0875's worker continued with a fresh manager) score 163 / 170 with the oracle vs 0 with their own manager: there the manager is the bottleneck. h0875/h0878/h0937 stay ~0, but the test also fails on the solved seeds (h0881/h0887/h0933 score 0 under the oracle: the worker crosses pad 3 on the way to pad 5), so those are inconclusive. Own managers hold goals ~3 steps and end ~88% of holds by reaching them: the worker is trained on near goals, so a distant pad goal is out of its range. A waypoint oracle (goals 4-8 steps ahead) reaches 4-6 pads but only ~15% of the solved seeds' own return; a weak positive control.

- 12-16 finals fix: ant maze runs OOM at ~3.6M steps (replay kept in RAM without eviction, ~36 KB/step, 128G limit; h1388 died at 3.68M). Pending ant maze rows (0-44) raised to 180G; h1388 resumed as job **4874903** (same RUN_DIR, 180G); h1390/h1392 etc. will be resumed the same way when they hit it. Phase-1 throttle %3 while a fix job runs (keeps 4 A100s). Also: rows 0/1/3 were preempted 12-15 11:20 and requeued; our rows 1,3,7-14 held so og ant maze (h1401-03) runs before our remaining seeds (user, 12-15)
- 12-16 **h2006-h2007 ant maze size test** (array **4875829**, sbatch/finals_size_params.txt, maze M s0, 180G): new block `dir_size` = TF Director's model size (rssm 1024/1024, 32x32 stoch, cnn depth 64, 512-wide heads; batch stays pubmatch 16x64). h2006 = ours + dir_size, h2007 = og + dir_size. Why: at size6m both og (h1401, full 4M) and ours (h1388 XL, h1392 M to 3.7M) scored 0 on ant maze with only ~7-10 cells visited/episode, vs paper Director M ~950 at 4M. User rule (12-15): run this only if both score nothing. Hypothesis: the 8-channel CNN can't use the first-person wall colours; at Director size og starts scoring by ~2.5M. To make room within 4 A100s: phase-1 throttle %1, og rows 17/18 (h1403 XL s0, h1404 M s1) requeued to resume later.
- 12-16 **h2008-h2021 FIX TESTS** (array **4877226**, sbatch/fixtest_params.txt, %1 -> raise as GPUs free; 180G; seed 0). Ant maze bug hunt (independent agent + me): env path identical to TF Director. Fixes, each opt-in + unit-tested: fix_wkr_entnorm (worker entropy controller divided bounded_normal's per-element range by L again; affects og only), fix_loconav_onecam (camera fed twice), fix_wkr_minstd (0.03 as Director), fix_wkr_backprop (Director trains the continuous worker by backprop through the WM, ours REINFORCE-only; gradient routed to the worker only, test_wkr_backprop_routing.py), goal_reach_off. Rows on maze M: h2008 og+bp+entnorm (Director-faithful), h2009 og+bp, h2010 og+entnorm, h2011 W+bp (paper's fixed-entropy worker x backprop), h2012 ours+bp, h2013 ours+reach off, h2014 og+onecam, h2015 og+minstd, h2016 og+all, h2017 ours+bp+onecam+minstd; cheetah controls h2018 og, h2019 og+bp+entnorm, h2020 W+bp, h2021 W. Baselines: h1401 og M = 0, h1392 ours M = 0 (4M). Hypothesis: backprop is the main fix (coverage up from ~8 cells, first scores by ~2.5M); with backprop the adaptive (fixed-norm) entropy beats the fixed 3e-4 bonus because pathwise gradients shrink action std. Main phase-1 array fully held meanwhile.
- 12-16 late: h2008-h2021 CANCELLED (user). Finals queue (phases 1-3) cancelled pending the fix verdict. Fixes now DEFAULT (user: "just fix, no test"): worker entropy normalization (worker_actent_fix_perelem True), ant camera once (env.loconav.ego_obs False), worker minstd 0.03 for all HRL arms (director block; flat DreamerV3 keeps 0.1). Only fix_wkr_backprop stays opt-in.
- 12-16 **h2022-h2029 FIX TEST 2** (array **4877251**, sbatch/fixtest2_params.txt, small model, new defaults): maze M s0/s1: og+bp (h2022/h2024, = faithful Director), ours+bp (h2023/h2025), ours+bp with automatic (fixed) entropy instead of wkr_ent_fixed (h2026/h2027); cheetah s0: ours+bp (h2028) vs ours (h2029). Questions: does backprop make ant maze work (paper Director M ~950, ~3/5 seeds); does the paper's fixed worker entropy still help once the worker trains by backprop; does backprop hurt a working task. Old baselines h1401/h1392 = 0.
- 12-17 RESULT fix test 2: backprop worker does NOT fix ant maze. og+bp h2022/h2024 0 score at 4M, coverage 2-3 cells (< random 4). ours+bp scored early (h2026 21 eps, best 1747; h2025 615; h2023 136) before 1.5M, then stopped; coverage falls 14-16 -> 7-9 cells. Cheetah ours: bp 289 vs trial-and-error 651 (old same-config h1251-h1259 = 717). => fix_wkr_backprop stays opt-in. Worker minstd default REVERTED to 0.1 (user, 12-17): 0.03 cost ~9% on cheetah. Plot: collapse_figs/misc/antmaze_m_fixtest.png (tools/collapse_study/plot_antmaze_fixtest.py).
- 12-17 **h2030-h2045 MANAGER HORIZON TEST** (array **4878530**, sbatch/hz_params.txt, user): our agent, finals recipe incl. TD-PER (director_og wkr_ent_fixed wkr_v3 goal_som_line goal_even goal_hold_* pubmatch replay_mgrtd replay_is06), minstd 0.1, no backprop; 4 seeds x {manager horizon ~100 env steps (default) vs ~800 (mgr_h800)}; ant maze S (h2030-h2037) first, then M (h2038-h2045); 4M steps, 90G, %8. Question: does Director's ~800-step manager horizon make ant maze work for us. Known confound: ant flips onto its back ~100-300 steps into each episode after ~1M (no termination on flip, as TF Director)..
  - **12-19 Maze S result (4M):** horizon 800 solves 4/4 (last-10% mean 2190-2546, 33-40 of last 40 episodes reach the goal; paper Director ~2160); horizon 100 solves 0/4 (best single episodes 596-1615, last 40 all 0). 800 already wins under the fixed rule (needs +3 of 8) whatever Maze M does. 7/8 runs OOMed at 90G near 3.8M and resumed at 125-179G; gpu23 GPU-less node cost ~6h queue. Maze M h2038-h2045 started 12-19.
  - **12-20 Maze M result + DECISION (4M, watcher 14:07):** horizon 800 solves 2/4 Maze M (last-10% mean: h2042 2328, h2044 1876; h2043 76 but reaches the goal in 17 of its last 40 episodes, so it is late rather than dead; h2045 0); horizon 100 solves 0/4 (all 0). Total solved 800: 6/8, 100: 0/8 -> **horizon 800 is the new default for ours** (mgr_h800). og Maze M (h3120-h3124) 0/5 and dv3 Maze M 0. Paper Director: Maze M ~950 at 3.9M, so our two solving seeds beat it. Watcher submitted ours arrays 4884587-91 (h3185-h3260, all with mgr_h800) and released og Maze L/XL (4878858). h2042 replay+ckpt+config copied to jumpy_data_src/loconav_ant_maze_m/.
  - **12-28 ours_old done (4884591, h3231-h3260, 5 seeds, 4M, last-40 mean):** cartpole ours 769 vs og 707; cheetah ours **712** vs og 490 (every ours seed 665-759 > every og seed 439-525); hopper_hop ours 352 vs og 323 (seeds 201-447 vs 220-366); pin pad four 348, five 296, six 47 (only s4 h3255 learned, 236; 4M is short for six, earlier 6M runs got 3/5). No og pin pad rows in the finals. Maze so far (h800): M 2/5 solved (h2042, h2044; h3185 0), L s0 h3186 936 (22/40 hits), L s3/s4 0, XL s0 0 at 7.4M (requeued), XL s2 one hit (1123).
  - **12-31 ours_rest done (4884589, h3196-h3220, 5 seeds, 4M, last-40 mean), ours vs og:** pendulum **809** vs 475 (ours seeds 795-833; og had 2 seeds at 0), quadruped 543 vs 466, walker 630 vs 572, reacher 786 vs 787 (tie), crafter 3.6 vs 4. **og Maze L 0/5 (h3125-h3133 odd), og Maze XL 0/4 done (8M), s4 pending.** ours_mazelxl 7 rows and ours_atari wait behind og_atari, which holds all 8 A100s.
  - **01-02 og Atari done (4882351-60, 200M frames, last-40):** Breakout 223/299/248/248/28 (mean 209; s4 fell from ~350 late), Montezuma 0/400/452/410/0 (mean 252; s0 and s4 fell from 2500 to 0 late). **ours Maze L done: 1/5** (s0 h3186 936, 22/40 hit; s1-s4 0). **ours XL s0 (h3187) 0 at 8M**; XL s2 h3191 at 7.46M scores 182 (12/40 hit); s1, s3, s4 running. A100 memory cap 1T: requeued ours Montezuma s0 (4884590_1) at 90G so XL s4 could start.
  - **01-02 16:48 ours Maze XL s2 (h3191) SOLVED at 8M: last-40 1300, 32/40 hit** (first ours/og XL solve). XL s3 (h3193) 0 at 8M. ours XL so far 1/3 done (s1 h3189 at 4.7M, s4 h3195 at 7.8M, both 0). og XL s4 at 6.1M, 0. Released held ours_atari _4,_5 into the two freed A100s.
  - **01-03 04:48 og Maze XL final 0/5** (s4 h3134 0 at 8M). **dv3 mazes final: 0 on all 30 runs** (M/L/XL x seeds 0-9, h3050-h3064 + dv3_maze). ours XL s4 (h3195) 0; ours XL 1/4 done, s1 h3189 at 6.4M. All maze rows except h3189 finished; released the last held ours_atari rows (_7-9).
- 12-19 **og Maze M fails; ant-flip diagnosis; h3261-h3262 TF DIRECTOR REFERENCE** (jobs 4883427/4883428, gpu-p100, code/director/run_director_antmaze.sbatch, `--configs loconav`, seeds 0/1, 4M). og Maze M h3121-h3124 finished 4M with score 0 in every episode (paper Director first scores at 1.8-2.4M). Replay `walker_world_zaxis[2]<0` (ant on its back) by eighth of run: h3121 .07 .20 .48 .66 .92 .98 .98 .96, h3123 .08 .42 .78 .93 .95 .84 .93 .93; coverage peaks ~1M then halves. Our env code and loconav settings match TF Director's (repeat 1, no termination, ratio 64, batch 16x64). Physics version ruled out: rl_env has mujoco 2.3.6, ours 3.8.0, and random bang-bang actions held 10 steps flip the ant in both (fraction of 3000 steps on its back, 4 episodes: 3.8.0 .73 .79 .84 .48, 2.3.6 .31 .79 .78 .87; finals_diag/flip_random.py). Hypothesis: the original also flips here and so would not solve M either; if it does solve M, our implementation differs. TF Director needed 8.5 days for 4M on V100, so first answer (flip by ~1.5M) ~12-24.
  - **12-23 TF reference at ~0.45M steps (452 episodes each):** no goal reached yet (expected: paper first scores at 1.8-2.4M). Flipped fraction per eighth of the episodes so far: h3261 s0 0-0.04 (stays upright); **h3262 s1 0 0 0 0 0 .35 .73 .52 -> the original TF Director also ends up on its back in this env**, at a similar point to our og (h3121 .07/.20 in its first two 0.5M eighths). So flipping is not specific to our JAX port. Next check ~12-27 (~1.5M).
  - **12-27 TF reference at ~2.75M steps: original TF Director SOLVES Maze M on both seeds.** First goal hit s0 1.15M / s1 1.76M; mean per 0.25M bin s0 1.75:251 2.0:1232 2.25:1819 2.5:1144, s1 1.75:221 2.0:482 2.25:995 2.5:1976 2.75:1246; last 40 episodes s0 677 (12/40 hit), s1 1930 (37/40 hit). h3262 learned despite flipping 35-73% early on. **Our JAX og port scored 0 on all 5 Maze M seeds at 4M (h3120-h3124)**, so our og baseline is weaker than the original on Maze M: a port gap to explain before the paper (ours h800: 2/5 solved). Runs continue to 4M+ (self-requeue).
  - **12-30 TF s1 (h3262) finished at 3.99M: last 40 episodes 2233, 36/40 hit**; 0.25M bins 3.0:1491 3.25:2066 3.5:1435 3.75:2258. Solved and stable. **s0 (h3261) finished at 4.00M: last 40 episodes 2436, 39/40 hit**; bins 3.0:1408 3.25:767 3.5:1969 3.75:2309. Original TF Director solves Maze M on 2/2 seeds; our JAX og 0/5, ours h800 2/5.
- 12-17 **h3000-h3260 FINALS RELAUNCH (Christmas break)**, plan and array table in docs/FINALS_PLAN.md. DreamerV3 on V100: arrays 4878842-45 (h3000-h3119); Director on A100: 4878855-58 (h3120-h3184; maze L/XL held until M is solved); ours h3185-h3260 submitted by the cron watcher once array 4878530 decides the manager horizon (800 if it solves >= 3 more of 8 runs than 100). Frozen code dreamerv3_finals@c9b722d. Maze XL at 8M (`steps8m`). Hypotheses: ours > Director backbone and DV3 on ant mazes; DV3 ~0 there.
  - 12-18 11:45: **paper-1 macro-size comparison** (`stage2 --M`, guess only, on the same 80% split; out paper1/msize/M{1,2,4,16,128}; jobs 4879704-23, launcher sbatch/submit_paper1_msize.sh). Same model and training as stage 3 with M = 1, 2, 4, 16 and 128 cosine coefficients (128 = lossless at every length; also the exact-action reference for the blur figure). Expected: error falls with M and levels off; M=8 close to lossless up to ~32 steps. No pass mark: a description, not a test. Seed data runs done: h2238/h2242 cartpole (~850), h2239 pin pad s2 (350). SLURM controller was down ~11:30-11:45; running jobs unaffected.
  - 12-18 22:00: **all seed data runs done** (2M steps; breakout 16M frames): h2235 pin pad s1 380, h2239 s2 350 (s0 380); h2238/h2242 cartpole ~850 (s0 ~869); h2236/h2240 crafter 5.1/4.1 (s0 4.8); h2237/h2241 breakout 189/381 (s0 ~170). **h2234 Ant Maze done** (3M, 15h): score ~2000 (goal reached, then +1 per step). Each run now goes through one chain (`sbatch/submit_paper1_seed.sh`: stage 0 probes -> replay states + random 80/20 split -> stage 2+3 guess -> stage 4 spread; out paper1/seeds/TAG, jobs listed in paper1/seeds/jobs.txt, 4882731-66). Same settings and pass marks as seed 0.
  - 12-18: 11 of 20 macro-size jobs and 3 earlier ones failed at start with "no visible GPU" on otherwise working P100 nodes (02, 03, 08, 14); `run_paper1_stage.sbatch` now checks for the GPU and requeues itself elsewhere (max 3). Failed macro-size jobs resubmitted (4882717-25).
  - **12-19 00:15 results, chains + macro size** (all jobs done; pass marks unchanged).
    - Stage 4 lengths passed (of 14): **Ant Maze 14** (new, h2234); pin pad 14/14/14 (seeds 0/1/2); crafter 14/14/14; breakout 9/12/14 (misses only at L=16-64); cartpole 13/11/12 (misses: L=1 in all seeds, slightly too cautious, plus L=2 or 64). Uncertainty is honest in 4 of 5 games on every seed; cartpole's L=1 miss is systematic.
    - Stage 2/3 guess mark (<= 1.05x stepped WM, L<=8): passes on every seed in ant maze (max 0.93), pin pad, crafter, breakout (s1 1.04). **Cartpole seeds 1 and 2 FAIL on cart position** (s1 exact actions 1.09 at L=1; s2 1.15-1.21 exact and 1.17-1.20 macro at L=1-4; errors are 3-4 mm against 2 mm for seed 0), pole angle passes (0.72-0.96). Seed 0 passed.
    - Macro size (probe error / stepped WM, seed 0, 80% split): more coefficients help up to ~8 and then stop: pin pad at L=128 M1 .54, M2 .64, M4 .28, M8 .18, M16 .16, M128 .13; breakout at 128: 2.11/1.53/1.29/1.09/1.01/0.92; cartpole at 8: 5.68/2.78/1.43/0.76/0.76/0.76 (M=1 and 2 lose the pole). Crafter barely depends on M (.85 -> .80 at 128): its future is mostly outside the agent's control. Lossless M=128 is worse at L=1 in breakout (1.14), i.e. the long input costs a little at short lengths. M=8 is within ~0.05 of lossless everywhere except breakout L=128 (1.09 vs 0.92).
  - **12-19 00:50 first H-JEPA-style figures** (`stage_fig.py` + `stage_fig_plot.py`, jobs 4883079-83, out paper1/fig/fig_ENV_ex{0,1,2}.png; seed 0; examples by fixed rule). Display decoder = WM decoder fine-tuned 20k steps on (real state | lossless M=128 jump | M=8 jump) -> real frame, one prediction per jump, full z probabilities, no sampling. What the pictures show: **pin pad** = the clearest case: at 128 steps the M=8 macro leaves the agent's square and the lit pad blurred where the lossless jump is sharp (moving-pixel error 0.0096 vs 0.0057); **crafter** = player and status bar stay sharp, terrain not yet in view blurs from 32 steps for both jumps (lossless ~ macro: the blur is the world, not the macro); **breakout** = paddle blurs from 32 steps for both, ball never drawn (known); **cartpole** = pole stays sharp to 64, macro worse than lossless from 32; **ant maze** = position right even at 128 steps, but the 64x64 decoder never draws the legs, not even from the real state, so the H-JEPA leg-pose contrast cannot be shown in pictures here (would need the probe numbers, or a larger image). Caveats: fine-tuning makes the real-state pictures a little worse (breakout val error rose 0.00039 -> 0.00054 over training; pin pad real 1e-5 -> 5e-4), the moving-pixel curve is noisy, 3 examples per game, 1 seed.
  - **12-19 Breakout figure rerun** (job 4884201, out paper1/fig_v2): the display decoder now keeps whichever step has the best held-out score, the untouched decoder included (Breakout's val got worse from the first check, 0.00039 -> 0.00054). Other games' val was flat or improving, so they are not rerun.
  - **12-20 Breakout figure fixed** (4884201): the untouched decoder scored best on held-out frames, so it was kept. Real-state picture error at 128 steps fell from 0.0097 to 0.0041. The jumps look the same as before: the paddle smears from 32 steps. All four games' figures are now in the artifact (version 1797727672-e807).
  - **12-20 chain-of-macros figure** (jobs 4884909-13, out paper1/fig_v3; reruns the single-jump figure too): four M=8 macros of 8, 16, 32 and 64 steps in a row, each starting from the last jump's guess (z = most likely class). It is compared with one jump of the same total length (8, 24, 56, 120 steps) and the real frame. Question: does chaining short macros keep more detail than one long jump, or do the errors pile up? The jump model was never trained on its own outputs, so the chain may drift.
  - **12-21 chain result** (fig_v3): moving-pixel error, chain vs one jump, at 8/24/56/120 steps. Pin pad .0074/.0074, .0078/.0075, .0121/.0130, .0077/.0100. Cartpole .0012/.0012, .0012/.0011, .0020/.0028, **.0073/.0049**. Crafter equal throughout. Breakout chain a little better at 56-120. Ant Maze equal, chain .0086 vs .0093 at 120. Reading: chaining four macros does not pile up errors, even though the jump model never saw its own outputs. The exception is Cartpole at 120 steps: the pole angle drifts (visible in the picture). One seed, 512 starts.
  - **12-23 Ant Maze seeds 1 and 2** h2243 (4889247) / h2244 (4889248), P100, the h2234 recipe (3M steps, overhead camera, explore 0.5) with --seed 1 / 2. They give the Ant Maze world model 3 seeds like the other games. When they finish: stage0 + split + stage2 + stage4c via submit_paper1_seed.sh. Keep their replay.
  - **12-24 Ant Maze seeds done**: h2243 2149, h2244 2118 at 3M (h2234: ~2000). Stage 0-4 chain launched on both (paper1/seeds/antmaze_s1, _s2; job ids in seeds/jobs.txt).
  - **12-24 Ant Maze seeds 1-2 results**: guess mark (jump_soft_z / stepping, L<=8, must be <=1.05) passes on all three seeds: raw .95/.97/.98, macro .93/.95/1.00. Macro at 128 steps: .42/.30/.51 of stepping's error. Stage 4 (held-out spread) lengths passed: **14, 14, 7**. Seed 2 fails at L=16-128: coverage is fine (.63-.65) but mean (err/sigma)^2 is 1.29-1.47, too big. A few large misses the spread does not expect, the same pattern as Breakout seed 0. Ant Maze is now 3 seeds like the other games.
  - **12-30 paper draft started**: code/27_ICML-jumpy-paper/ (main.tex, build.sh, local git only, no remote). Plain two-column layout until the ICML 2027 style is available. Done: abstract, method, all results so far, 3 figures, limitations. Open: intro, related work, loss equations, 3-seed result table with CIs.
