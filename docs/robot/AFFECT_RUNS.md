# Affect plan — run log (AFFECT_PLAN.md)

Analysis code and human data: `code/rutledge_rl/stovol/`. Env: `embodied/envs/stovol.py`,
config block `stovol`, launcher `sbatch/run_stovol.sbatch` (train → eval on the
participants' exact blocks → model-agnostic analysis in `$RUN_DIR/agent_eval.json`).

Reference episode score (50 trials, reward −(err/30)²): ideal observer −4.9,
constant prediction −46.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| — | 4835550 (intel, CPU) | GRU population pilot: H ∈ {2,4,8,32} × hidden noise {0,.1,.3,.6} × 6 seeds, trained only to predict | small or noisy predictors depart from the ideal observer like humans: weak effects, wrong-sign subgroups | at least one bound gives 3–4× weaker effects | H 2/4/8 done: test loss ≈ best fixed learning rate (≈0.099/trial vs ideal 0.096). Noise-free nets have near-flat lr (≈0.5; sto ≈0, vol +0.02 to +0.14). Hidden noise or response noise turns vol negative. The nets have not learned to adapt in 4000 steps → training curve 4835596 |
| e45003 | 4835558 (V100) | DreamerV3 `stovol` default (size1m, free nats 1), seed 0, 3e5 steps | the agent learns the task (score near −5); first look at its learning-rate pattern | score −5 to −8 | eval −5.7 (sampled actions, action sd ≈ 4.5 bag units ≈ human response noise). Greedy re-eval: loss on the task sequences 0.092 vs ideal 0.077. It behaves like a slow delta rule (lr 0.15–0.27), losing most in volatile blocks: under-adapting, not adaptive. `agent.eval_greedy` added (on in `stovol`) |
| e45004–e45006 | 4835593–4835595 (V100) | DreamerV3 `stovol`, seeds 0–2, 1.5e6 steps, greedy eval | longer training lifts the learning rate and adaptation | lr toward 0.5; adaptive gain > 0 | done, archived. Loss on the task sequences 0.080 / 0.080 / 0.095 (ideal 0.077, best fixed lr 0.079). Latent lr 0.15–0.33, below ideal everywhere. Vol effect +0.15 / +0.05 / +0.05, sto −0.02 / −0.01 / +0.07: volatility sensitivity without stochasticity sensitivity, the same order as the small GRUs |
| — | 4835596 (intel, array 0–7) | GRU training curves: H ∈ {4,8,32,64} × hidden noise {0,.3} × 4 seeds, snapshots 1k–60k steps; `gain` = share of the 3% ideal-vs-fixed gap captured | adaptation emerges late and only with enough capacity; noise caps it | gain rises with steps and H, lower with noise | done (`results/gru_curve/round1`, `figures/gru_curve_round1.png`). Noise-free: H32/64 reach the ideal observer (gain 0.93–0.96 by 1e4 steps); H8 0.85 at 6e4; H4 0.53 and still rising. Small or early nets pass through human-sized weak effects. Hidden noise 0.3 is far worse than a fixed lr (gain −3 to −37) and has wrong-sign vol: too strong a bound. Effects on the regression measure only, which is noise-biased → rerun with the latent measure |
| — | 4835732 (intel, array 0–8) | GRU curves round 2: H ∈ {3,4,6} × hidden noise {0,.03,.1} × 4 seeds, snapshots 1e4–1.5e5; adds the noise-robust latent measure | a mild bound (small H or light noise) at convergence gives the human ratio (sto ≈ 0.5×, vol ≈ 0.27× ideal) | some cell near the human ratio | done (`figures/gru_curve_round2.png`). Every bounded net gets volatility sensitivity first and stochasticity sensitivity last: H3 sto ≈ 0, vol +0.09 at 1.5e5; H4 −0.08 / +0.25; H6 −0.08 / +0.29. Hidden noise 0.03–0.1 freezes nets near sto ≈ 0, vol +0.02 to +0.06, and loss stays above the fixed-lr level. Humans have the opposite order (sto 0.5×, vol 0.27× ideal), so capacity, noise and training limits do not give the human pattern. **Negative result for the bounded-predictor account of target 2** |
| — | 4835741 (intel, array 0–3) | round-1 rerun of H ∈ {8,32} × noise {0,.3} with the latent measure | — | — | done (in round2) |
| — | 4835879 (intel, array 0–7) | "Life ecology": GRU H ∈ {32, 6} trained on log-uniform vol/sto ranges (vol [1,200], [4,200], [20,200]; sto [4,400]; plus vol [20,200] sto [16,100]), tested on the task | rival account: a Bayes observer whose prior rules out low volatility (vol ≥ 20) fits the human mean lr per block and the sto effect (−0.08), with vol +0.04. A learner raised in a volatile world should show the human pattern | H32 eco vol [20,200] near human means; eco [1,200] near ideal | **Done; supports the ecology account.** Last snapshot (60k), H32, latent rn0: vol [20,200] sto [16,100] lr .65 .68 .57 .64, sto −0.065, vol +0.050 (humans .64 .73 .55 .63, −0.096, +0.084), human order sto > vol relative to ideal; sto [4,400] gives sto −0.16, vol +0.06; vol [4,200] −0.19/+0.20; vol [1,200] −0.18/+0.32 (= ideal). H6 similar but weaker. Volatile-prior agents lose to best fixed lr (gain −0.07 to −0.67). `rutledge_rl/stovol/figures/gru_eco.png` |
| — | 4835914 (intel, array 0–63) | Population: 64 GRU H32, one world each (vol floor log-U [4,30], sto floor log-U [4,24], ceilings 200/100), floors from a copula with rho 0 (32) or 0.7 (32), 60k steps | target 4 circularity check: do sensitivities come out with human spread and r ≈ 0 when upbringings co-vary? | rho 0: r ≈ 0 by construction; rho 0.7: r ≈ 0 would support two separate signals; spread vs humans sd 0.18–0.20 | **Done; circularity confirmed, spread fails.** Each sensitivity is set by its own floor (r(vol floor, vol effect) −0.98, r(noise floor, sto effect) +0.95). Sensitivity r = −0.13 (rho 0) and −0.82 (rho 0.7), so human r ≈ 0 needs uncorrelated upbringings and is not evidence for two signals on its own. Means fine (sto −0.10..−0.11, vol +0.12; humans −0.10, +0.08), but sd 0.04–0.05 vs human excess-over-noise ≈ 0.16, and 0% wrong-sign vs 25–32%. Wider floors cannot give wrong signs (Bayes lr is monotone in noise and volatility). `figures/gru_pop.png` |

## New plan (2026-11-23): neuromodulated learner in a life world

Env `embodied/envs/spr_life.py` (Tojo's SPR arena, rl-sim2real 57e813fa, worktree
`code/robot/spr-rlsim2real`): energy drains (60 s at rest), the charger refills it and then
moves, face-to-face with the partner = mating (+1, 20 s refractory), falls and empty energy
are death, life ≤ 300 s; homeostatic reward 4·Δ(1−E)². Config `spr_life` (size12m, 12.5 Hz,
horizon 100 = 8 s), launcher `sbatch/run_spr_life.sbatch`. `move_per_min` = rate at which
the charger and the partner move on their own (the change-rate knob).
Scripted references (seed 0, 2 lives): random actions starve at ~27 s; a hand-coded
charger seeker lives 300 s with 12 charges in one life and starves in the other.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45007–e45008 | 4836699–4836700 (V100) | `spr_life`, move_per_min 0, seeds 0/1, 1e6 steps | Stage 2 learnability: Dreamer learns to find and use the charger | mean age → 300 s, ≥ 5 charges per life | **cancelled at 3.4e5 steps (7.5 h of sim life), archived. No charger found by either seed: life 29–33 s (random ≈ 27 s), 0 charges.** Finding the charger is a hard exploration problem at these settings |
| e45009–e45010 | 4836701–4836702 (V100) | same, move_per_min 2 | a moving charger is harder but learnable | slower, lower age than mv0 | cancelled at 3.4e5, archived; same as mv0 (life 29–33 s, 0 charges) |

**World v2 (Alex 11-23: "in my simulation, not Tojo's").** `embodied/envs/robot_life.py`:
our MuJoCo robot (fitted motors, balance learnt from scratch at 65 Hz) in a 2 × 2 m walled
square, with Tojo's charger / partner / delayed-detector idea re-implemented geometrically.
Energy as above; reward 10·Δ(1−E)², death −3, mating +1, plus 0.02 × the balance task's reward.
Config `robot robot_sim robot_life`, launcher `sbatch/run_robot_life.sbatch`. 1100 sim steps/s.
The Tojo-arena runs e45007–e45010 keep running only as a learnability reference (cancel was
blocked); world v1 is not used further.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45011–e45012 | 4836716–4836717 (V100) | `robot_life`, move 0, seeds 0/1, 3e6 steps (12.8 h of sim life) | the robot learns to balance, then to find the charger | balance within minutes; charges per life rising late | cancelled ~1 h in and archived: world had hand-coded detection; superseded by the vision world (e45020+) |
| e45013–e45014 | 4836718–4836719 (V100) | same, life_move_per_min 2 | moving charger slows it | fewer charges than move 0 | cancelled ~1 h in and archived: world had hand-coded detection; superseded by the vision world (e45020+) |
| e45015 | 4836720 (P100) | `robot_life` move 0, seed 0, **16 envs, train_ratio 128** | speed: e45011–14 run at ~30 env steps/s (policy 44 ms + 2 train steps of 37 ms per 4 env steps; V100 at 94%), 3e6 steps ≈ 28 h | ~4× faster, learning per step a bit slower | cancelled ~1 h in and archived: world had hand-coded detection; superseded by the vision world (e45020+) |
| e45016–e45017 | 4836721–4836722 (V100) | `robot_life` **easy**: energy0 1.0, drain 180 s, charger_r 0.15; 16 envs, ratio 128; seeds 0/1 | longer lives give room to stumble on the charger | first charges within 1e6 steps | cancelled ~1 h in and archived: world had hand-coded detection; superseded by the vision world (e45020+) |
| e45018 | 4836723 (V100) | easy + life_move_per_min 2 | — | fewer charges | cancelled ~1 h in and archived: world had hand-coded detection; superseded by the vision world (e45020+) |
| e45019 | 4836724 (V100) | easy, 16 envs, ratio 512 | ratio vs speed trade-off against e45016 | better per step, slower per hour | cancelled ~1 h in and archived: world had hand-coded detection; superseded by the vision world (e45020+) |

**World v3 (Alex 11-23: only the charger from Tojo, everything else ours, end-to-end active
vision, fewer features).** `robot_life.py` rewritten: our robot, walls, a red charger puck,
energy and charging; no partner, seasons, empty chargers, compass or detector. Senses:
wheels, tilt, energy, and a foveated camera, `fovea` 32 px crop at the `gaze` action's point
of a 96 px frame (70°, 15° down, on the body) plus `periphery` 32 px of the whole frame.
CNN 3 stages, depth 32. Easy settings for learnability: energy0 1.0, drain 180 s, charger_r 0.15.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45020–e45021 | 4836725–4836726 (V100) | vision world easy, 16 envs, ratio 128, seeds 0/1, 3e6 steps | balance from scratch, then learning from pixels where the charger is | first charges within 1e6 steps | crashed at compile: GPU out of memory (6.25 GiB buffer; CNN kernel 5 / depth 32 with the reference conv). Rerun as e45024+ with kernel 3 / depth 16 |
| e45022–e45023 | 4836727–4836728 (V100) | same, ratio 512 | more replay per step helps a pixel world model | more charges per step, slower per hour | crashed likewise |
| e45024–e45025 | 4836733–4836734 (V100) | vision world easy, CNN kernel 3 / depth 16, 16 envs, ratio 128, seeds 0/1 | as e45020 | first charges within 1e6 steps | cancelled at 0.2–0.84e6 steps, archived: balance learnt (0.94), lives ~178 s = starvation, ≈0 charges (one in e45029). Superseded: balance reward removed (Alex 11-24) |
| e45026–e45027 | 4836735–4836736 (V100) | same, ratio 512 | as e45022 | — | cancelled at 0.2–0.84e6 steps, archived: balance learnt (0.94), lives ~178 s = starvation, ≈0 charges (one in e45029). Superseded: balance reward removed (Alex 11-24) |
| e45028–e45029 | 4836747–4836748 (V100) | as e45024 + `life_place_min 0` (a new charger can appear right by the robot) | e45024/25 at 4e5 steps: balance learnt (balance reward 0.9), lives ~175 s = starvation, **0 charges**: a robot that balances in place never meets a charger placed ≥ 0.5 m away | chance charges early, then approach learnt from pixels | cancelled at 0.2–0.84e6 steps, archived: balance learnt (0.94), lives ~178 s = starvation, ≈0 charges (one in e45029). Superseded: balance reward removed (Alex 11-24) |

**No balance reward (Alex 11-24: balancing must emerge from the need to navigate).** `life_balance 0`,
no bumper cost / fear critic; energy is the only reward. Figure of the previous round:
`docs/figs/robot_life_vision_1124.png`.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45030–e45031 | 4836766–4836767 (V100) | vision world, energy-only reward, energy0 1.0, drain 120 s, charger_r 0.15, `life_place_min 0`, 16 envs, ratio 128, seeds 0/1 | chance charges near the robot teach it what a charger looks like and that standing on it helps; driving (and balancing to drive) follows | first charges early, charges per life rising | done, 3e6 steps. **Charging emerged from pixels**: first charges ~0.4–1.5e6, by 3e6 every life lasts the full 300 s with 21–36 charges. Mean tilt +0.7 ± 6° (one seed leans on the front bumper, one on the back): it drives on a bumper, not balanced |
| e45032–e45033 | 4836768–4836769 (V100) | same, `life_place_min 0.5` | without chance charges, discovery is much rarer | fewer charges than e45030–31 | done. Same: full 300 s lives, 21–39 charges per life, from ~1.1–2.2e6 steps; tilt −5 ± 0.5° (rides on the back bumper). Chance charges near the robot only sped discovery a little |
| e45034–e45035 | 4836770–4836771 (V100) | as e45030–31 + **impact pain** (`cost_obs`, `pain_mode impact`: sudden change of tilt rate, i.e. hitting a bumper, not resting on it) through the fear critic, weight 1 (Alex 11-24: "at least the inertia pain") | pain from crashes, not a balance reward, makes staying up worth learning, which then makes driving to chargers possible | upright more of the time than e45030–31, charges earlier | done. Charging emerged (≈35–40 charges per life at 2–2.5e6 in one seed, 7–25 in the other with a late dip); tilt −4°: impact pain did not make it balance. **No balancing emerged in any arm**: driving on a bumper is good enough in this arena |

Figure: `docs/figs/robot_life_energy_only_1124.png`.

**Spare-time pleasures (Alex 11-25).** Hunger dominates; balancing and curiosity pay only when fed.
Env reward = 10·Δ(1−E)² + death + `life_balance`·E²·balance-score. Agent adds curiosity in
imagination: Plan2Explore disagreement of a 5-member ensemble predicting the next stoch from
(feat, action), normalised by its running mean, × `curious.weight` × sat², where `sat` is a head
predicting energy from the latent (`dreamerv3/curious.py`). Impact pain via the fear critic in all
arms. Per-step scale check: charging at E=0.5 ≈ +0.05, drain at E=0.8 ≈ −0.0005, a fed upright
step ≈ +0.002, an average-curiosity fed step ≈ +0.002. Common: energy0 1, drain 120 s,
charger_r 0.15, place_min 0.5, 16 envs, ratio 128, 3e6 steps.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45036–e45037 | 4837422–4837423 (V100) | balance 0.002 + curiosity 0.002 | when fed, the robot balances and explores; hunger still wins when hungry | charges like e45032–33, tilt near 0 between meals, more of the arena visited | cancelled 11-30 (setup under review: serotonin from value, fear critic) |
| e45038–e45039 | 4837424–4837425 (V100) | balance 0.002 only | balance as a spare-time pleasure is enough to get it up | upright between meals | done (3e6): **balance as a pleasure traps it**: mean tilt 1.0–1.7° (more upright than any energy-only run) but 0–4.6 charges per life, lives 114–240 s; IAS seed 2 (e45055) the same (2.9 charges). It stays up and starves |
| e45040–e45041 | 4837426–4837427 (V100) | curiosity 0.002 only | curiosity alone drives exploration, not balance | higher dist travelled, still on a bumper | cancelled 11-30 (setup under review: serotonin from value, fear critic) |

**Arena phases A–C (Alex 11-25).** `embodied/envs/arena.py`: 2 of our robots per 2 × 2 m world
(motors/carpet as robot_mujoco, upper-body collision shells so they push each other), one shared
learner for both bodies, foveated vision each, energy-only homeostatic reward + impact pain via the
fear critic (the recipe under which charging emerged, e45030–35). 16 slots = 8 worlds, stepped in
the main process (`run.driver_parallel False`). Config `robot robot_sim robot_life arena`.
A: one exclusive charger (charges only a lone occupant). B: A + `display` action (3 → body RGB).
C: `charger joint`, two pads 0.35 m apart that charge only while both are occupied; ± display.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45042–e45043 | 4837428–4837429 (P100) | A fight, seeds 0/1 | competition: charging still emerges; pushing / yielding appears; hungrier robot wins more | charges per life below single-robot, contested time falls with learning | cancelled 11-30 (setup under review: serotonin from value, fear critic) |
| e45044–e45045 | 4837430–4837431 (P100) | B fight + display | display comes to carry hunger/value and reduces contests | display decodable from energy beyond position | cancelled 11-30 (setup under review: serotonin from value, fear critic) |
| e45046–e45047 | 4837432–4837433 (P100) | C cooperative charger | coordination is learnable from energy alone | charges later than A, then rising | cancelled 11-30 (setup under review: serotonin from value, fear critic) |
| e45048–e45049 | 4837434–4837435 (P100) | C + display | display speeds coordination | earlier/higher charges than e45046–47 | cancelled 11-30 (setup under review: serotonin from value, fear critic) |

**IAS third seeds** (code snapshot `~/robot_runs/code_affect_1125`, launcher `run_affect_ias.sbatch`
there; IAS nearly full on 11-25, so these queue): e45050 A, e45051 B, e45052 C, e45053 C+display
(seed 2, IAS jobs 233260–233263); e45054 balance+curiosity, e45055 balance, e45056 curiosity
(seed 2, 233264–233266). Runs land in `ias:~/robot_runs/<name>_<time>/logdir`.

**Stage 1 pilot (act-time neuromodulators, `embodied/core/neuromod.py`).** Single-robot life world,
energy + impact pain, charger also moves on its own 2×/min (`life_move_per_min 2`), place_min 0.5.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45057 | 4837436 (V100) | neuromod on, rule `fixed` (temp 1, ach 1): the control with the same code path | — | baseline charges in a changing world | cancelled 11-30 (setup under review: serotonin from value, fear critic) |
| e45058 | 4837437 (V100) | rule `na`: log temp = 0.5 z(surprise) − 0.5 z(value trend) (Aston-Jones & Cohen) | more noise when surprised or losing value helps find a charger that moved | ≥ charges of e45057, faster recovery after moves | cancelled 11-30 (setup under review: serotonin from value, fear critic) |

Analysis tools: `tools/arena_rollout.py` (per-step record + mp4: overhead view, each robot's
periphery/fovea and energy), `tools/arena_analysis.py` (charges/min, contests, hungrier-wins,
both-on-pads, display→energy R²).

**Interim 11-25 18:00 JST.** IAS seeds finished (7 h on A5000; no checkpoints copied back, so no
videos from them): e45050 A fight 26 charges/life/robot at 3e6, e45051 B 23, e45052/53 C **0**,
e45054 balance+curiosity 0 (Saion seeds of that arm: 22–24), e45055 balance 2.9, e45056 curiosity
40. Phase C without a solo rate is never discovered (both robots must sit on pads at once by
chance): added a solo rate (a lone robot charges at 0.25×; both together at 1×).

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45059–e45060 | 4839762–4839763 (Saion V100) | C + `solo 0.25`, without / with display, seed 0 | solo charging makes chargers discoverable; then sharing pays 4× | charges early, then more both-on-pads time | cancelled 11-30 (setup under review: serotonin from value, fear critic) |
| e45061–e45064 | IAS 234371–234374 | same, seeds 1/2 (61, 62 no display; 63, 64 display) | — | — | queued |

**Balance always rewarded, charging dominant (Alex 11-25: fix the balance trap by not gating
balance but making charging worth much more).** `life_balance 0.002`, `life_balance_gate 0`
(ungated), `life_k 50` (5× the homeostatic reward), **`life_death 0`** (Alex 11-25: death costs only
the lost future reward; with homeostatic drive a robot can only die at E = 0, when the whole drive
cost is already paid, so there is no escape-by-dying incentive). Default death penalty is now 0 in
robot_life and arena. A fed upright step ≈ +0.002; one charge from E 0.5 → 1 ≈ +12.5.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45065–e45066 | IAS 234387–234388 | ungated balance, k 50, death 0, seeds 0/1 (IAS 234387–234388; first submission with death −10 cancelled before start) | with charging 5× and death 3× more costly, staying up and starving stops paying | charges near energy-only runs, tilt nearer 0 than they | queued |
| e45067–e45068 | IAS 234389–234390 | same + curiosity 0.002 | curiosity adds the exploration that finds chargers | more charges than e45065–66 | queued |

IAS launcher now also copies the latest checkpoint back (for videos).

**11-26 status.** Reward fix (ungated balance, k 50, death 0; e45065–68, IAS, ~2.9e6): without
curiosity both seeds charge again (18–25 charges/life, tilt 4–5°); with curiosity one seed 15, one 0.
Phase C with solo 0.25 (e45059–64): 4 of 6 seeds learn shared charging (18–76 charges per robot per
life; display seeds highest). Stage 1 pilot e45057–58 cancelled at 1.9e6 (0 charges in the moving-
charger world, old split vision).

**Latest world (retina + robots drawn with meshes in the robots' own cameras)**, for the talk videos:

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45069 | 4840064 (V100) | arena A fight, `vision retina`, `meshes spr_meshes_lo`, seed 0 | retina vision is enough to learn charging and to see the other robot | like e45042–43/e45050 | cancelled 11-30 (setup under review: serotonin from value, fear critic) |
| e45070 | 4840065 (V100) | arena C, solo 0.25, display, retina + meshes, seed 0 | as e45063 (76 charges) with the new vision | shared charging | cancelled 11-30 (setup under review: serotonin from value, fear critic) |
| e45071–e45072 | IAS (queued) | same, seed 1 (code snapshot code_affect_1126) | — | — | queued |

e45069–e45072 (latest world without faces/posture) cancelled within ~1 h, superseded by the step-3 round.

**Step 3: hand-coded baseline vs no modulation (11-26).** Latest world: retina vision, robots drawn
with meshes, each robot's face on its phone screen from its own feelings readout (`arena.faces`,
FaceHook; P = pleasure o + γΔO faded, A = Pearce–Hall |δ|, D = safety), posture pain 0.5 (leaning
past 3° hurts, up to the bumper), impact pain; energy-only reward. Both arms run the readout
(`agent.neuromod.enable`), so the "none" arm acts unmodulated (rule fixed) and is also the
proof-of-concept video. Baseline (`rule baseline`, `imag True`): NA = z(S − H[prior]) and value
trend → action temperature (0.5, 0.5); ACh = z(H[prior]) → posterior trust in [0.5, 1]; 5-HT =
safety → horizon ×[0.5, 1.5] in imagination; DA = value trend → drive gain ±0.15.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45073–e45084 | 4840079–4840090 | first launch | — | — | **all failed at the first train step: GPU out of memory (6.6 GiB buffer) with 48 px retina images; e45069/70 had failed the same way unnoticed.** Fixed with strided convs (`agent.{enc,dec}.simple.strided True`) |
| e45085–e45096 | 4840093, 4840095–4840105 (8 P100, 4 V100) | relaunch, strided convs; seeds 0–2 × {A none, A base, C none, C base} (e45085 A base s0, e45086 A none s0, e45087/88 C none/base s0, e45089–92 s1, e45093–96 s2) | the literature mapping helps a robot live with another robot (charges, fewer painful bumps, shared charging in C) | base ≥ none on charges/life and pain; differences larger in C | running (61 env steps/s on V100) |

**Interim 11-26 13:00 JST (1.5–2.5e6 steps).** Posture pain works: balance emerges in all 12 step-3
runs (mean tilt ≈ 0°, upright score 0.4–0.85; earlier runs rode a bumper). But **no charging yet**
(≈ 0 charges, lives 85–115 s = starvation), and no difference baseline vs none. Rollouts (e45086 A none
1.5e6; e45085 A base 2.5e6; faces visible on the phone screens in the video, robots meet face to face):
the learned gaze is pushed to the frame's edge (|gaze| > 0.9 in 15–56% of steps), so ~50–58% of the
retina image is black (outside the camera); the old split vision always showed the whole frame.
Fix: `arena.gaze_scale 0.5` (gaze point stays in the middle half).

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45097–e45100 | 4840886–4840889 (V100) | as e45085–96 seed 0 + `gaze_scale 0.5` | — | — | cancelled after 4 h (0.9e6, no charging; superseded by e45105–12); archived |
| e45101–e45104 | IAS 240124–240127 | same, seed 1 | — | — | cancelled while queued: superseded by e45105–12 |

**Behaviour analysis (rollouts e45085 base 2.5e6, e45086 none 1.5e6; `tools/arena_topdown.py`,
`docs/figs/arena_behaviour_1126.png`).** None: slow spin ~1 rad/s (10 turns/min), 0.04 m/s, 5–8 of 64
cells; gaze jumps ~0.55 per step (near random). Base: fast loops 2–4 rad/s (22–26 turns/min),
0.13–0.16 m/s; robots within 0.3 m 25 % of the time, 8–9 hits each; gaze lands on the floor within
~0.3 m (looks at its feet). Charger in view ~20 % (spinning past), never approached; starvation at
85–105 s. Likely causes: posture pain from 3° penalises the lean that driving forward needs, so
spinning in place is the painless way to move; the eye jitters / points off-frame.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45105–e45108 | 4841604–4841607 (V100) | A none, A base, C none, C base, seed 0; posture pain from **5°**; `gaze_scale 0.5`, `gaze_tau_s 0.08` (eye follows its target smoothly) | with driving no longer painful and a stable central eye, the robots drive to and use the charger while staying upright | charges by ~1.5e6, upright | queued/running |
| e45109–e45112 | IAS 240315–240318 | same, seed 1 (snapshot code_affect_1126c) | — | — | queued |

**Why no charging in step 3 — hypothesis checks (11-26 evening).** Metrics vs the split-vision A runs
that did learn (e45042/43, first charges 1.5–2.5e6):
- *Posture pain (supported).* Every charging run drove leaning on a bumper (upright ≈ 0.2). Step 3
  made exactly that painful: the fear critic's return is 0.3–0.9 against ≈ 0.01 in e45042/43 (30–90×),
  and the robots balance instead (upright 0.7–0.8) while charges stay ≈ 0.05/life through 2.5e6.
  The `none` arm drives its pain to ≈ 0.01 by 1.5e6 (it learned to balance) but still never feeds:
  driving while balancing is a much harder skill than riding a bumper.
- *Vision (not the difference).* Rendered the charger at 0.3/0.6/1.0/1.5 m (gaze central): red
  pixels in the agent's input 81/35/6/0 for the retina vs 59/35/6/0 for the old fovea. Retina is not
  worse when centred; in both the pad is a dot beyond ~1.2 m (flat 10 cm disc, camera 12 cm high).
  Off-centre gaze (base arm looking at its feet) does lose it.
- *Charger collision / pain from touching it:* ruled out — the pad is a ghost geom.
- *Baseline noise:* base arm drive entropy is lower than none (−1…0.2 vs 1–1.5), so the loops are
  not extra randomness; its pain stays high (fear ret 0.4–0.8) — it never learns to balance smoothly.
- *Exploration:* untested; curiosity arm and an HRL arm below.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45113–e45114 | IAS 240464–240465 (first submit 240349–52 failed: CODE unset) | A none, as e45109 (retina, meshes, faces, gaze fix) but **posture 0**, seeds 0/1 | without posture pain the bumper-riding gait returns and charging emerges as in e45042/43 | first charges by ~2e6 | queued |
| e45115–e45116 | IAS 240466–240467 | same + curiosity 0.002 (gated by energy) | curiosity speeds finding the charger | earlier first charges than e45113–14 | queued |
| e45117–e45118 | 4841747–4841748 (V100; IAS 240468–69 cancelled queued) | HRL **US-SOM + surprise, worker done cap 8** (main 02c8f19 blocks ported: `director director_og wkr_ent_fixed wkr_v3 goal_som_line goal_even goal_hold_reach goal_hold_done goal_hold_cap8 goal_hold_realsw mgr_surprise mgr_surprise_k2` + `arena_hrl_scale` = robot model size, ratio 128, 16 envs); posture 0, no faces, neuromod off; fear critic on the worker (new) | the manager's goals give directed exploration, so the charger is found earlier | first charges before the flat control e45121–22 | queued |
| e45119–e45120 | 4841749–4841750 (V100) | HRL **V** (fixed goal length 8): `director director_og wkr_ent_fixed wkr_v3 arena_hrl_scale`, same world | as above, simpler manager | — | queued |
| e45121–e45122 | 4841751–4841752 (P100) | flat control for the HRL arms: same world (posture 0, no faces, neuromod off) | — | as e45113–14 | queued |

HRL port (11-26, code snapshot code_affect_1126d on IAS and /work/.../affect_scratch): main's agent.py/rssm.py/hrl/ 3-way merged into the
robot tree (base 8be8287); worker gets a fear term mirroring the flat one (fear critic on plain features,
full horizon); manager gets no fear. Not ported: goal_dur_head/HiTS, fromto counter, pubmatch.

HRL + neuromodulators (11-26 night, code snapshot IAS code_affect_1127a): faces read the manager's
extrinsic value (denormalised) and the fear critic; act-time temperature/vigour/ACh on the worker;
matched imagination: worker temperature/vigour from the start state, 5-HT scales the continuation
for worker and manager. Smoke (IAS 240587, US-less done-cap-8 arm, baseline rule, faces, retina,
6000 steps): trains at 69 fps, no errors, nm/gamma_scale logged ≈ 1.0 (neutral early on).

**11-26 22:30 JST check.** Step 3 (e45085–96) at 2.75–3.0e6: still ≈ 0.0–0.2 charges/life in every arm, lives
90–120 s (starvation); finished ones archived. Gaze fix + posture from 5° (e45105–12, 1.1–2.0e6): same
(upright 0.55–0.69, fear ret high in most). Posture off (e45113–16, 0.8–1.1e6): upright back to 0.22–0.26 =
bumper gait as in e45042/43, fear ret ≈ 0.01; curiosity s0 0.49 charges/life at 0.93e6 (life 138 s).
HRL (e45117–20, 0.35–0.45e6): V 0.19/0.37 charges/life, lives 122/133 s — earliest charging of any arm so
far; US-SOM 0.03–0.09. Too early to call.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45123 | 4841910 (P100) | HRL V, seed 2 (as e45119–20) | third seed for the base pick | — | queued |
| e45124 | 4841911 (P100) | flat control, seed 2 (as e45121–22) | — | — | queued |
| e45125–e45126 | 4841912–4841913 (P100) | HRL worker done cap 8 without US-SOM/surprise, seeds 0/1 | separates goal holding from US-SOM+surprise (e45117–18) and fixed length (V) | between V and US-SOM | queued |

Step 3 e45085–96 all finished (3e6, no charging in any arm); all archived to the bucket.

**11-27 02:30 JST check.** **Charging is back with posture off + curiosity**: e45115 at 2.25e6 = 6.75 charges/life,
lives 275 s (upright 0.18, bumper gait). Its seed 1 (e45116) and posture off without curiosity (e45113–14, 2.6e6)
not yet. HRL V 0.27–0.56 charges/life at 1.2e6 (lives up to 143 s) and HRL robots balance without posture pain
(upright 0.62–0.68); US-SOM 0.1–0.2 at 0.95e6. Posture from 5° + gaze fix: no charging at 3e6 (e45109–12
done on IAS), so e45105–08 cancelled at 2e6 and archived.
e45115 is already the step-3 readout-only proof of concept (faces on, rule fixed) → video when it ends (IAS copies
the checkpoint at exit).

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45127–e45128 | 4841961–4841962 (V100) | posture off + curiosity 0.002, faces, readout only (rule fixed), seeds 2/3 | the recipe of e45115 holds across seeds | charging by ~2.5e6 in most seeds | cancelled 11-30 (setup under review: serotonin from value, fear critic) |
| e45129–e45130 | 4841963–4841964 (V100) | same + hand-coded baseline steering (step 4), seeds 0/1 | literature steering changes charging, pain, contests vs none | — | cancelled 11-30 (setup under review: serotonin from value, fear critic) |

**11-27 04:30 JST check.** Posture off, no curiosity (e45113–14) **done at 3e6 without charging** (0.1–0.2/life),
unlike e45042/43 in the older split-vision world. With curiosity both seeds charge (e45115 7.1, e45116 2.8 at
2.9e6, lives 291/214 s). So in the richer world (retina, meshes, gaze) curiosity is needed to find the charger.
HRL V 0.44–0.65 at 1.6e6 (lives 136–151 s), US-SOM 0.15–0.24 at 1.2e6, cap8 / flat controls early.
Video chain for e45115/16 set up (pull from IAS at exit → arena_rollout --feel → 3D + top-down).

**11-27 06:30 JST check.** HRL V 0.26–0.42 charges/life at 2e6 (not rising), US-SOM ≈ 0.1–0.2 at 1.5e6, cap8
0.12–0.19 at 0.6e6; flat no-curiosity controls ≈ 0.1 at 0.8e6. Curiosity seeds 2/3 (e45127–28) and baseline
steering (e45129–30) at 0.8e6: no charging yet; baseline lives shorter (74–82 s vs 106–115 s, upright 0.07–0.09):
vigour/noise drain energy faster early on. Videos of e45115/16: rollouts on IAS (243169–70; Saion P100 at cap),
render on Saion intel.

**11-27 08:30 JST — step 3 proof of concept (readout only) on e45115/16 at 3e6** (rollouts 150 s, IAS; videos
affect_scratch/roll/e4511{5,6}_*.mp4, top_*.mp4; figure docs/figs/feel_events_e4511{5,6}_1127.png via new
`tools/feel_events.py`). Robots roam the whole arena and charge 3 % of the time; e45116's robot 2 tops up
whenever near full ("snacks", 13 charges in 150 s), robot 1 waits until 25 %. Feelings around events (n = 26
charges, 24 hits, 6 meetings): arousal rises at a charge start (+0.75), pleasure dips right after it (the
pad jumps away when the charge ends: value falls), dominance falls at a hit (pain), arousal rises when meeting
the other robot. Readable but noisy; P's dip at the end of a meal is an artefact of the moving charger worth
noting in the talk.

**11-27 10:30 JST check.** Curiosity seed 2 (e45127) starts charging (0.52/life at 1.65e6, life 134 s); seed 3 not yet.
Baseline steering (e45129–30) still ≈ 0 at 1.65e6, lives 76–80 s. HRL V s0 0.82/life at 2.7e6 (life 162 s), s1
fell back to 0.13; US-SOM ≈ 0.1; cap8 0.07–0.24 at 1e6. Flat no-curiosity controls 0.07–0.23 at 1.4e6.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45131–e45134 | IAS 244530–244533 | Phase C (joint charger, solo 0.25) on the working recipe (posture off + curiosity, faces): none s0/s1, baseline steering s0/s1 | steps 3–4 in the cooperative world | shared charging in some seeds by 3e6 | queued |

**11-27 12:30 JST check.** Curiosity recipe: 3 of 4 seeds now charge (e45115 7.1, e45116 2.8, e45127 2.0 at 2.1e6;
e45128 not yet). Baseline steering (e45129–30, 2.1e6): ≈ 0 charges, lives 72–74 s vs 110–120 s for none — the
vigour gain speeds the wheels and drain grows with speed, so the hand-coded DA rule starves the robot. HRL V done
at 3e6: s0 1.43 charges/life (life 182 s), s1 0.06 → 1 of 2 (s2 at 1.4e6: 0.18); archived. Phase C (e45131–34) at
0.25–0.46e6, early.

**11-27 14:30 JST check. Base picked: flat + posture off + curiosity** — all 4 seeds charge (e45115 7.1, e45116 2.8,
e45127 8.0, e45128 1.1 charges/life; lives 173–291 s). HRL arms stay ≤ 0.3 except V s0 (1.4); flat no-curiosity
controls ≤ 0.3 at 1.9e6. Baseline steering starves in every seed (A and C): its robots drive ~2× faster (speed
0.55–0.63 vs 0.14–0.29) with collapsed policy entropy (0.5 vs ~1.9); horizon scale stays ≈ 1.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45135–e45136 | IAS | baseline steering without DA vigour (vig_s 0), A, s0/s1 | vigour is what makes them race and starve | charges like none | queued |
| e45137–e45138 | IAS | baseline steering without NA temperature (na_* 0), A, s0/s1 | temperature noise is the culprit instead | charges like none | queued |

**11-27 16:30 JST check.** Curiosity recipe at 2.9e6: e45127 12.5, e45128 2.6 charges/life. Baseline steering at 2.9e6
still ≈ 0 (A) and ≈ 0 (C, 1.6e6); phase C none s0 1.7 at 1.8e6. Ablations at 0.5–0.7e6 too early. US-SOM HRL done at
3e6 with 0.07 charges/life (both seeds); archived.

**11-27 18:45 JST — handoff (HANDOFF_1127.md).** Base picked: flat + posture off + curiosity. Summary figure
docs/figs/arena_base_pick_1127.png. Step 4 baseline steering starves; ablations e45135–38 running.

**11-27: IAS off-limits until 12-05** (others' conference deadline). Cancelled on IAS: e45134 (C base) and the
ablations e45135–38 at ~1e6 (still starving: novig 0.1, notemp 0.03 charges/life). Relaunched the ablations on
Saion V100 as e45139–e45142 (same configs; snapshot code_affect_1126d). e45131–33 had already ended on IAS
(C none s0 1.7 charges/life; C base ≈ 0).

**11-27 BUG: curiosity was never active.** `curious.Ensemble` (`ens`) and the satiety head (`sat`) were not in any
optimizer group, so neither trained: `train/curious/gate` = 0 and `train/curious/reward` = 0 for the whole of
every "curiosity" run (e45036, e45040, e45054, e45067–68, e45115–16, e45127–28; `loss/sat` stays ≈ 5.5). All
inputs are stop-gradient, so the dead modules did not touch the world model either. The runs labelled
"posture off + curiosity" are therefore **posture off, no curiosity** that differ from e45113–14 / e45121–24 only
by initialisation (the extra modules shift the RNG) — 4 charging seeds vs 0–1 of 5 is then seed variance or an
unknown effect, not curiosity. Fixed in agent.py (ens, sat added to the model group). Smoke tests
4843208 (flat) / 4843209 (HRL K32, mgr ×4, wkr ×0.25) check that gate and reward become > 0.
HRL changes today: curiosity added to the manager's task reward; per-level horizons `agent.mgr_horizon_scale`,
`agent.wkr_horizon_scale` (imagination + replay targets).

Fix verified (smokes): gate ≈ 0.9, curiosity reward ≈ 0.002/step, flat and HRL. And the no-curiosity flat controls
charge late too (e45121 8.2/life, life 300 s; e45122 1.1 at 2.7e6): **posture off alone gives charging in 6 of 9
flat seeds by ~2.5–3e6**; curiosity played no part.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45143–e45144, e45151–e45152 | 4843218–19 (V100), 4843226–27 (P100) | flat, posture off, **real curiosity** 0.002 (fixed), faces, readout only, seeds 0–3 | working curiosity finds the charger earlier than the ~2.5e6 of no curiosity | first charges by ~1.5e6 | queued/running |
| e45145–e45146 | 4843220–21 (V100) | HRL V + curiosity, goals 32 steps (0.5 s), imag 64 (imag_last 16), manager horizon ×4 (16 s), worker ×0.25 (1 s) | the hierarchy needs time scales of seconds, not 0.12 s, to plan trips to the charger | charges earlier than flat | cancelled 11-30 (setup under review: serotonin from value, fear critic) |
| e45147–e45148 | 4843222–23 (P100) | HRL V + curiosity at the old scales (goals 8 steps, imag 16, shared horizon) | control for the time scales | — | queued |
| e45149–e45150 | 4843224–25 (P100) | HRL V + curiosity, goals 64 steps (1 s), imag 128 (imag_last 8), manager ×4, worker ×0.5 | longer goals | — | queued |

Eyes follow gaze verified by render (other robot's camera, eye centroid): gaze to the robot's left → eyes move to the
viewer's right (+9 px at gaze 0.5), up/down correct; neutral gaze looks slightly down (the floor point the camera
centre sees). Voice/hearing smoke (P100, `voice action`, `cam_fov 50`) queued.

**11-27 22:50 JST check.** No-curiosity flat controls done at 3e6: e45121 9.1 charges/life (life 295 s), e45122 1.6, e45124
0.1 → with e45113–16, e45127–28: **7 of 10 flat posture-off seeds charge by 3e6**. HRL V s2 0.3, cap8 0.1–0.2 at 2.2e6.
New arms at 0.2–0.5e6: no charging yet anywhere (expected; onset was ≥ 1.5e6). Archiving e45121–22, 24, 27–30.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45153–e45154 | P100 | **64 px retina from a 128 px camera, fovea ±12 px (≈ 13° of 70°)**, camera 70°; flat, posture off, no curiosity, faces (eyes follow gaze), readout only; s0/s1. Baseline: the 48 px runs (7/10 charge by 3e6) | sharper input → charger and faces visible from further → earlier charging, more face fixation | onset < 2.5e6; fps cost ~1.5–2× | queued |
| e45155–e45156 | P100 | same with camera **50°** (fovea ≈ 9°) | narrower view magnifies faces but hides the charger more often | — | queued |

**11-28 02:50 JST.** (1) Ablations at 1.3e6: removing either vigour or temperature gives normal lives (105–115 s vs 72–80
with both rules) — neither alone is the culprit so far; no charging yet. (2) real curiosity 0.1–0.2 at 1.3e6 (no onset
yet, as without). (3) HRL+cur K8/K32/K64 ≤ 0.2 at 0.4–1.0e6. Old HRL V s2 done 0.68/life (archived). (4) 64 px runs
queued (P100 cap).

**11-28 09:00 JST.** e45153–56 (64 px) **failed: GPU out of memory at the first train step** (9 GB op — the Saion
reference convolution unfolds patches; 64 px doubles it). Testing `CONV_IMPL=native` (new switch in
run_robot_life.sbatch) in smoke 4844396; relaunch the 4 arms with it if it fits. Voice smoke (`voice action`,
`cam_fov 50`) passed: trained 5.3k steps without errors. HRL cap8 (no curiosity) done at 3e6: 0.26 / 0.08; archived.
Curiosity s1 (e45144) 0.74 charges/life at 2.5e6 (onset ~2e6, same as without curiosity so far).

**64 px fix (11-28).** cuDNN convolutions fail on Saion (hence the reference conv); the reference materialises every patch
(9 GB at 64 px). New `DREAMERV3_CONV_IMPL=shift` (sum over kernel offsets of strided slice × matmul; equal to the
reference and to XLA's conv to 1e-5, gradients too) and `auto` (reference unless its patch tensor > 1.5 GB). Cost on
P100: 48 px 35 env steps/s (reference), 48 px shift 21, 64 px auto 15 → **64 px is ~2.3× slower**. Relaunched the
four 64 px arms as e45157–e45160 (same configs as e45153–56, `CONV_IMPL=auto`, time limit 4 days).

**Q1 answer (11-28 10:50 JST), step-4 ablations at 3e6:** without vigour (e45139–40) and without temperature
(e45141–42) the robots no longer starve early (lives 104–116 s vs 72–80 with all rules) but **none charges** (0.04–0.10
/life; no modulation: 7/10 seeds charge). So neither DA vigour nor NA temperature alone is the culprit; what those runs
share is ACh (posterior trust, which under the baseline rule is never neutral: ach ∈ [0.5, 1], 0.75 at z = 0) and the
5-HT horizon (γ scale 0.5–1.5), both also applied in imagination.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45161–e45164 | V100 | **one rule at a time** (baseline, matched imagination, the other three neutral: ach_min 1, g_lo = g_hi = 1, na_* 0, vig_s 0): NA only, DA only, ACh only, 5-HT only; s0 | the rule that alone stops charging is the culprit (prime suspect: ACh, which blurs the world model's state toward its prior) | one arm at ≈ 0, the others charging like none | queued |
e45157–60 resubmitted 11-28 13:00 (4-day limit exceeded the account's 2-day max): fixed RUN_DIR
/work/.../e4515N_..._20261128_fixed, 2 days + an `afterany` continuation job each (4846246–53). Two started.
Step-4 ablations e45139–42 archived. Curiosity at 3e6: e45143 0.44, e45144 3.5 charges/life.

**11-28 15:00 JST.** Q3: HRL V K32 + curiosity done at 3e6 — 0.09 / 0.06 charges/life (balances: upright 0.5–0.8); K8 and K64
≤ 0.2 at 1.6–2.0e6. Q1 follow-up: single rules at 0.85e6 all ≈ 0 (too early); 2nd seeds of ACh-only and 5-HT-only
launched (e45165–66, V100). Media: rollouts of e45144 (curiosity, charging) and e45145 (HRL K32) → video + voice,
top-down, GIF, feel figures (affect_scratch/roll/media_chain.sh).
| e45165–e45168 | V100 | 2nd seeds of the single-rule runs: ACh only, 5-HT only (e45165–66), NA only, DA only (e45167–68) | — | — | cancelled 11-30 (setup under review: serotonin from value, fear critic) |
| e45169 | P100 | baseline rule + matched imagination, **all four rules neutral** (code-path control) | if this also never charges, the cause is the baseline code path, not the rules | charges like none | queued |
| e45170 | P100 | rule **fixed** (no modulation) + matched imagination on | separates the imagination path from the baseline rule (e45169) | charges like none unless the imagination path is broken | queued |

**11-29 01:00 JST.** **Q3 answered: no** — HRL + curiosity at goals 0.12 / 0.5 / 1 s: ≤ 0.15 charges/life at 2.6–3e6 (6 seeds),
upright 0.5–0.85 (flat 0.2). **Q2 answered: no** — real curiosity 4 seeds mean ≈ 2 charges/life at 3e6 vs ≈ 4.5 without (9
seeds), onset not earlier. Base stays flat, posture off, no curiosity. Q1: all 4 single rules (s0) ≈ 0 at 3e6 → shared
path suspected; controls e45169 (baseline, all neutral) and e45170 (fixed + imag). Figure docs/figs/q3_hrl_1129.png; artifact v12.
| e45171–e45174 | V100 | 2nd seeds of the controls (base all-neutral, fixed + imag) and a **matched no-modulation control on the same code** (rule fixed, imag off; code_affect_1128a with eyes-follow-gaze), s0/s1 | if the none control also fails, the newer code (not the rules) is to blame | none charges by ~2.5e6 | cancelled 11-30 (setup under review: serotonin from value, fear critic) |
Single rules done at 3e6, both seeds: 0/8 charge (NA, DA, ACh, 5-HT each ≤ 0.16 charges/life).

**11-29 17:00 JST — Q1 likely solved: a bug in matched imagination.** Every run with `neuromod.imag True` failed to charge
(16 runs: all rules, single rules, all-neutral e45169/71, even rule fixed e45170/72), while the paired runs with imag off
charge (e45174 4.2/life at 2.6e6 vs e45172 0.08, same seed and code). Replay's mod_* values are all exactly 1 in e45170,
so the inputs are neutral. Cause found in `_temper`: it clipped imagined samples of the unbounded Normal policy to [−1, 1]
before the policy gradient (logp of the clipped action), collapsing every sample beyond a bound onto it; the vigour path
clipped too. Plain DreamerV3 imagines with raw samples (the env clips real ones). Fixed: no clipping in imagination
(flat and HRL), act-time unchanged. Test (code_affect_1129a):

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45175–e45176 | V100 | rule fixed + imag **with the fix**, s0/s1 | the fix restores charging | like e45173–74 | cancelled 11-30 (setup under review: serotonin from value, fear critic) |
| e45177–e45178 | V100 | full hand-coded baseline (all four rules) + imag with the fix, s0/s1 | step 4 can now be judged | charges; differences vs none in pain, contests | cancelled 11-30 (setup under review: serotonin from value, fear critic) |
Controls at 3e6: none on current code e45173 0.54, e45174 5.95 charges/life; fixed+imag (bug) e45172 0.08, base all-neutral (bug) e45171 0.04.

**11-29 23:00 JST.** With the imagination fix, rule fixed + imag charges again early (e45175–76 0.22 / 0.32 at 1.3e6 vs
≈ 0.01–0.1 before the fix). New rule `random` (embodied/core/neuromod.py): the baseline's formulas and ranges driven by
unit-variance OU processes instead of the RL quantities (same amount of modulation, no information; checked: temp sd 1.0
vs 0.8, gamma 0.2 vs 0.1, same means). Step 4 in A now: none (fixed+imag) / baseline / random × 3 seeds:

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45179–e45180 | V100 | 3rd seeds: fixed + imag fix, baseline + imag fix (s2) | — | — | cancelled 11-30 (setup under review: serotonin from value, fear critic) |
| e45181–e45182 | V100 | **random** modulation + imag fix, s0/s1 (s2 later) | baseline differs from random if the literature mapping carries information that helps | — | cancelled 11-30 (setup under review: serotonin from value, fear critic) |
11-30 01:00: fix confirmed — fixed+imag with fix 0.92 / 0.45 charges/life at 1.7e6 (bugged: 0.01–0.06 at 3e6). Baseline with fix ≈ 0 at 1.7e6 (upright 0.02–0.07, fear ret 0.04); too early.

**11-30 07:00 JST — step 4 after the fix, A, 3e6:** none (fixed + imag) e45175 7.96, e45176 3.97 charges/life (lives 299 / 260 s);
**baseline e45177 0.00, e45178 0.02** (lives ~113 s, upright 0.02–0.06: lies on a bumper). The hand-coded steering is
harmful for real. Single rules with the fix (e45183 NA, e45184 DA, e45185 ACh, e45186 5-HT; V100) find which; rollout of
e45177 (P100) shows the behaviour.

**11-30 11:00 JST.** Baseline rollout (e45177, 3e6): both robots drive straight into a wall within ~10 s and stay pinned there
until they starve; gaze barely moves. **Random modulation** (same amount, no information) at 2.6e6: 0.06 / 0.10 charges/life
— also failing, so far, while none s2 (e45179) charges 2.1. So varying these four knobs at all hurts, informative or not.
64 px retina at 2.5e6: 0.00 / 0.03 (48 px none had begun charging by then in most seeds) — trending no.

**11-30 13:00 JST — Step 4, phase A, 3e6 (after the fix): none 3/3 charge (7.96, 3.97, 4.94); hand-coded baseline 0/3
(0.00, 0.02, 0.01); random modulation 0/2 (0.05, 0.07).** Steered robots lie on a bumper (upright ≈ 0.03) pinned to a wall.
The four knobs at these ranges stop learning whether or not they carry information. Figure docs/figs/step4_A_1130.png;
artifact v15. Next: single knobs (e45183–86), then smaller ranges. Archived e45177, 79–82.

**11-30 15:00 JST.** Single knobs with the fix at 1.7e6: **5-HT only charges (1.13/life, life 155 s)**; NA only lies on a bumper
(upright 0.07); DA, ACh ≈ 0.1. Launched the full baseline at half (e45187–88) and quarter (e45189–90) strength (all four
ranges scaled; V100), s0/s1.

**11-30 16:40 JST — weekend handoff written (HANDOFF_1130.md).** Single knobs at 2.1e6: 5-HT 4.30 charges/life (feeds), NA 0.14, DA 0.08, ACh 0.10.


**11-30 21:00 JST — single knobs (after fix), A, 3e6, s0:** 5-HT only **9.25** charges/life (life 298 s; none 3/3 mean 5.6),
DA only 0.82 (late onset), ACh only 0.18, NA only 0.14. **Q4 at 3e6: 64 px 70° 0.01 / 0.18 vs 48 px none 3/3 → no** (in this
budget; 50° runs at 2.5e6 similar). Launched 2nd/3rd seeds: 5-HT only s1/s2 (e45191–92), NA only s1 (e45193), ACh only s1 (e45194).

**11-30 (Alex): baseline first** — no further experiments (voice, HRL, eye, phases B/C) until the hand-coded baseline works. Cancelled 64 px 50° continuations (e45159–60).

**11-30 late (Alex): first stage = readout demo** (AFFECT_PLAN.md top status). Cancelled steering runs e45187–94 (4847914–17,
4848325–28; to archive). Hearing now mono by default (`env.arena.ears`). Code snapshot affect_scratch/code_affect_1130hrl.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45195–e45197 | 4848484, 4848485, 4848487 (V100; 4848477–79 failed: ears kwarg; 4848481–83 cancelled: readout voice drained energy, fixed) | HRL winner `director director_og wkr_ent_fixed wkr_v3 goal_som_line goal_even goal_hold_reach goal_hold_done goal_hold_cap8 goal_hold_realsw arena_hrl_scale` (no surprise, shared horizon 4 s), posture 0, retina 48 px, faces on, voice readout, ears mono, neuromod fixed (readout only), seeds 0–2 | the HRL-repo winner balances and feeds; readout runs on it | upright > 0.5 and charges/life > 1 by 3e6 (e45117–18 with surprise: 0.1–0.2) | cancelled 11-30 (setup under review: serotonin from value, fear critic) |

**12-01 01:10 JST — stage 1 launched** (autonomy, Alex 12-01). Setup = AFFECT_PLAN.md top status: reward energy + tilt
(−2.5e-4 × lean beyond 0.7 × each bumper angle) + impact (−0.25 × impact pain), no fear critic; feelings.py DA = faded TD
error, NA = smoothed surprise beyond expected, 5-HT = 60 s value, ACh = prior entropy, MIX P = DA − 0.3 NA, A = NA + 0.3 ACh,
D = 5-HT; mono ears, readout voice (no energy cost), faces, 48 px, no curiosity. Code affect_scratch/code_affect_1201a
(COMMON_ARGS there). Smokes 4848521 (HRL, 45 fps) / 4848522 (flat, 65 fps) trained cleanly, cancelled.

| exp | job | what | hypothesis | expected | outcome |
|---|---|---|---|---|---|
| e45198–e45200 | 4848527–29 (V100) | HRL winner (done cap 8 + US-SOM, no surprise), stage-1 setup, s0–2 | tilt in the reward + HRL balance → upright and feeding | upright > 0.5, > 1 charge/life by 3e6 | running |
| e45201–e45202 | 4848530–31 (V100) | flat DreamerV3, same setup, s0–1 (fallback) | tilt penalty small enough that flat still learns to feed, now more upright | charges like e45113–16 (~5/life), upright > 0.2 | running |

**12-01 02:15 JST check (0.19 M HRL / 0.28 M flat).** All 5 running, no errors. No charging yet except flat s1 (e45202
0.69 charges/life, life 77 s); lives 50–62 s (starving), upright 0.11–0.23 everywhere (HRL not yet balancing).
Reward parts per life: energy −10, tilt −0.9 to −1.7, impact −0.9 to −2.4 (tilt/impact together ~25 % of the energy term).
Feelings: D ≈ −0.7 in HRL, −0.44 flat; P −0.08 to −0.21 HRL, +0.05/+0.10 flat; A ≈ 0. D low is expected while the critic
learns that the robot starves (V falling through training holds z(V) < 0); recheck once V settles. Offline test: a 600 s
serotonin norm did not help (kept 60 s; option feelings.ht_norm_s).

**12-01 03:15 JST check (HRL 0.35 M, flat 0.51 M; means of last 8 episodes, scratchpad s1status.py).** HRL upright rising
(0.27 / 0.40 / 0.48) and first charges (0.08–0.13/life) already at 0.35 M — earlier than any previous HRL arm. Flat upright
0.18/0.25, charges 0.08/0.20. Lives 48–62 s. Tilt penalty per life −0.4 to −0.9, impact −0.1 to −1.6. D recovering
(−0.06 to −0.31, was −0.7) as V settles; P ≈ 0, A ≈ −0.1.
- 12-01 04:14 JST check: all 5 running. HRL @0.52M upright 0.51/0.52/0.59, charges/life 0.31/0.11/0.10, life 54–59 s, r_tilt −0.1…−0.26, r_imp −0.15…−0.31, P≈0 A≈0 D −0.15…+0.09. Flat @0.74M upright 0.23/0.21, charges 0.07/0.00, r_tilt −0.85, r_imp −0.8…−1.1, D +0.38/−0.41. HRL clearly ahead on balance; first HRL to cross 0.5 upright.
- 12-01 05:13 JST check: all 5 running. HRL @0.68M upright 0.45/0.34/0.58 (dip from 0.52M), charges 0.0/0.1/0.0, life 51–52 s, r_tilt −0.15…−0.58. Flat @0.96M upright 0.16/0.23, charges 0.13/0.13. Feelings flat near 0 (D −0.01…+0.17). Watching whether HRL feeding recovers by 1.5M.
- 12-01 06:13 JST check: all 5 running. HRL @0.84M upright 0.43/0.54/0.70, charges 0.25/0.12/0.14, life 51–59 s; e45200 r_tilt −0.04, r_imp −0.01 (near-clean balance). Flat @1.2M upright 0.24/0.23, charges 0.53/0.16 (e45201 life 72 s — feeding by bumper-riding, r_tilt −1.0). Feelings near 0.
- 12-01 07:12 JST check: all 5 running. HRL @1.0M upright 0.38/0.52/0.52, charges 0.0/0.19/0.11, life 52–62 s. Flat @1.43M upright 0.24/0.25, charges 0.19/0.06. Trend in e45200: dist_charger stays ~0.7–1.5 m with no downward drift, charges are sporadic — no charger seeking yet. Decision point 1.5M (~09:00 JST).
- 12-01 08:12 JST check: all 5 running. HRL @1.1M upright 0.36/0.63/0.57, charges 0.19/0.14/0.11 (still sporadic). Flat @1.65M upright 0.20/0.24, charges 0.47/0.16. HRL throughput dropped to ~0.1M/h, so the 1.5M decision is ~12:00–13:00 JST. Candidate fix if no feeding: charging needs |wheel| < 0.15·top within 0.15 m of a moving pad while alone — check in rollouts whether balanced HRL robots reach the pad but fail the stillness gate.
- 12-01 09:12 JST check: e45199/e45200 (both on saion-gpu16) hung since 07:49 (no metrics, last line "Saved checkpoint"); cancelled 4848528/29 and resumed in place from the 07:49 ckpt as 4848675/76 (same RUN_DIR, CODE=code_affect_1201a, 2-day wall). e45198 @1.32M upright 0.60, charges 0.0. Flat @1.9M: e45201 charges 1.28/life, life 99 s but upright 0.21 (bumper feeding, r_tilt −1.5); e45202 0.41/life.
- 12-01 09:44 JST check: resumed e45199/e45200 (4848675/76) loaded the 07:49 ckpt and are training again (old 4848528/29 stuck COMPLETING on gpu16 — node fault). e45198 @1.4M upright 0.61, charges 0.20. Flat e45201 @2.0M: 3.5 charges/life, life 150 s, upright 0.20, r_tilt −2.3 — tilt penalty (~−0.6/charge) too weak to stop bumper feeding; e45202 0.75/life.
- 12-01 10:43 JST check: HRL @1.3–1.56M upright 0.47/0.68/0.64 but charges ~0 (0.0/0.01/0.0) — balances, does not feed → diagnosis triggered. Launched CPU rollouts (intel, jobs 4848735/36, 150 s, seed 100, --feel) of e45199/e45200 to see whether robots reach the pad and fail the stillness gate, or never approach. Flat e45201 @2.24M: 5.8 charges/life, life 144 s, upright 0.20 (bumper feeding).
- 12-01 11:10 JST diagnosis (rollouts e45199/e45200 @~1.4M, 150 s, seed 100, `affect_scratch/diag_1201/`): robots balance well (median |θ| 1.6–1.7°) but wander slowly (~6 m path in 150 s, 0.04 m/s), never come within 0.15 m of the pad (min dist 0.19–1.0 m), charging 0 → they die of energy at ~100 s. Not a stillness-gate failure: no charger seeking at all. Hypotheses: (a) the 4 s shared horizon is too short for the manager to value a pad ~1 m away at balanced speeds; (b) the manager's SOM-exploration bonus (0.1) dominates the weak energy signal. Goal-only fixes (worker stays goal-only), on P100 gpu[11-14], code_affect_1201a, same recipe otherwise:
  - e45203/e45204 (4848760/61) `mh3`: agent.mgr_horizon_scale 3 (manager 12 s, worker 4 s).
  - e45205/e45206 (4848762/63) `noexpl`: agent.mgr_expl_weight 0 (also matches "no curiosity for now").
  - e45207/e45208 (4848764/65) `mh3noexpl`: both.
  Expect: charges/life > 0.5 by 1M in at least one arm while keeping upright > 0.5. Fallback if none: worker extrinsic weight (labelled reference), or flat with stronger tilt penalty.
- 12-01 11:35 JST check: resumed e45199 (4848675) OOM-killed at 1.42M (MaxRSS 12.9 GB vs 12G limit; all 12G runs sit at the edge as replay fills) → resumed in place with 24G as 4848800. Others will be resumed at 24G when they OOM. HRL @1.4–1.7M upright 0.58/0.71/0.67, charges 0.09/0.01/0.17 (still not feeding). Flat e45201 @2.44M 7.2 charges/life, life capped 150 s, upright 0.19. Fix arms e45203–08 at ~48k steps.
- 12-01 12:06 JST check: all running (e45199 resumed at 24G OK). HRL @1.5–1.8M upright 0.57/0.71/0.70, charges 0.0/0.01/0.06. Flat @2.55M: e45201 6.4 charges/life but upright 0.19; e45202 0.6/life. Fix arms e45203–08 @0.1M (P100 ≈ 0.1M/h), early-training numbers only.
- 12-01 12:37 JST check: 11 running, no crashes. HRL @1.6–1.9M upright 0.63–0.67, charges 0–0.12. Flat @2.7M e45201 9.0 charges/life, upright 0.19; e45202 1.65/life. Fix arms @0.15M, nothing yet.
- 12-01 ~13:20 JST: e45198 (4848527) OOM at 12G (~1.9M) → resumed in place at 24G.
- 12-01 13:36 JST check: e45198 resumed at 24G (4848882) OK. HRL @1.7–2.0M upright 0.63/0.45/0.56, charges 0.0/0.35/0.0 — HRL baseline fails to feed by 2M (decision made at 10:43, fix arms running). Flat @2.9M: e45201 6.7 charges/life, e45202 3.4/life (life 140–150 s), both upright ~0.2 with r_tilt ≈ −2 — they feed lying on the bumper. Fix arms @0.25M: e45205/07 upright 0.32/0.40 lead, charges ~0.
  - Flat fallback launched on V100 (24G): e45209/e45210 (4848900/01) `tilt4x` = posture_reward 1e-3 (4× → ≈ −8 per lying 150 s life, ≈ 3 charges), else identical to e45201/02. Hypothesis: lying-feeding stops paying, flat learns to feed upright. Risk: slower early feeding.
- 12-01 ~14:00 JST: e45202 finished 3M (COMPLETED); archived to bucket (SKIP_REPLAY) and removed from /work.
- 12-01 ~14:05 JST: e45201 finished 3M (COMPLETED, final ~6.7 charges/life, upright ~0.2); archived (SKIP_REPLAY) and removed from /work.
- 12-01 14:07 JST check: 11 running. HRL base @1.8–2.0M upright 0.49–0.63, charges 0.06/0.41/0.18. Fix arms @0.31M: charges 0.06–0.25 (already ≥ baseline at same age), upright best e45205 0.48 / e45207 0.40. Flat tilt4x @0.11M upright 0.23/0.26, r_tilt −3.
- 12-01 ~14:50 JST: e45200 (4848676) OOM at 12G (~1.9M) → resumed in place at 24G.
- 12-01 15:06 JST check: 11 running (e45200 resumed 24G OK). HRL base @2.0–2.2M upright ~0.5–0.6, charges 0.08–0.17 (no feeding). Fix arms @0.41M upright 0.19–0.52, charges 0–0.18 (e45206 noexpl s1 best: 0.52/0.18). Flat tilt4x @0.34M upright 0.25/0.12, charges 0.10/0.23.
- 12-01 16:05 JST check: 11 running. HRL base @2.2–2.4M upright 0.59–0.66, charges 0–0.12. Fix arms @0.51M: e45206 (noexpl s1) upright 0.55 + 0.49 charges/life — best HRL feeding+balance so far; e45203 (mh3 s0) 0.54/0.17; e45205 0.31/0.27; others 0.23–0.38 upright. Flat tilt4x @0.57M upright 0.24/0.27, charges 0.07/0.18.
- 12-01 17:04 JST check: 11 running. HRL base @2.3–2.5M upright ~0.65, charges 0/0/0.6 (e45200 one good window, life 73 s). Fix arms @0.61M: e45206 upright 0.69 (charges 0.15, down from 0.49 — 8-episode window is noisy); e45204 0.39/0.29; rest ≤0.39 upright. Flat tilt4x @0.8M upright 0.28–0.29, charges 0.11–0.17.
- 12-01 18:03 JST check (now 30-episode means): 11 running. HRL base @2.5–2.7M upright 0.57–0.67, charges 0.0–0.29. Fix arms @0.71M upright 0.34–0.63 (e45206 0.63), charges 0.11–0.17 — not yet clearly above baseline at the same age. Flat tilt4x @1.0M upright 0.28/0.31, charges 0.17/0.11 (tilt penalty stops lying-feeding but no upright feeding yet). P/A/D means ≈ 0 everywhere.
- 12-01 19:02 JST check (30-ep means): 11 running. HRL base @2.6–2.9M upright 0.60–0.68, charges 0.02–0.11 (fails feeding criterion; e45198 ends ~20:00). Fix arms @0.81M: noexpl e45205/06 upright 0.57/0.65, charges 0.06/0.16; mh3 0.35/0.43 upright, charges 0.20/0.16; both 0.36/0.39, 0.21/0.08. Flat tilt4x @1.25M upright 0.30/0.33, charges 0.37/0.26, life 64 s (rising).
- 12-01 ~20:00 JST: e45198 finished 3M (final 30-ep: upright 0.65, 0.11 charges/life — balances, does not feed); archived (SKIP_REPLAY, all 3 slurm logs) and removed from /work.
- 12-01 20:01 JST check (30-ep): 10 running. HRL base e45199/e45200 @2.8M upright 0.54/0.56, charges 0.10/0.12. Fix arms @0.91M upright 0.37–0.59, charges 0.05–0.25 (no arm separating yet). Flat tilt4x @1.5M upright 0.30/0.31, charges 0.41/0.37, life 63–67 s.
- 12-01 20:20 JST correction: P/A/D are NOT flat. epstats feel_P/A/D are life means of 60 s-z-scored signals, so they sit near 0 by construction. Within a life (diag rollouts e45199/e45200, feelings.series): std P 0.41–0.55, A 0.22–0.34, D 0.16–0.48; 5–95 % ranges ≈ ±0.8. Use within-life std, not the mean, to judge expressiveness. Readout videos queued (P100, 4849895–97): e45199 base, e45206 noexpl, e45209 flat tilt4x → affect_scratch/vid_1201/.
- 12-01 21:01 JST check (30-ep): HRL base e45199/e45200 @3.0M (finishing) upright 0.58, charges 0.19/0.10. Fix arms @1.0M upright 0.33–0.56, charges 0.05–0.19 — no arm separates; HRL feeding still unsolved. Flat tilt4x @1.7M: e45209 1.06 charges/life, life 88 s, but upright 0.28 and r_tilt −4.3 (still feeds partly lying — 4× penalty ≈ break-even with charges); e45210 0.51/life.
- 12-01 ~21:10 JST: e45204 (4848761) OOM at 12G (~1.05M) → resumed in place at 24G on P100.
- 12-01 ~21:15 JST: e45200 finished 3M (30-ep: upright 0.58, 0.10 charges/life); archived (SKIP_REPLAY) and removed from /work.
- 12-01 ~21:25 JST: e45199 finished 3M (30-ep: upright 0.58, 0.19 charges/life); archived (SKIP_REPLAY), removing from /work. All 3 HRL baselines done: balance, no feeding.
- 12-01 21:32 JST check (30-ep): fix arms @1.05M upright 0.32–0.55, charges 0.03–0.18 — goal-only HRL still not feeding. Flat tilt4x @1.8M: e45209 1.34 charges/life, life 96 s, upright 0.27, r_tilt −4.9 (≈ break-even with charges, so lying-feeding persists); e45210 0.61/life.
  New on V100 (24G, code_affect_1201a), using freed baseline GPUs:
  - e45211/e45212 (4850311/12) `noexpl_wkrx` = noexpl + agent.wkr_extr_weight 0.5. REFERENCE arm (worker sees task reward — breaks the goal-only rule, per memory hrl-worker-goal-only it is a labelled fallback). Question: can this HRL feed at all if the worker gets the energy signal?
  - e45213/e45214 (4850313/14) `tilt8x` = flat, posture_reward 2e-3 (≈ −16 per lying 150 s life ≈ 6 charges) so lying-feeding loses. Risk: early learning slower.
- 12-01 22:32 JST check (30-ep): 12 running. HRL fix arms @1.16M upright 0.32–0.67 (e45205 0.67), charges 0.04–0.18. Flat tilt4x e45209 @2.06M: 3.2 charges/life, life 131 s, but upright 0.24, r_tilt −7.1 — still feeds lying even at 4×; e45210 0.54/life. New: HRL wkrx @0.15M and flat tilt8x @0.23M, early.
- 12-01 23:00 JST: video fixes per Alex — P/A/D drawn in fixed monospace slots; drawn eyes now follow gaze through a display-only saccade/fixation filter (arena.eye_saccades, thresh 0.06 → ~3 saccades/s, ~0.3 s fixations; raw gaze jittered ~0.04 per 31 ms step); voices always added. Re-render jobs 4850408–10 → affect_scratch/vid_1201b/.
- 12-01 23:30 JST: per Alex, cancelled all running stage-1 arms (e45203–e45214: HRL mh3/noexpl/both, flat tilt4x, HRL wkrx, flat tilt8x) to restart with saccadic gaze + human-like retina + no tilt penalty. Archiving.
- 12-01 23:45 JST, round s2 (Alex's decisions, code_affect_1201b): saccadic gaze (env.arena.gaze_mode saccade: hold fixation, jump when target > 0.06 away, min-jerk, 21 ms + 2.2 ms/deg, ≥ 200 ms apart → ~4.6 saccades/s, median 3.9°, on replayed gaze), human-like retina (render 192, eye_mode ecc: fovea ±4 px = 2.9° at 0.36°/px, pixel size growing linearly to 8.2× at the edge, reach 96 = full frame), no tilt penalty (posture_reward 0), impact 0.25 kept, charging stillness 0.30 (was 0.15). HRL = winner recipe WITH manager exploration bonus 0.1. V100, 24G:
  - e45215–e45217 (4850435–37) HRL s0–s2; e45218–e45220 (4850438–40) flat s0–s2. Pass: upright > 0.5 and > 1 charge/life by 3M.
  - First checkpoint → initial-behaviour readout video (retina view, saccades, faces, sound) for Alex.
- 12-02 23:32 JST(12-01) check: s2 round running 23 min; HRL ~48k, flat ~71–78k steps (speed as before despite 192 px render), no episodes logged yet.
- 12-02 00:35 JST: slide kit for Alex's talk published (https://claude.ai/artifact/HFJ1v4FdmqwXgLCXBrKFpm; sources in affect_scratch/pres/: events.py, faces_voice.py, voice_fig.py, chain_fig.py). e45174 events (150 s × 2): charger into view n=23 → P +0.32, A +0.14 over 2 s; rival near charger n=4 → no clear dip. Fixed tools/voice_synth.py: pitch glide is clamped to the syllable (unclamped syl_t during silence drove f0 → 0 Hz and OOM on mostly-silent rollouts); added --readout.
- 12-02 00:34 JST check s2 (30-ep): HRL @0.2M upright 0.08–0.12, charges 0–0.18; flat @0.28–0.30M upright 0.09–0.11, charges 0.11–0.13 (early; already a few charges with the 0.30 stillness gate). D ≈ −0.7 early as V falls (as in round 1).
- 12-02 01:30 JST: voice changes per Alex: (1) loudness option b, amp = 0.3 + 0.55 A (+0.6 pain), silent only below A ≈ −0.35; (2) per-robot voice identity VOICE_ID (robot 1: f0 −0.25, tract +0.35; robot 2: f0 +0.25, tract −0.35), in sim and voice_synth; (3) fixed env readout bug: set_faces passed the face's display arousal (0.45 + 0.5 A) as A, so robots called ~95% of the time. Restarted round 2 with these (code_affect_1202a): e45221–e45223 HRL (4850573–75), e45224–e45226 flat (4850576–78); e45215–e45220 cancelled + archived. Measured A baseline: median −0.13 (flat e45174), −0.13 / +0.03 (HRL), because surprise is right-skewed.
- 12-02 01:45 JST: per Alex, face driven by P/A/D only (feelings face_p = 0; this also removes the pain term from the readout voice). Restarted round 2 again: e45227–e45229 HRL, e45230–e45232 flat (code_affect_1202b); e45221–e45226 cancelled (~15 min in).
- 12-02 02:33 JST check (30-ep): s2 (e45227–32) running 71 min. HRL @0.17M upright 0.07–0.12, charges 0/0/0.24; flat @0.23M upright 0.08–0.16, charges 0/0.26/0.27. Readout video of e45232 rendering.
- 12-02 02:40 JST: Alex asked for the best readout video so far to be ready by 08:30 CET (16:30 JST) today; render from the best round-2 checkpoint starting ~14:00 JST.
- 12-02 02:55 JST: added voice_synth --style original (feelings_v1.py = 11-26 feelings, Pearce-Hall arousal, loudness max(A,0)^1.5); reproduces the first e45174 voice track (envelope corr 0.999). The 08:30 CET video comes in two voice versions.
- 12-02 03:05 JST: added voice_synth --style hybrid (A_current + 0.5·A_PearceHall, readout only); e45174 test calls 67%. Morning video gets three voice versions: current / original / hybrid.
- 12-02 03:32 JST check (30-ep): s2 2h10m in. HRL @0.31–0.32M upright 0.11–0.17, charges 0.22/0.17/0; flat @0.42–0.45M upright 0.06–0.14, charges 0.08/0.25/0.14. D recovering (−0.5). Early; balance not yet emerging in either arm.
- 12-02 04:31 JST check (30-ep): HRL @0.45–0.47M upright 0.19–0.24 (rising), charges 0.15–0.21; flat @0.62–0.66M upright 0.09–0.13, charges 0.04–0.20. HRL ahead on balance again, as in round 1.
- 12-02 05:30 JST check (30-ep): HRL @0.6M upright 0.22–0.29, charges 0.04–0.23; flat @0.82–0.87M upright 0.11–0.15, charges 0.09–0.21. Slow steady; D back near 0 in flat.
- 12-02 06:29 JST check (30-ep): HRL @0.75M upright 0.20/0.39/0.31, charges 0.06/0.25/0.23 (e45228 best); flat @1.0M upright 0.11–0.20, charges 0.06–0.13. Round-2 flat without tilt penalty: no bumper-feeding so far but also little feeding.
- 12-02 07:28 JST check (30-ep): HRL @0.9M upright 0.15/0.42/0.38, charges 0.11/0.13/0.41 (e45229 0.41 charges/life, life 65 s — best round-2 combo); flat @1.2–1.3M upright 0.11–0.22, charges 0.03–0.16.
- 12-02 08:27 JST check (30-ep): HRL @1.05M upright 0.15/0.50/0.39, charges 0.10/0.22/0.49 (e45228 reaches 0.5 upright; e45229 best feeding, life 67 s); flat @1.4–1.5M upright 0.10–0.21, charges 0.07–0.29. Round 2 HRL is ahead of round 1 HRL at the same age (0.6 upright but ~0.1 charges at 1M).
- 12-02 09:27 JST check (30-ep): HRL @1.2M upright 0.18/0.55/0.39, charges 0.24/0.11/0.23 (e45229 down from 0.49 — noisy; e45228 risks the round-1 pattern: balances, little feeding — watch to 1.5–2M); flat @1.6–1.7M upright 0.11–0.21, charges 0–0.20.
- 12-02 10:28 JST check (30-ep): HRL @1.35M upright 0.19/0.52/0.38, charges 0.23/0.18/0.14 (plateau ~0.2 charges/life); flat @1.8–1.9M upright 0.16–0.21, charges 0.02–0.10. Round-2 flat feeds far less than round-1 flat at the same age (0.4–3 charges/life at 1.8M) → suspect the new eye (2.9° fovea, 8× coarser edge) makes the charger harder to find. Isolation test on the 2 free V100s: e45233/e45234 (flat, saccadic gaze, OLD retina: render 96, linear, fovea 8, reach 48; everything else as round 2).
- 12-02 11:28 JST check (30-ep): HRL @1.5M upright 0.17/0.44/0.46, charges 0.16/0.20/0.12 — plateau: balances partly, feeds little (round-1 pattern, milder). Flat @2.0M upright ~0.2, charges 0.02–0.20. Old-eye flat (e45233/34) @0.2M charges 0.11/0.20 (round-2 flat at 0.2M: 0–0.39, too early).
  Launched on P100 (24G): e45235/e45236 `s2hrl_wkrx` = round-2 HRL + agent.wkr_extr_weight 0.5. REFERENCE arm (worker sees task reward; breaks the goal-only rule, labelled per [[hrl-worker-goal-only]]); round 1's version was cancelled at 0.15M, so this is the first real test of whether HRL can feed if the worker sees the energy signal.
- 12-02 12:28 JST check (30-ep): HRL @1.65M upright 0.18/0.40/0.48, charges 0.19/0.30/0.21 (slight rise); flat @2.2M upright ~0.2, charges 0.29/0.11/0.01; old-eye flat @0.45M charges 0.40/0.08 (e45233 above new-eye flat at same age); HRL wkrx @0.1M, no episodes yet.
- 12-02 13:28 JST check (30-ep): HRL @1.8M upright 0.25/0.47/0.49, charges 0.18/0.13/0.43 (e45229 best: 0.49 upright + 0.43 charges/life); flat @2.4M upright ~0.2, charges 0.08–0.17; old-eye flat @0.67M charges 0.45/0.15 (upright 0.12/0.04 — feeds, doesn't balance); HRL wkrx @0.2M early. Morning video candidate: e45229.
- 12-02 14:27 JST check (30-ep): HRL @1.9–2.0M upright 0.29/0.49/0.50, charges 0.19/0.06/0.35 (e45229 still best); flat round 2 @2.6–2.7M upright ~0.2, charges 0.02–0.04 — fails (finishes 3M ~16:30); old-eye flat @0.9M charges 0.16/0.08, upright 0.17/0.07 — not clearly better, so the new eye is not the main cause; HRL wkrx @0.3M charges 0.12/0.12.
- 12-02 15:30 JST: morning render (intel job 4851613) stuck PENDING/BeginTime after 11 node-failure requeues on intel; cancelled and resubmitted on P100 gpu14 (4851653), e45229 latest ckpt, 150 s, 3 voice versions.
- 12-02 15:55 JST: morning video published on the main artifact: HRL e45229 @2.05M, rollout seed 101 (seed 100 had no charger visit; 102 one robot only): robot 1 upright 0.71, robot 2 0.41; both reach the charger (21 s, 38 s; P → +1.0) but only brief charging bursts. Three voice versions (current / original / hybrid). Sources: affect_scratch/vid_morning_s101/.
- 12-02 15:59 JST check (30-ep): e45232 (flat) finished 3M: upright 0.21, 0.12 charges/life — fails; archiving. HRL @2.1–2.2M upright 0.33/0.51/0.47, charges 0.08/0.11/0.33; flat e45230/31 @2.9M ~same as e45232; old-eye flat @1.25M charges 0.22/0.09, upright 0.15/0.09; HRL wkrx @0.46M upright 0.21/0.23, charges 0.10/0.14 (not ahead of goal-only at same age yet).
- 12-02 ~16:10 JST: e45231 (flat) finished 3M, failed (upright ~0.2, ~0.1 charges/life); archiving.
- 12-02 16:48 JST: e45230 finished 3M (upright 0.21, 0.15 charges/life); archiving. Round-2 flat: all 3 seeds fail. HRL @2.2–2.3M upright 0.36/0.49/0.53, charges 0.15/0.21/0.31.
- 12-02 16:55 JST: why round-2 flat doesn't charge. Round-1 flat (smooth gaze, old eye, tilt 2.5e-4) took off at ~1.9–2.4M (to 3–7 charges/life, lying on the bumper). Round 2 removed the tilt penalty and loosened stillness to 0.30 (both should make feeding easier), yet 3/3 seeds stay at ~0.1 charges/life at 3M. Old-eye test (e45233/34, saccadic gaze) is not clearly better at 1.45M, so the eye is probably not the cause; the remaining change shared by both is saccadic gaze (fixations, jumps only beyond 0.06, 200 ms refractory → no fine tracking of the pad). Test on the freed V100s: e45237/e45238 `s2flat_smoothgaze` = round-2 flat with gaze_mode smooth (tau 0.08, as round 1), new eye.
- 12-02 17:05 JST: added env.arena.gaze_mode natural (Oculomotor natural=True): gamma-distributed wait after each saccade (shape 4, mean 0.25 s), microsaccades (Poisson 1.5/s, ≤0.6°, correct part of the residual error + noise), slow drift (0.2°/s). On replayed e45229 gaze: 3.7 saccades/s, interval 270 ms, CV 0.48 (fixed mode: 4.8/s, 207 ms, CV 0.12 = metronomic), 1.05 microsaccades/s. Not launched; candidate for the next round together with the smooth-gaze test result (e45237/38).
- 12-02 16:58 JST check (30-ep): 9 running; all three round-2 flat seeds archived. HRL @2.3M upright 0.36/0.49/0.55, charges 0.15/0.23/0.43 (e45229 best so far); old-eye flat @1.5M charges 0.12/0.06; HRL wkrx @0.56M charges 0.10/0.15; smooth-gaze flat (e45237/38) just started.
- 12-02 17:10 JST: added gaze_mode agent (policy-controlled eye; no threshold, no randomness; only ≥0.1 s between jumps + main-sequence duration; small jumps = microsaccades). Not launched.
- 12-02 17:20 JST: option 2 timer added to gaze_mode agent (>1° jumps need ≥0.2 s since last large jump). Replay of e45229 gaze: 4.9 large jumps/s, 0.2 microsaccades/s (current policy jitters; a policy trained with this eye should differ). Option 1 written to AFFECT_PLAN.md and memory.
- 12-02 17:35 JST: round s3 (agent-controlled gaze, option 2 timer; otherwise round 2), on free P100s, code_affect_1202c: e45239/e45240 HRL, e45241/e45242 flat (2 seeds each). Runs in parallel with the smooth-gaze test e45237/38.
- 12-02 17:50 JST: new body v2 (Alex; Tojo rl-sim2real 57e813fa xml_generator): bottom part removed → contact angles +0.330 rad front / −0.270 rad tail (was +0.161 / −0.120), body+phone 0.467 kg, CoM 33.6 mm, inertias 3.97e-4/5.68e-4/2.54e-4 (×4 sim factor as v1). `env.arena.body v2` (arena.BODIES); verified rest pitch at the new angles; rollouts record `body`, arena_video renders it. Cancelled old-eye flat e45233/34 at 1.6M (no gain; eye not the cause) and archived.
  Round s4 (v2 body + agent gaze with timer, else round 2; code_affect_1202d): e45243/e45244 HRL (V100, 4851774/75), e45245/e45246 flat (P100, 4851776/77).
- 12-02 18:36 JST check (30-ep): 15 running. s2 HRL @2.5–2.6M upright 0.37/0.52/0.69 (e45229 0.69 best yet), charges 0.05/0.28/0.25; wkrx @0.73M charges 0.22/0.25, upright 0.32/0.22; smooth-gaze flat @0.37M charges 0.24/0.13; s3 (agent gaze) and s4 (v2 body + agent gaze) @0.1–0.15M, too early (v2 upright 0.0: resting on the tail at −15° counts as not upright). Old-eye runs archived. New video template live.
- 12-02 19:05 JST: camera FOV check (no change, Alex): real Pixel 3a front cam ≈ 84° diag, 56.8° H × 71.5° V upright (Tojo 0abda165); sim uses 70° square. Retina keeps spanning the full frame (humans see peripherally across the whole ~200° field). Possible later: match 56.8×71.5 or widen.

### Check 2026-12-02 19:40 JST (30-ep window)
All 15 running, no crashes. s2 HRL e45227–29 at 2.7M: charges 0.15/0.26/0.20, upright 0.36/0.54/0.64 (flat-lining; archive at 3M). wkrx ref e45235/36 0.83M: 0.19/0.23 charges, upright 0.38/0.23 (no better than s2). Smooth-gaze flat e45237/38 0.58M: charges 0.34/0.26 (already above the saccade-gaze s2 flat at 3M, ~0.1), upright 0.16/0.10 — early hint that saccadic gaze hurt charging; judge at ~1.5M. s3 (agent gaze) 0.2–0.3M: 0–0.05 charges, too early. s4 (v2 body) 0.28M: upright exactly 0.00 — real, not a bug: early rollouts show both v2 robots resting on a bumper the whole time (theta −15.5° / +18.9°, the new contact angles), as v1 robots did at the same age. Note the `upright` score still uses the v1 THETA_LO/HI constants (only logging; balance reward is 0), so v1 vs v2 upright is not like for like. Next check ~21:15.

### Check 2026-12-02 20:40 JST
All running. Smooth-gaze flat e45237/38 at 0.79M: charges 0.66 / 0.33 (rising; e45237 life 75 s), upright still low 0.11/0.12 — strongest evidence yet that saccadic gaze blocked charging in s2 flat. s2 HRL 2.85M: 0.15/0.17/0.30 (flat; archive at 3M). wkrx 0.93M: 0.18/0.16. s3 agent-gaze 0.3–0.44M: 0.05–0.13; s4 v2 0.42M: 0–0.28 charges, still lying on bumpers (upright ≈0). Next ~22:10.

### Check 2026-12-02 21:40 JST
s2 HRL e45227/28 COMPLETED at 3M (final 30-ep: charges 0.08/0.16, upright 0.40/0.55) → archived to bucket, deleted from /work. e45229 at 2.98M jumped to 0.51 charges/life (upright 0.58). Smooth-gaze flat e45237 at 1.0M: **1.09 charges/life** (first run past the charge criterion), life 80 s, but upright 0.07 — it feeds lying down; e45238 0.26. wkrx 1.03M 0.15/0.11 (no gain over s2 → worker-extrinsic not the fix). s3/s4 0.4–0.6M: 0.03–0.27 charges, s4 still upright ≈0. Plan: when e45229 finishes, render it; render e45237 at ~1.5M if charges hold. Next ~23:10.

### Check 2026-12-02 22:40 JST
e45229 COMPLETED 3M: final 0.52 charges/life, upright 0.58, life 63 s — best HRL so far (still below 1 charge). e45237 smooth-gaze flat 1.22M: 1.20 charges, upright 0.08 (feeds lying down); e45238 0.18 (seed spread large). wkrx 1.14M 0.26/0.10. s3 agent-gaze 0.5–0.7M: 0.03–0.20; s4 v2 0.7M: 0.10–0.20, upright ≈0. Render job 4851911 (V100): e45229 final + e45237, 40 s, gated voice, new template → vid_1202n. Archive e45229 after the rollout.
22:55 JST: render 4851911 done. e45229 clip: ±4° 74–77% of time, calling 34–45%, no charge in 40 s. e45237 clip: lying (±4° 1–3%), robot 1 docks 4×, calling 4–7%. Both added to the artifact ("Late evening" section). e45229 archived to bucket (ckpt + slurm logs verified) and deleted from /work.

### Check 2026-12-02 23:55 JST
e45237 (flat, smooth gaze) 1.47M: **2.27 charges/life, life 101 s**, upright 0.14 — charge criterion passed twice over, upright still failing (feeds lying down). Its seed twin e45238 is stuck at 0.10: large seed spread. wkrx HRL 1.26M: 0.11/0.13 charges, upright 0.38/0.56 — no feeding. s3 agent-gaze 0.64–0.9M: 0.01–0.15; s4 v2 0.9M: 0.10–0.18, upright ≈0.
Decision: HRL has never run with smooth gaze, and smooth gaze is the only change that unlocked charging in flat. Launched e45247/48 = s2 HRL recipe with gaze_mode smooth (tau 0.08), otherwise identical to e45229 (V100, 3 CPU / 24G). Hypothesis: HRL keeps its balance (~0.6) and now feeds; expected ≥0.5 charges/life by 1.5M.

### Check 2026-12-03 00:55 JST
All 14 running. e45237 1.67M: 2.84 charges/life, life 109 s, upright 0.15 (still feeds lying). e45238 0.05 (seed stuck). wkrx 1.37M 0.06/0.24. s3 agent-gaze 0.74–1.04M: 0.04–0.15; s4 v2 ~1.05M: 0.07–0.13, upright ≈0 except e45243 0.15 (first v2 run off the bumpers). New HRL smooth-gaze e45247/48 0.14M: too early. Next ~02:00.

### Check 2026-12-03 01:55 JST
e45237 1.87M: 2.82 charges/life, life 109 s, upright 0.14 (plateaued on charging, still lying). e45238 0.11. s3 0.84–1.18M: 0.06–0.20; s4 v2 1.2M: 0.09–0.15, e45243 upright 0.25 rising. HRL smooth gaze e45247/48 0.29M: 0.13/0.14 charges already (s2 HRL with saccades had ~0 at this age), e45247 upright 0.40.
Decision: cancelled wkrx reference e45235/36 at 1.47M (0.06/0.29 charges, no better than s2 HRL at the same age → worker extrinsic reward is not the missing piece); archived both. Launched e45249/50 = smooth-gaze flat seeds 2/3 (P100, excl. el7 nodes) to measure how reliable the e45237 result is, given e45238 is stuck at ~0.1.

### Check 2026-12-03 02:55 JST
All 14 running. e45237 2.09M: 3.12 charges/life, life 111 s, upright 0.10. e45238 0.07. s4 HRL v2 e45243 1.39M: charges 0.30, upright 0.45 (rising; first v2 run balancing) — watch. Others s3/s4 0.06–0.21. HRL smooth e45247/48 0.45M: 0.08/0.16. New flat smooth seeds e45249 0.14M already 0.51 charges, e45250 0.0. Next ~04:00.

### Check 2026-12-03 03:55 JST
All running. e45237 2.29M: 3.71 charges/life, life 113 s, upright 0.08. e45238 0.01 (dead seed). Agent-gaze (option 2) arms all low at ~1.05–1.56M: s3 flat 0.15/0.06, s3 HRL 0.15/0.06, s4 0.16–0.23 — like the saccade arm, so jumpy gaze of either kind looks like the blocker; smooth is the only gaze that fed. e45243 (v2 HRL) upright 0.48. HRL smooth e45247/48 0.6M: 0.26/0.19 (ahead of saccade HRL at same age). Flat smooth seeds e45249/50 0.27M: 0.23/0.09. If s3/s4 stay ≤0.2 at 2M, cancel them and spend slots on smooth-gaze seeds. Next ~05:00.

### Check 2026-12-03 04:55 JST
All running. e45237 2.49M: 4.70 charges/life, life 118 s, upright 0.09. **HRL smooth gaze e45247 0.74M: 0.52 charges/life, life 73 s, upright 0.31** — already equals the saccade HRL's final (e45229, 3M); e45248 0.20. Agent-gaze s3/s4 1.15–1.7M: 0.04–0.28 (e45243 upright 0.51). Flat smooth seeds e45249/50 0.4M: 0.22/0.05. Next ~06:00.

### Check 2026-12-03 05:55 JST
All running. e45237 2.69M: 5.40 charges/life, life 133 s, upright 0.11. HRL smooth e45247/48 0.9M: 0.44/0.20, upright 0.31/0.38. Agent-gaze s3/s4 1.25–1.87M: 0.07–0.26 (s3 flat 0.13/0.07 at 1.75M). Flat smooth seeds e45249/50 0.55M: 0.05/0.10 — so far 1 of 4 smooth-gaze flat seeds feeds. Next ~07:00 (s3/s4 cancel decision at 2M).

### Check 2026-12-03 06:55 JST — agent-gaze verdict, s5 launched
e45237 2.89M: 4.84 charges/life, life 132 s, upright 0.13. HRL smooth e45247 1.04M: 0.55 charges, life 69 s, upright 0.31; e45248 0.19/0.39.
Agent gaze (option 2) at ~1.9–2.0M fails to feed in every arm: s3 flat 0.07/0.08, s4 flat (v2) 0.21/0.16 with upright 0.00, s4 HRL e45244 0.11/upright 0.08. **Cancelled e45241/42/44/45/46 and archived them** (bucket verified, /work cleaned). Kept e45243 (v2 HRL: 0.21 charges, upright 0.56 — the only v2 run that balances) and s3 HRL e45239/40 (1.35M, HRL learns slower; judge at 2M).
Conclusion so far: across saccade (s2) and agent-timer (s3/s4) gaze, only smooth gaze has fed (flat e45237, HRL e45247). Likely reason: a jumping gaze makes the retina image (and hence the world model's input) change discontinuously, so the charger is harder to track and approach. Option 1 (manager saccades) remains for later.
Launched s5 = Tojo v2 body + smooth gaze (tau 0.08), everything else as s2: flat e45251/52 (P100), HRL e45253 (P100) / e45254 (V100, pending on resources). Hypothesis: the wider balance range plus smooth gaze gives both feeding and more upright time than v1; expected ≥0.5 charges by 1.5M (flat) and upright >0.5 (HRL).

### Check 2026-12-03 07:55 JST
e45237/38 COMPLETED 3M. e45237 final: 4.59 charges/life, life 133 s, upright 0.13 (passes charges, fails upright); e45238 final 0.10 (never learned to feed). e45238 archived. **HRL smooth e45247 1.2M: 0.96 charges/life, life 84 s, upright 0.37** — best HRL ever, close to the charge criterion; e45248 0.26. s3 HRL 1.46M 0.20/0.07; e45243 v2 HRL 2.14M 0.09 (upright 0.55). Flat smooth seeds 3/4 0.13/0.08 at 0.85M. s5 (v2+smooth) 0.1–0.14M: too early. Render 4852134: e45237 final + e45247, 60 s → vid_1203m; archive e45237 after.
08:15 JST: render 4852134 done (60 s). e45247 clip: robot 1 docks 9×, ±4° 49%; robot 2 never docks (E→0.37), calls 50%. e45237 clip: docks 8×/3×, ±4° 15–22%. Both on the artifact ("Morning, 3 Dec"). e45237 archived (ckpt verified), deleted from /work.

### Check 2026-12-03 09:10 JST
**HRL smooth e45247 1.39M: 1.07 charges/life (charge criterion passed), life 86 s, upright score 0.39** (the 60 s clip had robot 1 within ±4° 49% of the time, robot 2 32% — upright criterion not yet met). e45248 0.28. s3 HRL agent-gaze 1.59M 0.21/0.03. Flat smooth seeds 3/4 at 1.0M 0.15/0.08 (still 1/4 flat seeds feeds). s5 v2+smooth 0.23–0.33M: 0.06–0.21, upright 0 (lying, as v2 did early).
Cancelled e45243 (v2 HRL agent gaze, 2.34M, 0.05 charges despite upright 0.60) and archived it. Launched e45255 = HRL smooth gaze seed 2 (V100) to see how reliably HRL+smooth feeds (1 of 2 seeds so far).

### Check 2026-12-03 10:10 JST
All 11 running. HRL smooth e45247 1.55M: 0.83 charges (dipped from 1.07; 30-life noise), upright 0.40; e45248 0.23. New HRL smooth seed e45255 0.14M: 0.45 charges already. s3 HRL agent-gaze 1.69M 0.21/0.08 (cancel at 2M if unchanged). Flat smooth seeds 3/4 1.17M 0.13/0.03. s5 v2+smooth 0.33–0.48M: 0.05–0.22, still lying (upright 0). Next ~11:10.

### Check 2026-12-03 11:10 JST
All 11 running. HRL smooth e45247 1.70M: 1.19 charges/life, life 73 s, upright 0.42 (charge criterion held); e45248 0.23; e45255 0.28M 0.17. s3 HRL agent-gaze 1.79M 0.24/0.15, upright ~0.5. Flat smooth seeds 3/4 1.3M 0.14/0.00. s5 v2+smooth 0.44–0.64M: 0.09–0.25, upright ≈0. Next ~12:10 (s3 HRL cancel at 2M).

### Check 2026-12-03 12:10 JST
HRL smooth e45247 1.85M: **1.35 charges/life**, life 74 s, upright 0.38; e45248 0.33; e45255 0.41M 0.14. Cancelled s3 HRL agent-gaze e45239/40 at 1.89M (0.22/0.28 charges, upright 0.49) and archived — agent-gaze is now closed in all arms. Flat smooth seeds 3/4 1.45M 0.07/0.17 (still 1/4). s5 v2+smooth 0.5–0.8M: 0.10–0.31, upright ≈0. Slots left free (no new hypothesis worth the GPUs yet). 9 runs live.

### Check 2026-12-03 13:10 JST
9 running. **HRL smooth e45247 2.0M: 1.76 charges/life, life 84 s, upright 0.38** (still rising); e45248 0.37; e45255 0.54M 0.09. Flat smooth seeds 3/4 1.6M 0.03/0.21. s5 v2+smooth 0.6–0.9M: 0.03–0.22, upright 0–0.10 (v2 still mostly lying). Next ~14:10.

### Check 2026-12-03 14:10 JST
9 running. **HRL smooth e45247 2.14M: 2.33 charges/life, life 95 s**, upright score 0.35 (flat-lining; the upright criterion is the remaining gap — not changing the reward without Alex, since tilt penalty 0 was a deliberate round-2 choice). e45248 0.28, e45255 0.68M 0.08 (upright 0.47). Flat smooth seeds 3/4 1.7M 0.08/0.20. s5 v2+smooth 0.74–1.08M: 0.13–0.30, upright 0–0.12. Plan: render e45247 again near 3M with a proper ±4° upright fraction.

### Check 2026-12-03 15:05 JST
9 running. HRL smooth e45247 2.29M: 2.70 charges/life, life 106 s, upright 0.34. e45248 0.11, e45255 0.04 (upright 0.39) → HRL+smooth feeds in 1 of 3 seeds so far, flat+smooth in 1 of 4. s5 v2+smooth flat e45252 1.16M 0.45 (rising), others 0.13–0.18. Next ~16:05.

### Check 2026-12-03 16:05 JST
HRL smooth e45247 2.45M: 2.43 charges/life, life 95 s, upright 0.30. e45248 0.16, e45255 0.98M 0.07. s5 v2+smooth flat e45252 1.30M: 0.80 charges, life 75 s (feeding, lying: upright 0.03); e45251/53/54 0.14–0.17.
Cancelled flat smooth seeds e45249/50 at 2.0M (0.22/0.17) and archived: **smooth-gaze flat feeds in 1 of 4 seeds (v1 body)**. 7 runs live.

### Check 2026-12-03 17:05 JST
7 running. HRL smooth e45247 2.6M: 2.29 charges, life 93 s, upright 0.29; e45248 rising 0.49; e45255 1.13M 0.07 (upright 0.55). s5 v2 flat e45252 1.45M: 0.98 charges, life 77 s, upright 0.02 (feeds lying); e45251/53/54 0.20–0.29. Next ~18:05; e45247 reaches 3M ~19:30 → final render then.

### Check 2026-12-03 18:05 JST
7 running. HRL smooth e45247 2.76M: 2.39 charges, life 89 s, upright 0.29; **e45248 2.71M reached 1.00 charges/life (life 77 s)** → HRL+smooth now feeds in 2 of 3 seeds. e45255 1.28M 0.05 (upright 0.58). s5 v2: flat e45252 0.57 (dip), others 0.15–0.28, upright ≤0.13. Next ~19:05; render e45247 at 3M.

### 2026-12-03 ~18:40 JST — v2 body becomes the default (Alex)
configs.yaml arena `body: v2`, arena.py defaults → v2. Old rollouts/tools still fall back to v1 when a file has no body key. **Caution:** live v1 runs e45247/48/55 were launched without an explicit `--env.arena.body`, so if one must be resumed, add `--env.arena.body v1` or it would switch body.
Lift-off test (scratchpad v2test/liftoff.py, open-loop drive from rest on a bumper, 4 spawns each): v2 rests at +18.9/−15.5° and full drive toward the lean (or a 0.25 s back-kick, or rocking) brings it through vertical in every spawn, just like v1 from +9.2/−6.8°. So v2 is physically able to stand up; lying in s5 is learned. Cause: nothing in the reward prefers upright (tilt penalty 0 since round 2), and resting on the wide v2 bumper is stable and pain-free, while balancing risks falls (impact pain).
Decision (Alex 12-03): **charge only upright** — new env option `env.arena.charge_upright_frac` (configs.yaml default 0.7): the pad charges only while |tilt| < 0.7 × that side's bumper angle (v2: < 13.2° forward / < 10.9° back), on top of the stillness rule. No new reward term. Verified (v2test/charge_upright.py): robot lying still on the pad at +18.9° charges with frac 0, not with 0.7.
Cancelled s5 (v2+smooth, no rule; e45251–54 at 1.1–1.7M, 0.15–0.6 charges, upright ≈0, all lying) and archived. Launched **s6 = v2 body + smooth gaze + charge_upright_frac 0.7**, otherwise s2: flat e45256/57 (P100), HRL e45258 (P100) / e45259 (V100, pending). Hypothesis: lying-feeding no longer pays, so upright and feeding are learned together; expected upright score >0.3 with charges >0.5 by 1.5M. Risk: slower first feeding.
Video: tools/arena_video.py now draws an immediate-reward strip under the battery (last 4 s, signed sqrt scale, ±0.02 full, green above / vermilion below zero, current value in a fixed mono slot).

### Check 2026-12-03 19:25 JST
HRL smooth (v1) e45247 2.96M: 2.08 charges, life 79 s, upright 0.38; e45248 2.90M: 1.33 charges, upright 0.34 — both near 3M, render + archive after. e45255 1.47M 0.14 (upright 0.59). s6 (v2 + charge-upright) just started, no episodes yet; e45259 pending (V100 busy). Reward-strip test render running.

### Check 2026-12-03 20:05 JST
**HRL smooth (v1) e45247 COMPLETED 3M: 2.18 charges/life, life 81 s, upright 0.38; e45248 COMPLETED: 0.99 charges, life 66 s, upright 0.34.** e45255 1.58M 0.08 (upright 0.55) → HRL+smooth feeds in 2 of 3 seeds. Final renders (60 s, reward strip) job 4852953 → vid_1203e; archive both after. s6 (v2+charge-upright) at 67–95k steps, no episodes yet; e45259 moved V100→P100 (was stuck on priority), now running.
20:30 JST: final renders done (vid_1203e). e45247 clip: docks 4×/12×, ±4° 33–41%, calling 30–45%; e45248 clip: no docking, ±4° 40%. e45247 video (with reward strip) on the artifact ("Evening, 3 Dec"); artifact hit its 256 MB cap, so 5 unreferenced old clips were removed from it. e45247/48 archived (ckpt verified), deleted from /work.

### Check 2026-12-03 21:05 JST
5 running. e45255 (HRL smooth v1, seed 2) 1.73M: 0.09 charges, upright 0.53 — the non-feeding seed. s6 (v2 + charge-upright) 0.1–0.23M: no charges yet, upright score 0 (but see note). Note: the logged `upright` score used v1's THETA_LO/HI; made body-aware (uses the body's bumper angles) for runs launched from now — s6 still logs the v1-scaled score, so for s6 I will judge upright from rollouts (|θ|<4°).

### Check 2026-12-03 22:05 JST
5 running. e45255 1.88M 0.09 charges (seed 2 non-feeder; cancel at 2M). s6 v2+charge-upright 0.2–0.37M: 0–0.04 charges, (v1-scaled) upright ≈0 — early; first charge seen in e45256. Next ~23:00.

### Check 2026-12-03 23:05 JST
Cancelled e45255 (HRL smooth v1 seed 2) at 2.02M: 0.17 charges, upright 0.45 → archived. **Smooth-gaze HRL (v1) final tally: 2 of 3 seeds feed (e45247 2.18, e45248 0.99 charges/life at 3M), upright score 0.34–0.38; flat 1 of 4.** Only s6 (v2 + charge-upright) left: 0.3–0.5M, 0–0.04 charges — early. 4 runs live.

### Check 2026-12-04 00:05 JST — s7 launched
s6 (v2 + charge-upright, bumper spawn) 0.4–0.66M: charges 0/0/0/0.09 (e45259 HRL first to feed), upright ≈0 (v1-scaled). Concern: every life starts lying on a bumper (_spawn pitch = bumper angle), so with v2 the agent must first discover a full-drive stand-up before it ever experiences being upright and able to charge.
New env option `env.arena.spawn` ∈ {bumper (default, as before), upright} (pitch 0 at spawn; verified the robot sits at 0° until perturbed). Launched **s7 = s6 + spawn upright** on V100: flat e45260/61, HRL e45262/63. Hypothesis: starting upright gives balance experience from step 0, so upright feeding appears sooner than s6; expected charges >0.2 and rollout |θ|<4° >30% by 1M. Reward unchanged (no tilt penalty).

### Check 2026-12-04 01:05 JST
8 running. s6 (v2, charge-upright, bumper spawn) 0.5–0.8M: charges 0/0/0/0.09, upright ≈0 — flat at 0.8M feeds less than v1 smooth flat did at 0.6M (0.3). s7 (upright spawn) 0.14–0.2M: 0 charges, upright 0.02–0.03 (spawn upright, fall within the life). Next ~02:00.

### Check 2026-12-04 02:05 JST
8 running. s6 (bumper spawn) 0.6–0.95M: charges 0.07/0.03/0.00/0.08, upright 0–0.07. s7 (upright spawn) 0.3–0.4M: charges 0.03/0.12/0.05/0.01, upright 0.01–0.13 — e45261 (flat) 0.12 charges + 0.13 upright at 0.4M, ahead of every s6 run at twice the steps. Early hint that upright spawn helps. Next ~03:00.

### Check 2026-12-04 03:05 JST
8 running. s6 (bumper spawn): e45256 1.08M 0.19 charges, upright 0.13 (first s6 run standing to feed); others 0–0.03. s7 (upright spawn): **HRL e45262 0.44M: 0.17 charges, upright 0.35** (v1-scaled; best v2 balance so far); flat e45261 0.13/0.14; e45260/63 ≈0. Next ~04:00.

### Check 2026-12-04 04:05 JST
8 running. **s7 HRL e45262 0.60M: upright 0.56** (v1-scaled score, so stricter than needed for v2) with 0.11 charges — v2 robots balancing. s7 flat e45261 0.81M 0.17/0.14; s6 flat e45256 1.22M 0.24/0.17; rest 0.03–0.07 charges. Next ~05:00.

### Check 2026-12-04 05:05 JST
8 running. **s7 HRL (upright spawn) e45262 0.75M: upright 0.65, charges 0.14; e45263 upright 0.27, charges 0.19** — HRL+v2 balances best. s7 flat e45260/61 1.0M: 0.03/0.06. s6: e45256 1.36M 0.21/0.13, e45259 (HRL) 0.91M 0.09/0.21, others ~0. Feeding still the gap on v2 (needs standing still on the pad). Next ~06:00.

### Check 2026-12-04 06:05 JST
8 running. **s7 HRL both balance: e45262 0.90M upright 0.65 / charges 0.15, e45263 upright 0.53 / 0.22.** s7 flat e45261 1.23M 0.19/0.22, e45260 0. s6: e45256 1.5M 0.19/0.10, e45259 1.0M 0.11/0.24, e45257/58 ≈0. Rendering e45262 (40 s, current code, reward strip) → vid_1204m.
06:15 JST: e45262 clip (v2, 0.9M): ±4° 72%/55%, within charge band 100%/97%, no docking in 40 s, calling 26–32%. On artifact ("Night, 4 Dec").

### Check 2026-12-04 07:05 JST — upright spawn wins, s6 cancelled
s7 HRL (upright spawn) 1.05M: e45262 upright 0.65 / charges 0.24 / life 58 s, e45263 0.61 / 0.21. s7 flat 1.43M: e45261 0.24/0.11, e45260 0/0. s6 (bumper spawn) at 1.1–1.65M: flat 0.02–0.14 upright, 0.03–0.07 charges; HRL 0.16–0.26 upright, 0.03–0.08 charges.
**Verdict: on v2, upright spawn is needed (s7 HRL upright ~0.6 vs s6 ≤0.26 at the same age).** Cancelled s6 e45256–59 and archived. Launched e45264/65 = s7 HRL seeds 2/3 (P100). Open problem on v2: feeding (0.2 charges/life at 1M; v1 smooth HRL had ~1.0 at 1.2M).

### Check 2026-12-04 08:05 JST
6 running. s7 HRL 1.21M: e45262 upright 0.69 / charges 0.27, e45263 0.70 / 0.10 — balance solid (v1-scaled score), feeding slow. s7 flat 1.65M: e45261 0.23/0.21, e45260 0/0 (dead seed; cancel at 2M). New HRL seeds e45264/65 0.1M. Next ~09:00.

### Check 2026-12-04 09:05 JST
s7 flat e45261 1.86M: **0.54 charges/life, life 72 s**, upright 0.21 (first v2 run feeding meaningfully, upright via the charge rule). e45260 cancelled at 1.86M (0 charges, 0 upright — dead seed), archived. s7 HRL 1.37M: upright 0.70/0.72, charges 0.10/0.13 — balances, does not feed yet; judge at ~1.8M (v1 HRL took ~1.2M). HRL seeds e45264/65 0.2M. 5 runs live.

### Check 2026-12-04 10:05 JST
**s7 flat e45261 (v2, upright spawn, charge-upright) 2.07M: 1.03 charges/life, life 82 s** — first v2 run past the charge criterion (it must stand near-upright and nearly still on the pad to charge). Upright score 0.18 (v1-scaled; a rollout will give the real ±4° fraction). s7 HRL 1.52M: upright 0.72/0.68, charges 0.11/0.14 — balances, does not feed; if still <0.3 at ~1.8M, diagnose (manager goals vs pad, stillness while balancing). HRL seeds e45264/65 0.31M. Rendering e45261 (60 s) → vid_1204m.
10:15 JST: e45261 clip (v2 flat, 2.07M, 60 s): docks 5×/8×, within charge band 79–81%, ±4° 53%/22%, calling 9–14%. On artifact ("Night, 4 Dec").

### Check 2026-12-04 11:05 JST
s7 flat e45261 2.28M: **1.31 charges/life, life 83 s**. s7 HRL 1.67M: upright 0.72/0.69, charges 0.18/0.13. HRL seeds e45264/65 0.41M ≈0.
Diagnosis (rollouts): flat e45261 robots spend ~50% of the clip within 0.3 m of the pad, crawl at 0.07–0.09 m/s there and are within the charge band 61–80% → they dock. HRL e45262 (0.9M clip) never comes within 0.35 m of the pad (min dist 0.35/0.94 m) → the HRL failure is navigation, not stillness or posture — the same failure v1 HRL had before smooth gaze (it then fed from ~1.2M). v2 HRL may just be slower because balancing takes longer; decision at ~2M (≈13:00): if still <0.3 charges, launch an HRL variant (candidates: manager exploration bonus off / goal_hold shorter, or worker extrinsic fallback, labelled).

### Check 2026-12-04 12:05 JST — s8 HRL fix variants
s7 flat e45261 2.49M: **2.02 charges/life, life 89 s**. s7 HRL 1.82M: upright 0.69/0.69, charges 0.24/0.07 (no feeding; navigation failure per 11:05 diagnosis). HRL seeds e45264/65 0.51M: 0.03–0.04.
Launched s8 = s7 HRL (v2, upright spawn, charge-upright, smooth gaze) + one change, V100: `noexpl` e45266/67 (agent.mgr_expl_weight 0 — best early HRL feeding in round 1, e45206), `mh3` e45268/69 (agent.mgr_horizon_scale 3 → manager 12 s, worker 4 s; more time per goal to balance and travel). Hypothesis: the manager's exploration bonus keeps goals away from the pad / the 4 s worker horizon is too short to reach it while balancing; expected ≥0.5 charges by 1.5M in at least one arm with upright ≥0.5. Worker-goal-only rule kept (no wkrx).

### Check 2026-12-04 13:05 JST
9 running. **s7 flat e45261 2.71M: 3.81 charges/life, life 115 s**, upright 0.27 (v1-scaled). s7 HRL ~2.0M: e45262 0.35 charges (rising slowly), e45263 0.04; both upright ~0.7. HRL seeds e45264/65 0.6M 0.07–0.08. s8 variants 0.15M, too early. Next ~14:00.

### Check 2026-12-04 14:05 JST
9 running. s7 flat e45261 2.93M: 4.72 charges/life, life 126 s (finishing; final render + archive next). s7 HRL 2.1M: 0.25/0.21 charges, upright 0.70/0.73 — not feeding (fails criterion). s7 HRL seeds 0.7M 0.06–0.09. s8 variants 0.3M: 0–0.06, early.
14:35 JST: **e45261 COMPLETED 3M (v2 flat, upright spawn, charge-upright): 4.72 charges/life, life 126 s.** Final 60 s clip: docks 9×/7×, but within charge band only 38–46% and ±4° 7–12% — between charges it lies on the bumper again (stands to feed, not to live). Upright criterion fails. Video on artifact; archived (ckpt verified), deleted from /work. Takeaway: charge-only-upright makes standing instrumental for feeding but gives no reason to stay up between charges.

### Check 2026-12-04 15:05 JST
8 running (all HRL, v2). s7 HRL 2.28M: charges 0.25/0.35, upright 0.71/0.72. s7 HRL seeds 0.82M: 0.09/0.13, upright 0.37/0.33. s8 noexpl 0.45M: 0.01/0.06 (e45267 upright 0.24); s8 mh3 0.44M: 0/0.04. Open question for Alex: flat v2 feeds (4.7/life) but lies between charges; HRL v2 stands (~0.7) but barely feeds. Next ~16:00.

### Check 2026-12-04 16:05 JST
8 running. s7 HRL 2.44M: 0.12/0.42 charges, upright ~0.68. s7 HRL seeds 0.92M: 0.08/0.11, upright 0.44. s8 noexpl 0.6M: 0.15/0.14 charges, upright 0.29/0.43 (ahead of s7 at the same age: 0.2M-older s7 seeds had ≤0.13); s8 mh3 0.6M: 0.03/0.01, upright 0.02 (mh3 slows balance). Next ~17:00.

### Check 2026-12-04 17:05 JST
8 running. s7 HRL 2.6M: e45263 0.51 charges (rising), e45262 0.12; upright 0.67. s7 seeds 1.0M: 0.07/0.13. **s8 noexpl 0.75M: 0.17/0.24 charges, upright 0.50/0.54** — best HRL-v2 trajectory so far. s8 mh3 0.74M: upright 0.03 — mh3 does not learn to balance; cancel at 1M if unchanged. Next ~18:00.

### Check 2026-12-04 18:05 JST
s7 HRL 2.74M: 0.20/0.36 charges, upright 0.63/0.65 (finish 3M ~20:00 → render + archive). s7 seeds 1.13M: 0.06/0.29. s8 noexpl 0.9M: charges dipped to 0.05/0.07, upright 0.52/0.53. **Cancelled s8 mh3 e45268/69 at 0.89M** (upright 0.14/0.04 — the 12 s manager slows balance learning) and archived. 6 runs live; V100 slots left free.
Summary so far for v2: flat feeds (e45261 4.7/life) but lies between charges; HRL stands (~0.65) but feeds ≤0.5/life. Neither meets both criteria.

### Check 2026-12-04 19:05 JST
6 running. s7 HRL 2.9M: 0.27/0.39 charges, upright 0.62/0.65 (finish ~19:45; render e45263 final, archive both). s7 seeds 1.23M: 0.06/0.26, upright 0.49/0.57. s8 noexpl 1.05M: 0.05/0.08, upright 0.55 — noexpl not ahead of s7 any more.

### Check 2026-12-04 21:00 JST
**s7 HRL e45262/63 COMPLETED 3M: charges 0.21/0.43, upright 0.64/0.66, life 55–61 s** — HRL on v2 stands but does not feed. Final e45263 clip (vid_1204h, 60 s): ±4° 87%/62%, within charge band 98–100%, never closer than 0.56 m to the pad, energy 0.36–0.40 at the end → navigation, not posture, is the HRL-v2 gap. Both archived (ckpt verified). The artifact https://claude.ai/artifact/WVrGtf4KpNqn4xrBdHVsXx is no longer reachable for this account (deleted or unshared, 20:5x JST), so this video was not published.
4 running: s7 HRL seeds e45264/65 1.4M (0.05/0.15 charges, upright 0.56/0.66); s8 noexpl e45266/67 1.35M (0.17/0.12, upright 0.68/0.63).
21:05 JST: slide-kit artifact https://claude.ai/artifact/HFJ1v4FdmqwXgLCXBrKFpm is also no longer reachable (deleted or unshared). Local sources remain in the session scratchpad (robots_feel.html, kit/) and /work/.../affect_scratch/pres.

### Check 2026-12-04 22:00 JST
4 running (HRL v2, upright spawn). s7 seeds 1.5M: 0.14/0.29 charges, upright 0.61/0.66. s8 noexpl 1.5M: 0.11/0.08, upright 0.69/0.64 — noexpl gives no feeding gain on v2. All HRL v2 arms stand but do not navigate to the pad. No new arm launched: the remaining levers (worker extrinsic reward, an incentive to stay upright for flat) are design choices for Alex. Next ~23:00.

### 2026-12-04 22:57 JST check
- e45264 1.60M ch/life 0.19 up 0.54 · e45265 1.61M 0.25/0.64 · e45266 (noexpl) 1.70M 0.11/0.63 · e45267 (noexpl) 1.63M 0.06/0.68. All running, no crashes.
- Flat vs last check: still standing, still not navigating to the pad. Decision at ~2M (next check): cancel+archive arms <0.3 ch/life with no upward trend. No new arm (levers still pending Alex).

### 2026-12-04 23:56 JST check
- e45264 1.70M ch/life 0.17 up 0.53 · e45265 1.70M 0.18/0.64 (both drifting down from 0.19/0.25). e45266 (noexpl) 1.86M 0.10/0.65 · e45267 1.78M 0.06/0.67.
- Cancelled + archived e45266/e45267 (noexpl): flat at ≤0.1 ch/life for 1M steps, no gain over s7. Bucket copies verified (slurm_logs, metrics.jsonl, ckpt/latest); /work dirs removed.
- s7 arms get until ~2.1M (next check); cancel then if still <0.3. V100 slots freed; no new arm pending Alex's choice (worker extrinsic vs flat upright incentive).

### 2026-12-05 00:57 JST check — HRL v2 batch closed
- e45264 1.80M ch/life 0.13 up 0.62 · e45265 1.80M 0.17/0.67. Feeding fell steadily over the last 3 checks (0.19→0.13, 0.25→0.17) while upright held. Cancelled + archived both (bucket verified, /work removed).
- Summary of HRL v2 (upright spawn, charge-upright 0.7), 6 seeds: upright 0.53–0.69 (passes), charges/life 0.06–0.43 (fails); robots never approach the pad. Flat v2 e45261 feeds 4.7/life but lies between charges.
- No runs live. Next arm waits on Alex: (a) worker extrinsic energy reward for HRL, or (b) an upright incentive for flat between charges.

### 2026-12-07 21:27 JST — Alex: smaller pad radius, lower stop speed, no balance needed to charge, slower charging, calmer DA
- Env (configs.yaml arena + Arena defaults): charger_r 0.15→0.08 m (pad disc is 0.05 m), still 0.30 (runs)→0.10 of top wheel speed, charge_upright_frac 0.7→0 (off), charge_s 3→10 s for a full charge (charge_max_s 6→20 s). Sim check: still robot on pad, 0.4→0.68 in 3 s, 0.95 in 6 s, full ~10 s.
- DA readout (embodied/core/feelings.py): critic jitter per step (std dV 0.04) is ~4× the charging reward (0.01/step), and the 60 s z-score blew it to full range; DA was even lower while charging (0.26 vs 0.49). Now TD error faded over 2 s / fixed scale 0.005 (da_scale; 0 = old z-score). On e45261's clip: jitter 2.1→0.3 per s, corr with "reward + ΔV over 1 s" 0.61→0.79, no dip while charging. Readout only, no retraining needed for this.
- Launched s9 (v2, spawn upright, new charging, impact 0.25, no tilt penalty): flat e45270 (4858298, V100) / e45271 (4858299, V100); HRL e45272 (4858300, P100) / e45273 (4858301, P100).

### 2026-12-07 ~21:50 JST — ACh smoothed; s9 relaunched with the new readout live
- ACh (feelings.py): prior entropy was z-scored raw; per-step noise (std ~2.4 nats) ~5x its slow variation, so ACh jumped ~9 full-scale steps/s. Now faded over 1 s first (ach_s; jitter ~50x lower, std ~0.1 left).
- The faces/voices seen and heard by the other robot during training come from this readout, so the s9 runs were restarted with both DA and ACh fixes live: cancelled e45270/72/73 (minutes old; archived, /work removed; e45271 never started) and launched flat e45274 (4858342) / e45275 (4858343) on V100, HRL e45276 (4858344) / e45277 (4858345) on P100. Same config as s9 otherwise.

### 2026-12-07 22:50 JST check
- e45274 (flat) 0.21M: 0.02 ch/life, upright 0.02, life 49 s, r_imp −1.8 (early, lying). e45276 (HRL) 0.10M: 0 ch, upright 0.01. e45277 0.10M no episodes yet. No crashes.
- e45275 was pending on V100 (Resources); moved to P100 (4858343, now running on gpu14).

### 2026-12-07 23:50 JST check
- e45274 (flat) 0.43M 0.02 ch/life, up 0.02 · e45275 (flat) 0.14M 0/0.03 · e45276 (HRL) 0.20M 0/0.02 · e45277 (HRL) 0.20M 0/0.02. All lying (impact −1.4…−2 per life, from falling after the upright spawn). No crashes.
- Watch: without the charge-upright rule nothing rewards standing on v2; if upright stays ~0 by ~1M (HRL s7 was ~0.6 then), that confirms lying is the attractor again.

### 2026-12-08 00:49 JST check
- e45274 (flat) 0.64M 0.02 ch/life up 0.02 · e45275 (flat) 0.28M 0.03/0.02 · e45276 (HRL) 0.30M 0/0.02 · e45277 (HRL) 0.30M 0.04/0.02. No crashes. Early clips (e45274 ~0.55M, e45277 ~0.25M) published: both lie the whole minute, ≥0.8 m from the pad.
- NA/5-HT jitter checked on the new readout: 5-HT 0.03/s, NA 0.4–0.5/s (0.3 s fade), ACh 0.15–0.2/s, DA 0.03–0.3/s; NA left as is (offered 1 s to Alex).

### 2026-12-08 01:48 JST check
- e45274 (flat) 0.85M 0.02 ch/life up 0.02 · e45275 (flat) 0.42M 0.06/0.02 · e45276 (HRL) 0.40M 0/0.04 · e45277 (HRL) 0.40M 0.03/0.02. All lying, no feeding yet; no crashes.
- Videos: P/A/D equation line + clearer PAD panel (bigger dot, values in fixed slots, muted NM bars) in tools/arena_video.py; artifact videos re-rendered. Slide kit chain figure now shows U = KL(q‖p) − H[p] for NA and H[p] for ACh.

### 2026-12-08 02:47 JST check
- e45274 (flat) 1.06M 0.02 ch/life up 0.01 · e45275 (flat) 0.56M 0.06/0.05 · e45276 (HRL) 0.50M 0/0.09 · e45277 (HRL) 0.50M 0.02/0.02. No crashes. Flat e45274 past 1M still lying and not feeding (s7 flat e45261 was at ~0.5 ch/life by 1M with the 0.15 m pad); smaller pad + still 0.10 make feeding much harder to discover. Keep to ~2M before judging.

### 2026-12-08 ~02:55 JST — Alex: supervise independently, schedule runs so something charges by tomorrow, videos in the artifact
- s9 (pad 0.08 m, still 0.10) not feeding by 1M flat. Hedge with s10 flat (same as s9 otherwise, new DA/ACh readout, no upright rule, 10 s charge): e45278 (4858576, V100) and e45279 (4858577, P100) at charger_r 0.12 / still 0.20 (halfway); e45280 (4858578, P100) at the old 0.15 / 0.30 as the safety arm. 7 GPUs in use (2 V100, 5 P100).
- Plan: keep s9 to ~2M; render a video of the first run that feeds > 1 charge/life and update the artifact.

### 2026-12-08 03:55 JST check
- s9: e45274 (flat) 1.31M 0.00 ch/life up 0.01 (dead so far) · e45275 (flat) 0.72M 0.02/0.06 · e45276 (HRL) 0.62M 0/**0.48** (started standing) · e45277 (HRL) 0.62M 0.01/0.02.
- s10: e45278 (flat, 0.12/0.20) 0.20M 0.23 ch/life · e45279 (flat, 0.12/0.20) 0.13M 0 · e45280 (flat, 0.15/0.30) 0.13M 0.24. No crashes.
- Launched e45281 HRL at pad 0.12/still 0.20 (V100) — HRL can learn to stand (e45276), so a looser pad may let it stand and feed.

**04:55 JST 12-08 check.** e45274 flat pad8 1.52M charges 0.00 (cancel at 2M); e45275 0.86M 0.00; HRL e45276 0.72M upright 0.67 but charges 0.02; e45277 0.71M 0; s10 flat e45278 (pad12) 0.41M 0.09, e45279 0.27M 0, e45280 (pad15/still0.30) 0.27M **0.33 and rising, life 60 s**; HRL e45281 0.15M 0. Pad 0.15 is the only arm clearly learning to feed, so launched e45282 (flat, pad15/still0.30, seed 5, P100) and e45283 (HRL, pad15/still0.30, seed 4, P100).

**05:55 JST 12-08 check.** All 10 running, no crashes. e45274 1.74M charges 0.08 (first nonzero, keep to 2M); e45275 1.00M 0; HRL e45276 0.82M upright 0.64, charges 0.02; e45277 0.82M 0; e45278 0.62M 0.09; e45279 0.41M 0; e45280 0.40M 0.25 (flat, was 0.33; noisy window); e45281 0.30M 0; e45282 0.13M 0.08; e45283 0.09M 0.08. Nothing above 0.5 yet; no changes.

**06:55 JST 12-08 check.** e45274 1.96M charges 0.00 → cancelled + archived. Everyone else ≤0.12 charges/life (e45280 fell 0.33→0.12; e45276 upright 0.68, 0 charges). Even pad 0.15/still 0.30 does not feed, while the old 3 s charge with pad 0.15/still 0.15 fed 4.7/life (e45261). Suspect the 10 s charge (3.3× smaller reward per step, must sit 10 s) blocks discovery. Hedge arms on V100: e45284 (flat, old charge: pad 0.15, still 0.15, charge_s 3/max 6, no upright rule, job 4858695) and e45285 (flat, middle: pad 0.10, still 0.15, charge_s 6/max 12, job 4858696).

**07:55 JST 12-08 check.** All 11 running. Charges/life ≤0.16 everywhere (e45285 0.16 at 0.2M; e45276 upright 0.70). Pad time fraction ≤0.008. Context: the earlier feeder e45261 also sat at ~0.15 charges/life and 0.002 pad time until 1.6M steps, crossed 0.7 at 1.9M and 4.7 at 2.9M, so feeding starts late; current runs are 0.2–1.3M and on that schedule. Note: `charges` counts only completed fills (full or charge_max_s), so with the 10 s charge it under-counts short visits. No changes; dead-arm cutoff moved to ~2.5M.

**08:55 JST 12-08 check.** All 11 running, no crashes. Charges/life 0.00–0.09 everywhere (oldest: e45275 1.42M 0.00, e45278 1.26M 0.03); HRL e45276 upright 0.73 at 1.12M, 0 charges. Still pre-feeding phase per the e45261 curve; no changes.

**09:55 JST 12-08 check.** All 11 running. Charges/life 0.00–0.14 (best e45284, old 3 s charge, 0.14 at 0.60M); oldest e45275 1.56M 0.00, e45278 1.47M 0.06; HRL e45276 upright 0.73, 0 charges. No changes.

**10:52 JST 12-08 check.** All 11 running. Charges/life 0.00–0.13 (e45284 0.13 @0.80M, e45281 HRL 0.12 @1.08M); oldest e45275 1.70M 0.00, e45278 1.68M 0.05. Still no feeding; e45275/e45278 reach the 2.5M cutoff in ~6 h.

**11:51 JST 12-08 check.** All 11 running. Charges/life 0.00–0.13 (e45278 0.13 @1.89M; e45284/e45285 0.11 @1.0M; e45280 0.10); e45275 1.84M 0.00; HRL e45276 upright 0.70, 0 charges. No feeding yet; no changes.

**12:50 JST 12-08 check.** e45275 (flat, strict pad 0.08/still 0.10) 1.98M charges 0.00 → cancelled + archived; the strict pad has produced no flat feeder in two seeds. Others 0.00–0.15 charges/life (e45284 0.15, e45280 0.13 with upright 0.24, e45279 0.12; e45278 2.10M 0.06); HRL e45276 upright 0.69, 0 charges. Still no feeding.

**13:51 JST 12-08 check.** 10 running. Charges/life 0.00–0.11 (e45279/e45280 0.11 @1.5M; e45278 2.31M 0.04; e45284 old-charge arm 0.06 @1.42M vs e45261's 0.17 at the same step). HRL e45276 upright 0.65, e45281 upright 0.39, both ~0 charges. No changes; e45278 to be cut at 2.5M if still flat.

**14:50 JST 12-08 check.** e45278 (flat, pad 0.12/still 0.20) 2.52M charges 0.02 → cancelled + archived. Others: e45280 0.17 (upright 0.24) @1.65M, e45284 0.13 @1.62M, e45279 0.11; HRL e45281 upright 0.50, e45276 0.65, ~0 charges. Still no feeder.

**15:51 JST 12-08 check — first feeder.** e45280 (flat, pad 0.15/still 0.30, 10 s charge, no upright rule) jumped to **0.57 charges/life, life 68 s** at 1.79M (was 0.17 at 1.65M), matching e45261's onset at ~1.8M. Rendering 60 s readout videos from its latest ckpt (3 rollout seeds, vid_1208f, P100 job). Others: e45284 0.15 (upright 0.27), e45279 0.09, e45282 0.08, e45283 0.06; HRL e45276 upright 0.68 / e45281 0.59, ~0 charges.

**16:38 JST 12-08 check.** e45280 still rising: **0.83 charges/life, life 75 s** at 1.91M. e45284 (old 3 s charge) 0.28 at 1.98M, upright 0.30. Others ≤0.06; HRL e45276/e45281 upright 0.67/0.55, ~0 charges. First render (vid_1208f, 60 s from full energy, 3 seeds) showed almost no charging: robots start full and only need the pad near the end of a ~70 s life. Re-render (vid_1208g, job 4860716): 4 × 180 s rollouts, pick the 60 s window with most pad time (scratchpad pick_window.py slices the npz), then video + voice.

**17:20 JST 12-08 — feeder video in the artifact (v58).** vid_1208g: best 60 s window (r204, s 64–124) of four 180 s rollouts from e45280 @1.97M: each robot ~9 s on the pad over several visits, batteries 63/74% → 91/100%; charges resting on the front bumper (tilt ~19°). New 8 Dec top section "first robot that charges under the new rules" + status line updated. Runs: e45280 0.78 @2.01M (life 76 s), e45284 0.23 @2.13M (upright 0.30), rest ≤0.11; HRL e45276/e45281 upright 0.68/0.54, ~0 charges.

**12-08 18:19 JST check.** e45280 (feeder) 0.65 charges/life @2.15M (life 71 s, upright 0.11), dipped from 0.78. e45284 0.18 @2.33M (upright 0.30). e45279 0.13 @2.17M. HRL e45276 upright 0.67 / 0 charges, e45281 0.59 / 0, e45277 0.17 / 0.04, e45283 0.15 / 0.06 @1.37M. e45282 0.03 @1.90M. e45285 (pad 0.10, 6 s) dead at 2.33M (0.01 charges, upright 0.02): cancelled, archived, deleted. Launched e45286 (job 4860748, V100) = e45280 config, seed 6, to get a second feeder seed.

**12-08 19:20 JST check.** e45280 (feeder) back up to 0.96 charges/life @2.29M (life 82 s, upright 0.11). e45284 (3 s charge) rising: 0.46 @2.54M, life 70 s. e45282 0.14 @2.04M. HRL: e45276 upright 0.68 / 0.05 charges, e45281 0.60 / 0.06, e45277 0.21 / 0.02, e45283 0.19 / 0.02 @1.47M. e45286 0.18M (just started). e45279 (pad 0.12) dead at 2.32M (0.05, upright 0.01): cancelled, archived, deleted. Launched e45287 (P100) = e45284 config seed 2.

**12-08 20:21 JST check.** e45280 (flat, pad 0.15/still 0.30, 10 s charge) jumped to 2.45 charges/life @2.44M, life 110 s: passes the >1 charge criterion, but upright only 0.14 (charges on the bumper). Re-render submitted (vid_e45280c, job 4860810, affect_scratch/vid_1208h, 4×180 s rollouts seeds 301–304). e45284 (3 s charge) 0.83 @2.75M. e45286 (e45280 config seed 6) already 0.30 @0.38M. e45282 0.23 @2.19M. HRL: e45276 upright 0.69 / 0.10 charges @2.29M, e45283 0.21 / 0.07 @1.58M. e45277 (0.02, upright 0.13 @2.29M) and e45281 (0.03, upright 0.66 @2.48M) cancelled, archived, deleted. Launched e45288 (HRL, e45283 config seed 5, V100 job 4860812) and e45289 (flat, e45280 config seed 7, P100 job 4860813). Evening: also added event-triggered analysis + 4× slow clips of the e45280 video to the artifact (affect_scratch/ev_e45280).

**12-08 21:23 JST check.** Re-render of e45280 @2.45M done (vid_1208h; seed 301 from 72 s; robot 1 10.2 s on pad, 60%→100%); published to the artifact (v62) with event analysis (ev_e45280c; charging events now need ≥0.3 s on / ≥0.5 s off to drop pad-edge flicker) and 5 auto-picked 4× slow clips. Finding: at 2.45M seeing the charger raises A but not P/DA (expected), starting to charge raises P and lowers A; DA std halved vs 1.97M (0.09 vs 0.18) because TD errors shrink with a fixed da_scale 0.005 (offered Alex da_scale 0.0025 for the readout). Runs: e45280 3.19 charges/life @2.59M (life 123 s, upright 0.16). e45284 (3 s charge) 1.54 @2.96M (upright 0.07). e45282 0.28 @2.33M. e45286 0.18 @0.58M, e45289 0.30 @0.13M, e45287 0.15 @0.28M, e45288 starting. HRL: e45276 upright 0.71 / 0.08 charges @2.39M, e45283 0.24 / 0.07 @1.68M.

**12-08 22:10 JST.** Alex: halve the DA readout scale. embodied/core/feelings.py da_scale default 0.005 → 0.0025 (backup scratchpad feelings.bak_1208.py); running training jobs keep 0.005 until restart. Re-rendered e45280 @2.60M (vid_1208i, seed 401 from 105 s; ~12 s on pad each, robot 2 from 13% battery) and re-analysed (ev_e45280d): DA s.d. 0.22 (was 0.09); charger in view DA +0.16 / P +0.23 again; rival on charger P −0.15 (n = 10, P −0.35 while watching); starts charging P +0.19; stops charging DA −0.4, P −0.9. Artifact v63 replaces the 2.45M section.

**12-08 22:22 JST check.** e45280 5.04 charges/life @2.73M (life 141 s, upright 0.14). e45284 (3 s charge) 1.68 @3.00M (upright 0.08). e45282 (e45280 config seed 5) waking up: 0.46 @2.47M. Young: e45286 0.09 @0.78M, e45287 0.08 @0.42M, e45289 0.17 @0.27M, HRL e45288 0 @0.20M. HRL e45283 upright 0.27 / 0.05 @1.78M. e45276 (HRL, pad 0.08) 0.08 charges at 2.49M despite upright 0.73: cancelled, archived, deleted — no 0.08 m pad arm left. Open problem: every feeder charges lying on the bumper (upright ≤0.16); needs Alex's call on an upright incentive.

**12-08 23:23 JST check.** e45284 (flat, 3 s charge) completed at 3.0M (final 1.68 charges/life, upright 0.08): archived, deleted. e45280 5.11 @2.87M (life 141 s, upright 0.11; finishes at 3.0M within the hour). e45282 0.64 @2.62M (rising). Young: e45286 0.14 @0.99M, e45287 0.07 @0.56M, e45288 (HRL) 0.11 @0.35M, e45289 0.19 @0.41M. HRL e45283 upright 0.26 / 0.03 @1.89M. Proposed to Alex a single divisive-normalisation readout (slow baseline + slow RMS + noise floor, tanh) for all NMs; awaiting answer, also on the upright incentive.

- 12-09 00:24 JST check: e45280 COMPLETED at 3.00M (5.58 charges/life, upright 0.08, life 143 s), archived to bucket (ckpt kept) and deleted from /work. e45282 0.97 @2.77M (rising, upright 0.06); e45283 HRL 0.06 @1.99M (upright 0.30); e45286 0.16 @1.21M; e45287 0.06 @0.71M; e45288 0.07 @0.50M; e45289 0.16 @0.56M. No cancellations.
- 12-09 01:25 JST check: e45282 1.18 @2.91M (finishes 3M soon); e45283 HRL 0.09 @2.10M, upright 0.37 (keep to 2.5M); e45286 0.16 @1.43M; e45287 0.05 @0.85M; e45288 0.04 @0.66M; e45289 0.11 @0.71M. No changes.
- 12-09 02:24 JST check: e45282 COMPLETED 3.00M (1.66 charges/life, upright 0.06, life 99 s), archived + deleted. e45283 HRL 0.10 @2.20M upright 0.34; e45286 0.16 @1.64M; e45287 0.13 @0.99M; e45288 0.04 @0.81M; e45289 0.07 @0.85M.
- 12-09 03:24 JST check: e45283 HRL 0.14 @2.30M upright 0.26; e45286 0.10 @1.85M; e45287 0.20 @1.13M; e45288 HRL 0.08 @0.97M upright 0.23; e45289 0.19 @0.99M. No changes.
- 12-09 04:23 JST check: e45283 HRL 0.14 @2.40M upright 0.30 (cut at 2.5M if <0.2); e45286 0.10 @2.06M (flat, stuck; e45280 was ~0.65 by 2M); e45287 0.50 @1.27M (3 s charge, rising); e45288 HRL 0.10 @1.13M upright 0.30; e45289 0.13 @1.13M.
- 12-09 05:22 JST check: e45283 HRL cancelled at 2.51M (0.07 charges/life, upright 0.31), archived + deleted. e45286 0.05 @2.27M (flat, dead; cut at 2.5M); e45287 0.81 @1.41M (3 s charge, rising fast, life 79 s); e45288 HRL 0.12 @1.28M upright 0.38; e45289 0.00 @1.27M.
  Launched e45290 (job 4861094, P100) = e45287 config (flat, 3 s charge, pad 0.15, still 0.15) seed 3.
- 12-09 06:24 JST check: e45286 woke up, 0.95 @2.49M (was 0.05 @2.27M; kept, like e45280/e45282 late takeoff); e45287 1.28 @1.56M (3 s charge, life 91 s); e45288 HRL 0.05 @1.44M upright 0.43; e45289 0.02 @1.42M; e45290 0 @0.13M.
- 12-09 07:23 JST check: e45286 1.36 @2.69M (rising); e45287 0.97 @1.70M (3 s charge, dipped from 1.28); e45288 HRL 0.10 @1.59M upright 0.53; e45289 0.05 @1.56M; e45290 0.03 @0.27M. No changes.
- 12-09 08:22 JST check: e45286 1.43 @2.90M (finishes 3M within the hour); e45287 1.24 @1.84M; e45288 HRL 0.19 @1.75M upright 0.51 (best HRL charging so far); e45289 0.09 @1.70M; e45290 0.09 @0.41M. No changes.
- 12-09 09:21 JST check: e45286 COMPLETED 3.00M (1.81 charges/life, upright 0.08, life 91 s), archived + deleted. Flat feeder config final across seeds 4/5/6: 5.58 / 1.66 / 1.81. e45287 1.43 @1.98M (3 s charge); e45288 HRL 0.16 @1.90M upright 0.65; e45289 0.13 @1.84M; e45290 0.16 @0.55M.
  Launched e45291 (V100) = e45288 config (HRL, pad 0.15) seed 6 — HRL is the only arm standing >0.5.
- 12-09 10:22 JST check: e45287 2.31 @2.12M (3 s charge seed 2, best live, life 95 s, upright 0.06); e45288 HRL 0.10 @2.06M upright 0.67; e45289 0.13 @1.98M; e45290 0.16 @0.70M; e45291 HRL 0.04 @0.14M. No changes.
- 12-09 11:21 JST check: e45287 2.65 @2.26M (life 99 s, upright 0.06); e45288 HRL 0.07 @2.22M upright 0.67; e45289 0.05 @2.12M; e45290 0.16 @0.84M; e45291 HRL 0.14 @0.30M. No changes.
- 12-09 12:20 JST check: e45287 4.08 @2.40M (3 s charge seed 2, life 113 s, upright 0.07); e45288 HRL 0.03 @2.37M upright 0.68; e45289 0.17 @2.26M; e45290 0.32 @0.97M; e45291 HRL 0.16 @0.45M. No changes.
- 12-09 13:19 JST check: e45288 HRL cancelled at 2.52M (0.09 charges/life, upright 0.67), archived + deleted. e45287 5.08 @2.53M (3 s charge seed 2, life 124 s, upright 0.08); e45289 0.34 @2.40M (waking up); e45290 0.56 @1.11M; e45291 HRL 0.18 @0.59M.
- 12-09 14:20 JST check: e45287 5.64 @2.67M (3 s charge seed 2; now past e45280's final 5.58; upright 0.10); e45289 0.59 @2.54M (waking); e45290 0.56 @1.25M; e45291 HRL 0.21 @0.75M. No changes.
- 12-09 15:20 JST check: e45287 5.08 @2.82M (3 s charge seed 2, upright 0.10); e45289 0.85 @2.68M (rising); e45290 0.84 @1.39M; e45291 HRL 0.18 @0.90M. Render script for e45287's final ckpt ready (affect_scratch/vid_1209a).
- 12-09 16:20 JST check: e45287 4.59 @2.96M (finishing); e45289 0.69 @2.83M; e45290 0.98 @1.53M; e45291 HRL 0.17 @1.06M. No changes.
- 12-09 16:51 JST: e45287 (flat, 3 s charge, seed 2) COMPLETED 3.0M (last reading 4.59 charges/life @2.96M, peak 5.64 @2.67M, upright ~0.10). Render of its final ckpt submitted (job 4864963, V100, affect_scratch/vid_1209a, seeds 501–504); archive after render.
- 12-09 17:45 JST: e45287 render done (vid_1209a, seed 503 from 45 s; one real 3 s charging bout in the 60 s window) + event analysis (ev_e45287: charger in view DA +0.07 / P +0.11; other robot in view A +0.34, P −0.09; rival on charger n = 5, A −0.12; charging n = 1) + 4× slow clips; artifact v64 adds the section (removed 40 unreferenced old files and re-encoded 3 large old videos to fit the 256 MiB cap). e45287 archived + deleted. e45289 0.76 @3.00M (finishing); e45290 1.21 @1.70M; e45291 HRL 0.14 @1.24M. events.py title now takes the run name from the npz filename.
- 12-09 18:37 JST check: e45289 COMPLETED 3.0M, 0.76 charges/life, upright 0.10 (flat feeder seed 7) — archived to bucket (ckpt + slurm_logs verified), deleted from /work. e45290 1.54 @1.86M (3 s charge seed 3, rising); e45291 HRL 0.06 @1.41M upright 0.20.
  Launched e45292 (job 4865048, V100) = e45287/e45290 config (flat, 3 s charge, pad 0.15, still 0.15) seed 4 on the freed slot.
- 12-09 19:38 JST check: e45290 2.21 @1.99M (3 s charge seed 3, rising, life 101 s, upright 0.06); e45291 HRL 0.05 @1.57M upright 0.20; e45292 0 @0.26M (started). No changes.
- 12-09 ~20:00 JST: Alex dropped the upright condition — stage-1 pass = more than 1 charge per life. Passing: e45280 (5.58 @3M), e45287 (peak 5.64, final 4.59), e45282 (1.66), e45286 (1.81); e45290 at 2.21 @1.99M. Upright-incentive question closed.
- 12-09 ~20:30 JST: Alex asked to test divisive normalisation offline. Added norm='divisive' option to embodied/core/feelings.py (default unchanged 'z'; sigma0 = median 2 s std per input). Results in affect_scratch/divnorm (fig_divnorm.png, compare.json): event responses same shape, ~1.3-2x larger; scales not more equal (std of centred level DA/NA/5HT/ACh 0.47/0.48/0.30/0.55 vs old 0.42/0.38/0.24/0.27); more saturation (5-HT pinned near +1); quiet test: neither readout inflates noise (both decay with the 60 s adaptation). Not an improvement as tuned; default kept.
- 12-09 20:37 JST check: e45290 3.13 @2.12M (3 s charge seed 3, passes >1); e45291 HRL 0.10 @1.72M upright 0.21 (offered Alex early cancel, no answer yet); e45292 0.03 @0.52M. Divisive-readout videos (e45280, e45287 clips; job 4865102) added to artifact v66 with comparison figure.
- 12-09 ~21:00 JST (Alex): NA input changed to CE - H[prior] = KL + H[post] - H[prior] (agent.py logs log/nm_post_ent; arena_rollout records it; feelings falls back to KL - H[prior] for old recordings; nm_surprise itself and neuromod steering unchanged). Divisive readout gain halved (tanh(0.5 x) = sigma, same as z path): spread DA/NA/5HT/ACh 0.32/0.30/0.24/0.35, saturation 0-4% (old 0-8%, full gain 7-50%); default still norm='z'. Artifact v67: NA formula + divisive text updated.
- 12-09 ~21:20 JST: offline readout gamma fixed (series() now uses the recording's horizon, default 333 = agent.horizon; was 260; DA mean shift ~0.01); arena_rollout stores 'horizon'. Divisive videos re-rendered at half gain (job 4865130) -> artifact v71; table now states gamma and da_scale 0.0025.
- 12-09 ~21:30 JST (Alex): half-gain divisive readout + new NA formula are now the default in feelings.py (smoke-tested on e45287 clip). Alex: remove impact pain -> new launches without --env.arena.impact_reward 0.25 (config default 0). Running e45290/e45291/e45292 keep their settings.

## 2026-12-09 ~22:40 JST — launch: flat vs HRL+TD-replay, energy reward only
TD replay (`replay_mgrtd`, main e285344) ported to robot branch; smoke clean (train/replay_prio/* logged, no traceback). Arena pad 0.15 / still 0.15 / charge 3 s (max 6), impact 0, posture 0; readout default = divisive half gain + NA = KL+H[post]-H[prior]. 3M steps.
| eN | job | arm | seed | GPU |
|---|---|---|---|---|
| e45293 | 4865160 | flat | 0 | V100 |
| e45294 | 4865161 | flat | 1 | V100 |
| e45295 | 4865162 | flat | 2 | P100 |
| e45296 | 4865163 | HRL recipe + replay_mgrtd | 0 | V100 |
| e45297 | 4865164 | HRL recipe + replay_mgrtd | 1 | V100 |
| e45298 | 4865165 | HRL recipe + replay_mgrtd | 2 | P100 |
Hypothesis: TD replay lifts HRL to flat-level charging (>1 charge/life) where the plain recipe (e45291) stalled at 0.2. Pass = >1 charge/life. End: videos of best flat + best HRL.
- 12-09 23:40 check: flat e45293/94/95 0.26/0.26/0.16M, HRL+TD e45296/97/98 0.16/0.16/0.11M; all 0 charges (early), life ~52 s. All running.
- 12-10 00:40 check: flat 0.52/0.53/0.33M → 0.00/0.03/0.00 charges/life; HRL+TD 0.33/0.33/0.22M → 0.02/0.08/0.02. All running.
- 12-10 01:40 check: flat 0.78/0.79/0.50M → 0.00/0.04/0.00; HRL+TD 0.50/0.50/0.34M → 0.01/0.04/0.01. All running.
- 12-10 02:40 check: flat 1.05/1.06/0.67M → 0/0/0 charges; HRL+TD 0.67/0.67/0.45M → 0.01/0.03/0.01. All running; e45298 lives short (35 s vs ~55).
- 12-10 03:40 check: flat 1.31/1.32/0.84M → 0.01/0/0; HRL+TD 0.84/0.84/0.56M → 0.01/0.02/0.01. All running.
- 12-10 04:40 check: flat 1.57/1.58/1.01M → 0.03/0.01/0.01; HRL+TD 1.01/1.01/0.68M → 0.01/0/0.01. Flat lags e45287 (1.25 @1.5M) and e45290 (0.54 @1.5M, 4.63 @2M); looks like e45292 (0 throughout). Keep to 2.7M per rule.
- 12-10 05:35 check: flat 1.84/1.85/1.18M → 0.08/0.09/0.01 (s0/s1 starting to rise); HRL+TD 1.18/1.18/0.79M → 0.01/0.01/0.01.
- 12-10 06:35 **launch error found**: e45293–98 got no flags (run_robot_life.sbatch takes flags as positional args, I passed an ARGS env var) → they trained on the default arena (pad 0.08, 10 s charge, all seed 0). Invalid for this test; to be cancelled + archived (scancel was blocked by the permission classifier, awaiting Alex). Relaunched correctly as e45299–e45304 (jobs 4865339–44; flat s0/s1/s2, HRL+replay_mgrtd s0/s1/s2; s2 on P100); job.env verified: seeds 0/1/2, pad 0.15, charge 3 s, impact 0.
- 12-10 07:35 check (correct runs): flat e45299/300/301 0.19/0.20/0.13M → 0.11/0.27/0.00 charges/life (already charging); HRL+TD e45302/303/304 0.13/0.13/0.09M → 0/0/–. Invalid e45293–98 still running (awaiting cancel).
- 12-10 08:35 check: flat 0.39/0.39/0.27M → 0.10/0.14/0.00; HRL+TD 0.26/0.26/0.18M → 0.02/0/0. Invalid e45293–98 still running.
- 12-10 09:35 check: flat 0.59/0.59/0.41M → 0.11/0.18/0.09; HRL+TD 0.39/0.38/0.27M → 0.06/0.09/0.02 (HRL seeds charging earlier than e45291). Invalid e45293–98 still running.
- 12-10 10:35 check: flat e45299/300/301 0.79/0.79/0.55M → 0.05/0.11/0.11; HRL+TD e45302/303/304 0.52/0.51/0.36M → 0.07/0.09/0.05. Invalid e45293/94 completed 3M (default arena; ended ~0.03 charges/life) → archived + deleted. e45295–98 still running.
- 12-10 11:35 check: flat 1.00/1.00/0.69M → 0.16/0.05/0.06; HRL+TD 0.65/0.65/0.46M → 0.09/0.08/0.09. Invalid e45295–98 still running.
- 12-10 12:35 check: flat 1.21/1.21/0.83M → 0.12/0.04/0.02; HRL+TD 0.78/0.77/0.55M → 0.05/0.14/0.12. Invalid e45295–98 still running.
- 12-10 13:35 check: flat 1.41/1.41/0.97M → 0.06/0.23/0.03; HRL+TD 0.91/0.90/0.64M → 0.15/0.16/0.10. Invalid e45295–98 still running.
- 12-10 14:30 check: flat 1.61/1.61/1.11M → 0.10/0.13/0.08; HRL+TD 1.04/1.03/0.73M → 0.16/0.12/0.09. Flat behind e45287/e45290 at same step (1.25/0.54 @1.5M). Invalid e45295–98 still running.
- 12-10 15:28 — flat e45299/300/301: 0.11/0.36/0.16 charges/life @ 1.81/1.81/1.25M; HRL+TD e45302/303/304: 0.14/0.07/0.14 @ 1.17/1.16/0.82M. Invalid e45295–98 still running.
- 12-10 16:27 — flat e45299/300/301: 0.20/**1.78**/0.17 @ 2.02/2.01/1.38M (e45300 took off, life 89 s); HRL+TD e45302/303/304: 0.10/0.10/0.13 @ 1.30/1.29/0.90M. Invalid e45295–97 archived + deleted; e45298 still running.
- 12-10 17:29 — flat e45299/300/301: 0.12/**3.93**/0.07 @ 2.23/2.23/1.53M (e45300 life 122 s); HRL+TD e45302/303/304: 0.12/0.08/0.11 @ 1.43/1.43/1.00M. e45298 (invalid) still running.

## 12-10 18:00 — survival-only reward (Alex): alive bonus, fast drain, 15 s horizon
New env option `env.arena.alive` (per-step bonus while alive; default 0). Runs: same arena + flags as e45299–304, plus `--env.arena.k 0 --env.arena.alive 0.01 --env.arena.drain_s 30 --agent.horizon 975` (15 s at 65 Hz; was 333 flat / 100 HRL). HRL keeps its worker at 100 steps via `--agent.wkr_horizon_scale 0.1026`. Smoke: idle robot dies at 30.0 s, r = 0.01/step, terminal at death.
Hypothesis: the value learns that charging is worth more the lower the battery, not a flat bonus per charge.

| eN | job | arm | seed |
|---|---|---|---|
| e45305–07 | 4865961–63 | flat | 0–2 |
| e45308–10 | 4865964–66 | HRL + replay_mgrtd | 0–2 |

## 12-10 18:10 — HRL+TD with the flat runs' 5 s horizon (Alex)
Finding: arena runs ignore `env.robot.horizon_s` (robot_timing only applies to `robot_*` tasks), so flat e45299–301 use agent.horizon 333 (5.1 s) and HRL e45302–304 use 100 (1.5 s). Matching arm: same as e45302–304 plus `--agent.horizon 333 --agent.wkr_horizon_scale 0.3003` (manager 333, worker stays 100).
e45311–13, jobs 4865971–73, seeds 0–2, P100 (queued behind 2 pending).
- 12-10 18:28 — flat e45299/300/301: 0.75/**5.41**/0.09 @ 2.43/2.43/1.66M (e45300 life 136 s); HRL+TD e45302/303/304: 0.11/0.14/0.08 @ 1.56/1.56/1.08M. Survival e45305–08 started (flags verified; life ~13 s at 0.08M); e45309/10 + e45311–13 pending on P100 (Resources). e45298 still running.
- 12-10 19:27 — flat e45299/300/301: 1.30/**6.00**/0.18 @ 2.64/2.64/1.80M (e45299 now >1 too); HRL+TD (1.5 s) e45302/303/304: 0.18/0.17/0.07 @ 1.69/1.69/1.17M. Survival e45305–08 ~0.05 at 0.2–0.3M (life ~12 s). P100 nodes 02–10 found upgraded (glibc 2.28, jax sees GPU) → pending e45309/10/11/12/13 moved to ExcNodeList=saion-gpu[01,13]; all started 19:35. e45298 still running.
- 12-10 20:28 — flat e45299/300/301: 2.60/**6.01**/0.11 @ 2.85/2.85/1.94M; HRL+TD (1.5 s) e45302/303/304: 0.09/0.07/0.08 @ 1.82/1.82/1.26M. Survival e45305–10 ≤0.07 (0.08–0.48M). e45309–13 flags verified; e45311–13 at 0.09M, no episodes logged yet. e45298 still running.
- 12-10 21:27 — flat e45299/e45300 DONE at 3M: **3.92 / 6.31** charges/life; e45301 0.12 @ 2.08M. HRL+TD (1.5 s) e45302/303/304: 0.04/0.12/0.08 @ 1.95/1.95/1.35M. Survival flat e45305–07 ≤0.04 @ 0.67M, HRL e45308–10 ≤0.07; 5 s-HRL e45311–13 0/0/0.22 @ 0.18M. e45299 archived+deleted; e45300 archived, kept on /work for the render (job 4866568, pkg_1210/render.sh: best of 4×180 s rollouts → 60 s video crf 28 + divisive events + 4× slow clips).
- 12-10 22:29 — flat render done (pkg_1210/e45300: 60 s window from rollout r502 @93 s, 304 pad robot-frames; events n = 9/10/5/3/3; 5 slow clips; charging bouts short, ~0.4–1 s). e45300 dir + slurm logs deleted (bucket verified). e45301 0.11 @ 2.22M; HRL+TD (1.5 s) 0.10/0.09/0.08 @ 2.08/2.08/1.44M; survival ≤0.04 @ 0.3–0.9M; 5 s-HRL 0.02/0.04/0.11 @ 0.28M.
- 12-10 23:29 — flat e45301 0.06 @ 2.37M; HRL+TD (1.5 s) 0.13/0.08/0.08 @ 2.21/2.21/1.53M; survival flat ≤0.07 @ 1.1M, HRL ≤0.04 @ 0.4–0.7M; 5 s-HRL 0.03/0.05/0.07 @ 0.38M. e45298 (invalid) still running (25 h).
- 12-11 00:29 — flat e45301 0.14 @ 2.51M; HRL+TD (1.5 s) 0.19/0.14/0.06 @ 2.35/2.34/1.62M; survival flat ≤0.06 @ 1.3M, HRL ≤0.07 @ 0.5–0.8M; 5 s-HRL 0.06/0.06/0.13 @ 0.47M. e45298 (invalid) at 2.94M.
- 12-11 01:28: flat e45301 0.16 @2.65M; HRL+TD(1.5 s) e45302/03/04 0.24/0.14/0.00 @2.47/2.47/1.71M (e45302 passes the 2.5M bar; e45303 below it — cut pending Alex, scancel not allowed); survival flat ≤0.03 @1.5M, survival HRL ≤0.09 @0.55-0.95M; 5 s-HRL e45311/12/13 0.10/0.06/0.13 @0.56M. e45298 (invalid) finished 3.0M, archived + deleted.
- 12-11 02:29: flat e45301 0.12 @2.79M; HRL+TD(1.5 s) e45302/03/04 0.27/0.24/0.04 @2.61/2.60/1.80M (e45303 recovered past 0.2 — no cut needed); survival flat ≤0.04 @1.7M, survival HRL ≤0.02 @0.64-1.08M; 5 s-HRL e45311/12/13 0.15/0.05/0.23 @0.65M (e45313 already matches the 1.5 s arm at 2.6M).
- 12-11 03:28: flat e45301 0.08 @2.93M (will finish ~3M without charging); HRL+TD(1.5 s) 0.33/0.24/0.04 @2.74/2.73/1.89M; survival flat ≤0.07 @1.9M, HRL ≤0.08 @0.7-1.2M; 5 s-HRL 0.18/0.11/0.15 @0.75M.
- 12-11 04:27: flat e45301 finished 3.0M at 0.04 (never learned to charge; flat arm = 6.31/3.92/0.04 over 3 seeds), archived + deleted. HRL+TD(1.5 s) 0.33/0.23/0.04 @2.86/2.86/1.98M; survival flat ≤0.03 @2.1M, HRL ≤0.07 @0.8-1.3M; 5 s-HRL 0.20/0.15/0.14 @0.83M.
- 12-11 05:28: HRL+TD(1.5 s) e45302/03 reached 3.0M at 0.44/0.45 charges/life (life 56/63 s); e45304 0.03 @2.08M. Renders queued for both (vid jobs 4866629/30, afterany); pick the better as HRL package. Survival flat ≤0.05 @2.3M, HRL ≤0.08 @0.9-1.5M; 5 s-HRL 0.16/0.16/0.07 @0.93M.
- 12-11 06:50: e45302/03 rendered (pkg_1210); e45303 = HRL package (charger-in-view ×3, other-in-view ×1, no charging bout in the 60 s window; e45302 window had no events). Both archived + deleted.
- 12-11 07:00: artifact v73: added 11 Dec section (flat e45300 + HRL e45303 videos, event figs, 8 slow clips); dropped early_/init_/readout_e45199/206/209 (~54 MB). HRL package may be replaced if a 5 s-HRL run ends clearly above 0.45.
- 12-11 07:32: HRL+TD e45304 0.12 @2.27M; survival flat 0.03/0.10/0.03 @2.7M (life ~12 s, no learning), survival HRL ≤0.05 @1.1-1.7M; 5 s-HRL 0.18/0.12/0.10 @1.1M.
- 12-11 08:31: HRL+TD e45304 0.14 @2.36M; survival flat 0.15/0.05/0.00 @2.9M (finishing, no learning), survival HRL ≤0.08 @1.2-1.9M; 5 s-HRL 0.17/0.14/0.10 @1.2M.
- 12-11 09:31: survival flat e45305/06/07 finished 3.0M at 0.19/0.01/0.02 (life ~12 s, never learned to charge) — archiving. HRL+TD e45304 0.11 @2.45M; survival HRL ≤0.07 @1.3-2.0M; 5 s-HRL 0.23/0.19/0.11 @1.3M.
  - e45305-07 archived + deleted.
- 12-11 10:33: HRL+TD e45304 0.17 @2.55M (below cut bar; cut pending Alex); survival HRL 0.02/0.11/0.07 @2.1/1.4/1.4M; 5 s-HRL 0.23/0.15/0.15 @1.4M.
- 12-11 11:33: HRL+TD e45304 0.15 @2.64M; survival HRL 0.01/0.11/0.01 @2.3/1.5/1.5M; 5 s-HRL 0.28/0.13/0.15 @1.5M.
- 12-11 12:32 check: e45304 0.19 @ 2.73M (cut still pending Alex); survival HRL e45308-10 0.01/0.04/0.08 (life ~12 s); 5 s-HRL e45311-13 0.24/0.12/0.15 @ 1.56M. All running, nothing to archive.
- 12-11 13:31 check: e45304 0.16 @ 2.82M; survival HRL e45308-10 0.05/0.00/0.01 (life ~12 s); 5 s-HRL e45311-13 0.14/0.15/0.08 @ 1.66M. All 7 running.
- 12-11 14:30 check: e45304 0.24 @ 2.91M; survival HRL e45308-10 0.07/0.03/0.03 (life ~12 s); 5 s-HRL e45311-13 0.10/0.15/0.10 @ 1.75M. All 7 running.
- 12-11 15:29 check: e45304 DONE 0.24 @ 3.0M (HRL+TD 1.5 s final 0.44/0.45/0.24), archiving; survival HRL e45308-10 0.02/0.00/0.00 (life ~12 s); 5 s-HRL e45311-13 0.07/0.13/0.10 @ 1.83M.
  e45304 archived (bucket verified: slurm_logs + ckpt) and deleted from /work.
- 12-11 16:30 check: survival HRL e45308-10 0.03/0.03/0.05 @ 2.94/1.92/1.91M (life ~12 s); 5 s-HRL e45311-13 0.07/0.19/0.13 @ 1.93M. All 6 running.
- 12-11 17:29 check: survival HRL e45308 DONE 0.04 @ 3.0M (life ~12 s, no learning), archiving; e45309/10 0.09/0.08 @ 2.0M; 5 s-HRL e45311-13 0.13/0.24/0.17 @ 2.02M.
  e45308 archived (bucket verified) and deleted from /work.
- 12-11 18:30 check: survival HRL e45309/10 0.02/0.07 @ 2.1M (life ~12 s); 5 s-HRL e45311-13 0.14/0.10/0.15 @ 2.11M. All 5 running (~10 h left at 0.09M/h).
- 12-11 19:29 check: survival HRL e45309/10 0.05/0.02 @ 2.2M; 5 s-HRL e45311-13 0.15/0.13/0.04 @ 2.2M. All 5 running.
- 12-11 ~19:45 survival-arm diagnosis (replay of e45309/10 vs 5 s-HRL e45311/12, last 300 chunks ≈ 210k steps each):
  * "life_s" and "charges" from s1status are epstats avg of per-step `log/age_s` / `log/charges` = mean over the episode of a running count, i.e. ~half the final value. Real survival episodes are ~1500 steps = 23-25 s (not 12 s); 5 s-HRL ~7000 steps = 108 s (not 55 s). Charges/life likewise understated ~2x. Rankings unaffected; all earlier tables use the same metric.
  * Survival robots die by battery (energy 0 at every terminal; no other termination). Drain 30 s at rest, 15 s at full speed; they average speed 0.30-0.35 (5 s-HRL: 0.12), drive |a| ~0.77 with wheels opposite half the time (turning in place). Episode score ~15 = 0.01 x 1500; simply standing still would give 30 s / 19.5. So they have not learned even "move less", let alone charging (0.2-0.3 % of steps charging).
  * Likely cause: with k = 0 the only signal about energy is the terminal 20+ s later; no immediate cost of speed and no immediate reward for charging, vs k = 10 shaping in the energy runs. HRL worker sees goal reward only, so its driving cost is invisible to it entirely. Survival flat failed the same way (0.19/0.01/0.02).
- 12-11 ~20:25 HRL charging diagnosis (300 s eval rollouts, seed 601, affect_scratch/diag_1211, pad.py): once on the pad HRL robots DO stop and charge — every pad visit charged (flat e45300 100%, 5 s-HRL e45312 100%, 1.5 s-HRL e45303 100%; charging 70/50 % of on-pad time vs flat 76 %, dwell 2.4-2.8 s). The gap is getting there: visits/min flat 2.1 vs HRL 0.0-0.6; charger in view flat 33-35 % of time vs HRL 3-19 %; within 0.5 m of the pad flat faces it 81-98 % of the time, HRL 0-68 %. e45311 is nearly immobile (0.01 m/s, stopped 88 % near the pad but facing away). Shaped energy reward 10 dD(E) makes "move less" a discounted-return optimum when the pad cannot be found. HRL goals last <= 8 steps (0.12 s at 65 Hz) and are "reached" 98 % of the time, so the manager has no real temporal abstraction for a directed approach. Proposed next: goal_duration_fixed 65, no reach-switch, imag_length 130.
- 12-11 20:29 check: survival HRL e45309/10 0.04/0.05 @ 2.29M; 5 s-HRL e45311-13 0.12/0.20/0.13 @ 2.29M. All 5 running.
- 12-11 21:28 check: survival HRL e45309/10 0.08/0.05 @ 2.38M; 5 s-HRL e45311-13 0.17/0.53/0.14 @ 2.38M (e45312 jump, first HRL >0.45). diag_1211 rollouts done (2 seeds).
- 12-11 22:27 check: survival HRL e45309/10 0.08/0.01 @ 2.47M; 5 s-HRL e45311-13 0.14/1.04/0.11 @ 2.47M (e45312 still climbing, now >1 on the status metric).
- 12-11 23:26 check: survival HRL e45309/10 0.04/0.08 @ 2.56M; 5 s-HRL e45311-13 0.12/1.18/0.11 @ 2.56M (e45312 still rising).
- 12-12 00:25 check: survival HRL e45309/10 0.05/0.04 @ 2.65M; 5 s-HRL e45311-13 0.13/1.47/0.12 @ 2.65M (e45312 still rising).
- 12-12 01:24 check: survival HRL e45309/10 0.01/0.06 @ 2.74M; 5 s-HRL e45311-13 0.09/1.74/0.10 @ 2.74M (e45312 still rising).
- 12-12 02:23 check: survival HRL e45309/10 0.06/0.04 @ 2.84M; 5 s-HRL e45311-13 0.09/2.48/0.04 @ 2.83M (e45312 still rising).
- 12-12 03:22 check: survival HRL e45309/10 0.04/0.01 @ 2.93M; 5 s-HRL e45311-13 0.03/2.56/0.07 @ 2.91M (e45312 plateauing ~2.5).
- 12-12 04:08 check: e45309 (0.04) and e45311 (0.03) DONE @ 3M, archived + deleted. e45310 0.02 @ 2.99M; e45312 3.37 @ 2.97M; e45313 0.09 @ 2.96M.
- 12-12 04:37 check: e45310 (0.02) DONE, archived + deleted. e45312 DONE @ 3M with 3.71 (status metric) — render job 4867404 (vid_e45312) submitted, archive after. e45313 0.09 @ 3.00M, finishing.
- 12-12 05:09 check: e45313 (0.09) DONE, archived + deleted. vid_e45312 (4867404) at post stage.
- 12-12 05:40: e45312 (3.71 status metric, best HRL so far) rendered (pkg_1210/e45312), swapped into artifact v74 as the 11 Dec HRL package (e45303 media removed), archived + deleted. All 12-10 runs DONE; 5 s-HRL final 0.03/3.71/0.09, survival HRL 0.04/0.02. Supervision loop stopped.
- 12-14 22:45: ported TD-priority importance weights from main b44a0aa (agent.replay_is_beta, block replay_is06, beta 0.6) into the robot branch (uncommitted, like replay_mgrtd); replay tests pass. Launched HRL+TD+IS, 5 s mgr horizon (e45312 recipe + replay_is06): e45314-16 s0-2 (jobs 4872561-63, V100, 3 CPU/24G). Args in affect_scratch/args_1214is.txt.
- 12-14 23:10: balance test of TD+IS (Alex): OG Director balance e45317-19 (4872692-94, reference); e45320-22 crashed (replay_mgr_td needs goal_hold variable K + realsw). Relaunched on the goal-hold recipe: e45323-25 recipe, e45326-28 recipe + replay_mgrtd + replay_is06 (4872701-06), robot_sim 65 Hz, 234k steps (1 h), args affect_scratch/args_1214bal.txt. Phone deployment of HRL: numpy port of the HRL acting path delegated (subagent).
- 12-15 ~00:00: phone deployment prep DONE (all uncommitted, nothing pushed): (1) HRL numpy policy (parity <5e-6, 151/151 switches exact; HRL sim_phone smoke 20k steps OK, job 4872766); (2) feelings readout default on phone (exact vs arena FaceHook), face.html voice (voice_from_pad + gated synth), arena Oculomotor eyes, fixed-slot P/A/D; (3) camera: front cam, numpy retina (pixel-exact) + conv encoder (1e-6), gaze action, --configs robot robot_camera, app patch tools/robot/dev/dreamerbridge_camera.patch (APK rebuild needed), design docs/robot/CAMERA.md. Combined regression on final tree: 102 pytest + protocol + vision parity pass. Phone steps: apply patch, check_app_copies.sh --fix, build APK, adb push face.html, grant camera.
- 12-15 00:43: arena TD+IS e45314-16 0.00/0.04/0.02 @ 0.25M (e45311-13 had 0.15-0.20 at 0.9M). Balance: e45317-19 (OG), e45323-24 (recipe) done, e45320-22 (crashed) archived + deleted; e45325-28 running (~01:15 done).
- 12-15 01:30: balance TD+IS test DONE, all 9 archived. Late score (last 15 of 60 min, mean ± std, n=3): OG Director 393 ± 4 (reaches 600 at 31 min, 3/3 seeds); goal-hold recipe 161 ± 193 (0/3); recipe + TD + IS 292 ± 121 (2/3, 46 min). TD+IS helps the goal-hold recipe on balance but OG Director stays best; 1 h runs, noisy. Fig docs/robot/figs/balance_tdis_1215.png. Arena e45314-16 still early.
- 12-15 02:31: arena TD+IS e45314-16 0.04/0.02/0.14 @ 0.49M.
- 12-15 03:30: arena TD+IS e45314-16 0.09/0.07/0.28 @ 0.62M.
- 12-15 04:29: arena TD+IS e45314-16 0.15/0.15/0.22 @ 0.74M.
- 12-15 05:28: arena TD+IS e45314-16 0.16/0.14/0.11 @ 0.87M.
- 12-15 06:27: arena TD+IS e45314-16 0.16/0.06/0.13 @ 1.0M.
- 12-15 07:26: arena TD+IS e45314-16 0.15/0.05/0.15 @ 1.13M.
- 12-15 08:25: arena TD+IS e45314-16 0.15/0.14/0.13 @ 1.26M.
- 12-15 09:24: arena TD+IS e45314-16 0.24/0.10/0.11 @ 1.39M.
- 12-15 10:23: arena TD+IS e45314-16 0.14/0.07/0.14 @ 1.52M.
- 12-15 11:22: arena TD+IS e45314-16 0.15/0.39/0.17 @ 1.64M (e45315 rising, life 63 s).
- 12-15 12:21: arena TD+IS e45314-16 0.23/0.79/0.13 @ 1.77M (e45315 breaking out, life 77 s).
- 12-15 13:20: arena TD+IS e45314-16 0.15/0.86/0.11 @ 1.90M.
- 12-15 14:19: arena TD+IS e45314-16 0.10/1.28/0.24 @ 2.03M (e45315 >1 charge/life = pass).
- 12-15 15:18: arena TD+IS e45314-16 0.11/1.93/0.19 @ 2.16M.
- 12-15 16:17: arena TD+IS e45314-16 0.12/2.73/0.09 @ 2.29M.
- 12-15 17:16: arena TD+IS e45314-16 0.16/3.72/0.07 @ 2.42M (e45315 = e45312's final 3.71, at 2.4M).
- 12-15 18:15: arena TD+IS e45314-16 0.10/5.34/0.11 @ 2.54M (e45315 new best HRL, life 139 s).
- 12-15 19:14: arena TD+IS e45314-16 0.04/6.32/0.12 @ 2.67M (e45315 life 144 s).
- 12-15 20:13: arena TD+IS e45314-16 0.16/7.61/0.14 @ 2.80M (e45315 life 147 s). Alex back.
- 12-15 21:12: arena TD+IS e45314-16 0.43/8.67/0.14 @ 2.93M.
- 12-15 21:40: Alex approved rendering e45315 for the artifact (replaces e45312 HRL package). Render job 4874512 (vid_e45315, afterany:4872562) -> pkg_1210/e45315.
