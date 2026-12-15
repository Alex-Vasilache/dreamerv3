# Emotional robots: neuromodulated learners that show their internal state — research plan

Plan as of 2026-11-23, rewritten from Alex's note of the same day
(`clipboard/2026-11-23 Note.pdf`). It replaces the 11-21 plan (bounded-learner
departures on the Piray–Daw task), which is kept in
`history/AFFECT_PLAN_2026-11-21.md` with its programmes in
`history/AFFECT_PLAN_LATER_2026-11-21.md`. Results from that plan are in
`AFFECT_RUNS.md` and `code/rutledge_rl/stovol/README.md`.

## 1. What we are building and why

The goal is an **artificial pet**: a robot that learns from scratch in the real world
and whose emotions are worth having, both for itself and for those around it.

The starting point is that learning in a world without a fixed optimum needs an
adaptive learner whose settings change as conditions change. Doya (2002) proposes that
the neuromodulators carry these settings:

| Neuromodulator | RL quantity it sets or reports |
|---|---|
| dopamine (DA) | TD error δ |
| serotonin (5-HT) | discount γ (time horizon) |
| noradrenaline (NA) | inverse temperature β (exploration) |
| acetylcholine (ACh) | learning rate α |

The working definition of an emotion is the **public display of this internal RL state**
(instant reward, value, discount, surprise, entropy, …). A display helps if others can
use it. Emotions should therefore matter most in a group, in a changing world, where
other agents are part of what changes.

**Why not start from PAD.** Pleasure, arousal and dominance are easy to follow, but any
RL quantity can be assigned to any axis, and nothing anchors the choice. Neuromodulators
are better anchored: there is data on the conditions under which each one changes and
on how it shapes behaviour. The mapping from those conditions to a robot setting still
leaves room for choice, so the plan removes that choice in two ways:
1. what each modulator does is first set from the literature and later evolved
   (Stages 1 and 3);
2. which internal states are displayed is chosen by the agents, not by us (Stage 4).
   That choice is the finding.

PAD comes last, as a readout for humans (Stage 5).

**Claim.** Functional homology, not felt experience.

## Current structure (2026-11-26)

Pipeline, one path (roadmap page https://claude.ai/artifact/KofZvNvQbtyooWk4kipH9E):
RL values → neuromodulators → PAD → face. Lövheim's cube and named emotions were dropped
(untested / extra assumptions); see the literature check in the conversation of 11-26.

1. **Proof of concept.** (a) RL values → neuromodulators (dopamine: value and TD error;
   noradrenaline: surprise beyond expected; serotonin: safety, no threat or pain;
   acetylcholine: expected uncertainty). (b) Neuromodulators → PAD from the literature,
   fitted to human data (P: momentary happiness, Rutledge 2014; A: pupil). (c) PAD → our
   LED face. First as a readout only (`embodied/core/feelings.py`), acting unchanged.
2. **Hand-coded baseline.** Behaviour: NA → action noise, ACh → trust in the eyes,
   5-HT → horizon, DA → vigour/learning (`embodied/core/neuromod.py`). Face: DA → P,
   NA → A, 5-HT → D → face.
   Work items for step 1–3 (Alex 11-26): faces drawn on each robot's phone screen in the
   arena, seen through the other's retina (detail only when fixated close up); posture pain
   when tilt leaves a range before the bumpers (cost → fear critic), so balance can emerge;
   P and A in the readout from the 11-16 decided definitions (pleasure o + γΔO faded,
   Pearce–Hall arousal), D from serotonin/safety until empowerment is available in the arena.
3. **Scientific work.** In the multi-robot arena (phases A–C), replace one mapping at a
   time by a learned/evolved one: RL values → neuromodulators and neuromodulators →
   behaviour scored by the robot's own life; neuromodulators → display/face scored by
   the other robot's benefit (may bypass PAD). Compare each with the hand-coded baseline,
   no modulation and a random mapping. Headline: do learned mappings resemble the
   biological ones?

## Status 2026-11-30 late — FIRST: READOUT DEMO (Alex; supersedes "baseline first")

Goal of the first stage: two robots in the arena that each balance and keep themselves charged (HRL), whose
neuromodulator state (RL -> DA/NA/5-HT/ACh -> P/A/D) is only DISPLAYED — face, eyes that follow the gaze (visible
direction), voice heard by the other — with behaviour unmodulated. Limited to what the real phones have: 48 px eye,
mono hearing (`env.arena.ears mono`, default since 11-30). No balance reward: energy is the only reward; impacts
hurt through the fear critic; posture pain off. Nothing else (steering, learned mappings, communication) before this.

1. Set-up (done 11-30): mono hearing; readout chain already RL -> NM -> PAD -> face/voice; robot HRL = HRL-repo
   winner (done cap 8 + US-SOM, no surprise, shared default horizon; mgr_h800 and per-level horizons dropped);
   steering runs e45187–94 cancelled.
2. Train: e45195–97 (3 seeds, V100), 3 M steps.
3. Judge: upright most of the time AND several charges/life, vs flat e45115 (charges on its bumper, upright ≈ 0.2).
4. If HRL balances but does not feed (as e45117–20): find why before anything else. Leading guess: driving while
   balanced is much harder than the bumper gait, and the moving charger is a dot beyond ~1.2 m with sparse reward.
5. Demo: rollouts; check the readout makes sense, incl. **how gaze direction, the charger in view and the other robot
   in view change mood** (extend tools/feel_social.py: in-view/fixated flags for charger and other, gaze angle vs
   P/A/D, event-locked averages); video with sound; talk artifact.

Open setup decisions (11-30 late, no launch until agreed): no fear critic — any negative goes into the reward and the
single value. PAD from neuromodulators: DA -> P, NA -> A, 5-HT -> D (Raleigh et al. 1991 Brain Res 559:181, drugs raising
5-HT make subordinate vervets dominant; Moskowitz et al. 2001 Neuropsychopharmacology 25:277, tryptophan raises dominant
behaviour). RL -> 5-HT, checked 11-30: tonic 5-HT = long-run average reward (Daw, Kakade & Dayan 2002, theory); DRN 5-HT
tonic firing tracks block value over minutes, building slowly, monotonic with reward size, but of mixed sign (12/29
neurons: 7 higher in reward, 5 higher in punishment blocks; Cohen, Amoroso & Uchida 2015 eLife 4:e06346); 5-HT ~ discount
(Schweighofer et al. 2008 J Neurosci; Tanaka et al. 2007 PLoS ONE; Miyazaki et al. 2014 Curr Biol, 2018 Nat Commun);
controllability acts via vmPFC over DRN (Amat et al. 2005 Nat Neurosci), DRN 5-HT rises with both escapable and
inescapable shock; aversive-opponent role unsettled (Boureau & Dayan 2011). Proposal: 5-HT = sigma(z(slow V)), V smoothed
over ~1 min.
Implemented 11-30 in feelings.py (not launched): DA = sigma(z(TD error faded 0.5 s)) (Schultz 1997; Rutledge 2014's
RPE term; EV term dropped, value level goes to 5-HT); NA = sigma(z(S - H[prior])) (Yu & Dayan 2005); 5-HT = sigma(z(V
faded 60 s)). NM -> PAD, checked 12-01: direction per axis is backed, the gains/shape are ours. DA -> P: amphetamine
ventral-striatal DA release correlates with euphoria (Drevets et al. 2001 Biol Psychiatry 49:81), L-DOPA raises happiness
after small rewards (Rutledge et al. 2015 J Neurosci 35:9811). NA -> A: yohimbine raises NA and anxiety/arousal, clonidine
blocks it (Charney et al.); pupil tracks LC (Joshi et al. 2016 Neuron) and emotional arousal (Bradley et al. 2008
Psychophysiology). 5-HT -> D: Raleigh 1991, Moskowitz 2001. Against 5-HT -> P in healthy agents: tryptophan or
catecholamine depletion does not lower mood in healthy people, only in vulnerable ones (Ruhe, Mason & Schene 2007 Mol
Psychiatry 12:331). Lövheim's cube (5-HT ~ valence) is an unverified hypothesis.
NM -> PAD matrix (12-01, feelings.MIX, centred levels c = 2x-1): P = DA - 0.3 NA; A = NA + 0.3 ACh (slow pupil dilations
follow cholinergic activity, Reimer et al. 2016 Nat Commun 7:13289); D = 5-HT; clipped to [-1, 1]. Weights 0.3 are ours.
Reward (12-01, no fear critic: agent.fear.weight 0): energy 10*(D(E_prev)-D(E)) + tilt -posture_reward * lean (0 inside
+-5 deg, full at the bumper; posture_reward 2.5e-4/step = ~2 per 120 s life on a bumper, < one half-to-full charge 2.5) +
impact -impact_reward * impact pain (0.25/step; one fall ~ -0.2 in a smoke test). Logged as log/r_energy, r_tilt, r_impact.
Pain stays an observation (face shows it). Tolerated band = 0.7 x each bumper angle (+6.4 / -4.8 deg; env.arena.posture_ok_frac).

## Status 2026-11-30 evening — BASELINE FIRST (superseded, see above) (HANDOFF_1130.md)

Alex 11-30: stop further experiments until we have a good baseline. Only phase-A baseline work now: find hand-coded
neuromodulator settings that do not stop learning to feed. Evidence so far (3 M, after the imagination-clip fix): no
modulation 3/3 feed (8.0/4.0/4.9); all four knobs 0/3; random 0/2; one knob at a time (s0): 5-HT 9.25 (earlier onset),
DA 0.82, ACh 0.18, NA 0.14. Running: 5-HT s1/s2, NA s1, ACh s1 (e45191–94); all four at half/quarter strength (e45187–90).
Paused: voice training, HRL, eye sweeps, phases B/C, social-mood analysis.


Base: flat, posture off, no curiosity, 48 px (curiosity and HRL time scales did not help; 64 px pending). Step 3
(readout) done with faces whose eyes follow the gaze and a voice. Step 4 (A): after fixing a matched-imagination bug,
hand-coded steering and random modulation both stop learning (0/3, 0/2 vs 3/3); 5-HT alone is harmless, NA noise the prime
suspect; half/quarter-strength runs pick the range before A/B/C × 3 seeds.

## Status 2026-11-27 (HANDOFF_1127.md)

Step 1: base = flat agent, posture pain off (6 of 9 seeds charge by ~2.5–3e6). Curiosity was inactive (bug,
fixed 11-27); real curiosity and an HRL time-scale sweep (goal length, per-level horizons) running e45143–52. Step 3 (readout only) done for phase A (videos, event figure). Step 4: the hand-coded rules starve the
robot (2× speed, collapsed entropy); ablations e45135–38 find the culprit before the full A/B/C × 3 run.

## Sequence of steps (2026-11-26 evening)

1. **A world worth feeling about** (now). The robots must charge again. Step-3 runs (e45085–96)
   never charged: posture pain from 3° punishes the bumper-riding gait every charging run used
   (AFFECT_RUNS.md, "Why no charging"). Tests running: posture off ± curiosity (e45113–16),
   HRL with the best setup from main (US-SOM + surprise, worker done cap 8: e45117–18; V, fixed
   goal length: e45119–20) vs a flat control (e45121–22). Then pick the base: flat or HRL,
   posture off or softened.
2. **Neuromodulators on that base.** Done in code for HRL (readout from the manager's extrinsic
   value, threat from the fear critic; act-time steering on the worker; matched imagination:
   worker temperature/vigour, 5-HT horizon for worker and manager). Nothing to do if flat wins.
3. **Proof of concept, readout only.** RL → neuromodulators → PAD → face, acting unchanged;
   faces track hunger, charging, contests, bumps. Videos + PAD-vs-events figure.
4. **Hand-coded literature baseline steering** (NA noise, DA vigour, 5-HT horizon, ACh trust)
   vs no modulation vs random, phases A/B/C × 3 seeds. Step 3–4 were run once (e45085–96) but
   are void while the robots do not charge; rerun on the step-1 base.
5. **Scientific work.** Replace one link at a time by a learned/evolved one (RL →
   neuromodulator, neuromodulator → behaviour, neuromodulator → PAD fitted to human data such as
   Rutledge), each vs baseline, none and random.
6. **Later.** Communication through face/display between robots; evolution.

## 2. Stages

### Stage 1 — Neuromodulators that change the live agent's behaviour

Before emotions can communicate anything, the modulators have to act on the agent's own
behaviour and learning, for its own benefit.

- **Signals.** δ (exists), surprise and volatility (Pearce–Hall arousal exists), value
  level and trend (pleasure exists), controllability (empowerment exists), threat (fear
  critic exists).
- **Where they act: the acting agent first, imagination too.** The primary effect is on
  what the agent does in the world, step by step, as an animal's modulators act.
  Imagination may also be modulated, but only as the *same* signal acting on the
  imagined agent:
  - the same temperature, horizon choice and observation trust apply in imagined
    rollouts, using the modulator state at each imagination start;
  - imagination is not a separate set of tuned knobs.

  This keeps training consistent with acting, which also answers the off-distribution
  risk in hole 2. Imagination-only knobs that have no act-time counterpart (actor-loss
  entropy scale, return λ, per-group learning rate) are out of scope for Stage 1. They
  act only through the next gradient step, and they are what mostly failed before.
  Arms: act-time only, act-time plus matched imagination, and fixed.
- **Control, hand-coded from the literature first.** Each rule acts on the policy at
  act time:
  - NA, temperature β: action sampling temperature or noise at act time; explore more
    when value is low and falling (Aston-Jones & Cohen 2005). No catch or startle
    reflex in Stage 1 yet.
  - ACh, learning rate α: how much the acting latent trusts new observations over its
    own prediction. One way is to weight the posterior against the prior in the
    online RSSM update, which follows Yu & Dayan's (2005) account of ACh boosting
    bottom-up evidence under expected uncertainty. A second option is fast online
    adaptation of the acting network on the device.
  - 5-HT, discount γ: which horizon the agent acts on, chosen at act time. Two ways:
    a set of critics with different γ that the agent picks between, or a short
    planning search at act time whose depth 5-HT sets. Patience and waiting come before
    giving up.
  - DA, TD error δ: immediate vigour and approach after a positive surprise; an action
    gain on the policy (Niv et al. 2007, tonic DA and response vigour).

  Each rule states its source. The effect must show in behaviour within a second of
  the triggering event, with no gradient step in between.
- **Test.** Compare against a fixed agent tuned on the same world, in a world whose
  optimum moves. The benefit must grow with the rate of change; if it does not, the
  modulation is only extra tuning.
- **Rivals.**
  - Schweighofer & Doya (2003) meta-parameter adaptation;
  - meta-gradient γ/λ (Xu et al. 2018);
  - population-based training.

  The neuromodulator version is not expected to beat them on score. It has to be
  competitive while staying a small, readable set of signals, because those signals are
  what Stage 4 displays.

### Stage 2 — A world worth having emotions in

The balance task has one fixed optimum, and in it most modulation rules did nothing
(Section 4, hole 2). The world has to resemble a real life more closely:
- **Charger finding.** Energy is a need that changes over time and makes horizon and
  risk matter.
- **Goals.** Things to reach or avoid that move.
- **Active vision.** Gaze as an action; it also makes attention visible.
- **Mating.** Other agents as partners and rivals, which supplies the selection in
  Stage 3.

This world is built in MuJoCo first. It reuses the robot's body and sim where possible
and adds others as the world needs them.

**Built (2026-11-23).** The world is our own robot (`embodied/envs/robot_life.py`, config
`robot robot_sim robot_life`). Only the charger and charging come from Tojo's rlSim2Real.
- **Body.** The fitted MuJoCo body with raw motors, no balance controller, so balance
  is learnt from scratch at 65 Hz. It lives in a 2 × 2 m walled square.
- **A life.**
  - Energy drains, faster while driving.
  - Standing still on the red charger puck refills it; when full, the charger moves.
  - Running out of energy is death.
  - Reward is homeostatic (the drop in (1−E)²), a death penalty, and a small share of
    the balance reward.
- **Senses.**
  - Wheels, tilt and energy.
  - An actively moved fovea. The agent's `gaze` action places a 32 px full-resolution
    crop in the body camera's 96 px frame, and a 32 px periphery shows the whole frame
    coarsely. There is no detector: what a charger looks like, and where to look,
    are learnt end to end.
- **One change knob.** `life_move_per_min`: the charger moves on its own.
- **Kept simple on purpose.** The partner, seasons, empty chargers, compass and
  hand-coded detections were removed (Alex, 2026-11-23); they can return one at a time
  if needed.
- **Vectorising** (MJX, in a separate venv) waits for Stage 3, which needs many
  lifetimes.

### Stage 3 — Evolve how modulators shape behaviour

The hand-coded mapping is a guess. An outer loop (evolution strategies) evolves the
parameters of the mapping from internal signals to meta-parameters:
- **Selection by the world itself.** Mating and survival (embodied evolution), so that
  fitness is not a score we chose.
- **Main comparison.** The evolved mapping against the hand-coded one and against no
  modulation, on worlds not seen during evolution.
- **Main question.** Does evolution keep the literature's mapping (e.g. α up with
  volatility), change it, or drop it?

### Stage 4 — Emotions as communication in a group

Each agent gets a display channel: a face, light, sound, or posture. What it shows is
evolved or learned from its own internal RL state.
- **Questions.**
  - Which internal variables do agents come to display?
  - Does displaying help them, or the group?
  - Does the answer depend on how stable the world is, and on whether interests are
    shared (foraging together) or opposed (rivals for a mate)?
- **Tests.**
  - The display must carry information about the sender's internal state *beyond* what
    observers can already see of its body and situation (decode conditional on
    observable state).
  - Ablating the channel must cost performance.
  - Compare against a hand-wired channel of the same bandwidth.

### Stage 5 — PAD as a readout for humans

Fit a three-axis summary to the displayed variables, only so that people can read the
pet. It is a user interface, not a result. Whether PAD is the right summary is tested
non-circularly as before: find the control-relevant subspace first, then ask whether it
aligns with P, A and D (see history, programme D).

## 3. What carries over

- From the robot work: pleasure, Pearce–Hall arousal, empowerment, the fear critic, the
  face, and the sim-to-phone pipeline. These are Stage 1's signals and Stage 4's
  display.
- From the 11-21 plan: the Piray–Daw analysis and the ideal observers. These can serve
  as an optional check that the α signal behaves like human learning rates under noise
  and volatility. They are not a gate.
- Rules kept:
  - policies and world models learn from scratch;
  - no human-participant studies yet;
  - components that already encode the answer are declared;
  - pinpad-style reporting: sustained crossing plus a late-window mean.

## 4. Holes (to be answered before or during each stage)

1. **Doya's lab built a version of Stages 2–3 before.** The Cyber Rodent project had
   battery charging for survival, mating by gene exchange, and embodied evolution of
   meta-parameters and shaping rewards (Doya & Uchibe 2005; Elfwing, Uchibe, Doya &
   Christensen 2008, 2011; Elfwing & Doya 2014 — verify before citing). Our novelty
   must therefore lie in what that work did not have:
   - modern world-model learners;
   - modulation through named neuromodulator signals;
   - above all Stage 4, display and communication of internal state.

   Say this to Doya first, not last.
2. **Stage 1 has mostly failed on our robot so far.** In the 11-06 sims and the later
   mechanism tests, arousal-driven learning rate, β/exploration, vigour and
   arousal-weighted replay did not help. Only the fear critic and the catch reflex did
   (EMOTION.md, LIT_EMOTION_LEARNING.md). Most of those failures were imagination-only
   knobs, which Stage 1 now excludes, but act-time vigour also failed. The plan blames
   the world (one fixed optimum), which may be right, but it is untested. An act-time
   risk to watch: if the policy is trained without the modulation, changing
   temperature, gain or latent weighting at act time moves it off the distribution it
   learned on. The matched-imagination arm is the fix; the act-time-only arm measures
   how much this matters. Test it first: a sim with a moving optimum where a
   hand-coded α/β rule must beat the tuned fixed agent. If it doesn't, the premise
   "emotions matter in an unstable world" needs rethinking before any world-building.
3. **Hand-coding moves the subjectivity, it does not remove it.** "α rises with
   volatility" comes from data, but "volatility" on the robot is still our choice of
   signal. Two answers keep this honest:
   - write down each mapping and its source before running;
   - treat Stage 3 (evolution) as the real test of the guesses.
4. **"Emotion = display of RL state" may just be emergent communication.** Agents that
   learn to signal useful private information are a known result (Foerster et al. 2016;
   Lazaridou et al. 2017). What makes it *emotion*, rather than a message?
   - Proposed answer: the content is meta-control state (how the agent is learning and
     deciding), not world state, and it is shown involuntarily or at a cost.
   - This must be a measured outcome: the decode-beyond-observables test in Stage 4,
     plus a check whether displays carry δ/γ/β/α or only world facts.
5. **Displays can stop being honest.** With opposed interests (mating, rivalry),
   signalling theory predicts cheap signals become uninformative unless they are costly
   or hard to fake (Crawford & Sobel 1982; Zahavi; Maynard Smith & Harper). That is a
   risk and also a prediction worth testing: show honesty under shared interests and
   loss of honesty under conflict, or honesty kept by a cost. Animal emotional
   expressions are largely involuntary, which may be part of the answer.
6. **Compute.** Evolution over populations of DreamerV3 learners in a multi-agent
   world, with no Saion A100s, is far too slow at present sizes.
   - Options: small agents (tiny world models or model-free learners in a vectorised
     JAX env), short lifetimes, and evolving only the 10–30 numbers in the modulation
     mapping.
   - Hand-coding first (Stage 1) is partly a way to buy time here.
   - Budget Stage 3 before building Stage 2's full world.
7. **Sim vs from-scratch real-world learning.** The research goal is fast from-scratch
   learning on the real robot, but Stages 2–4 are sim-only. With one robot there is no
   real group. Is the real robot a demo at the end (the evolved mapping running on the
   pet), or part of the science? Decide now, since it sets how close the sim world has
   to be to the robot.
8. **What counts as "helps".** It can mean helps the individual, helps the group, or
   helps humans reading the pet. These can disagree, and the pet framing will
   eventually need people (currently out of scope). Name the main measure for each stage
   in advance.
9. **Rate of change is a confound.** A modulated agent can win in a changing world just
   because it has more knobs. The control is the tuned fixed agent, plus the meta-gradient
   and PBT rivals, plus a dose–response curve over the rate of change.
10. **Too many new things at once.** New world, evolution, multi-agent and display are
    each a project. Each stage needs a stop rule (Section 6), so that the plan yields a
    result even if it stops at Stage 1 or 2.

## 5. For the Angela Yu talk (next week)

Present the idea plus the cheapest result that tests hole 2:
- **Task.** A sim task with a moving optimum. The fastest is the balance sim with
  unannounced jumps in balance point or motor gain, which already exists; second is a
  simple foraging grid with depleting, moving food.
- **Arms.** All act-time: a fixed tuned agent; a hand-coded ACh rule that trusts
  observations more when volatility is high (Yu & Dayan, her own territory); that rule
  plus NA temperature from value.
- **Plot.** Performance against rate of change for each arm.
- **Discussion with her.** Which modulators to model, and whether NA/ACh are the right
  first pair.

A null result is still useful: it tells us whether the world or the mechanism is the
problem.

## 6. Timeline and stop rules

| Weeks | Step | Go / stop |
|---|---|---|
| 1 | Moving-optimum sim, hand-coded α/β arms (for the talk) | benefit grows with change rate → go; flat → rethink premise |
| 1–2 | Read the Cyber Rodent papers; talk to Doya about novelty | clear novelty → go |
| 2–5 | Stage 1 on the robot sim: full hand-coded DA/5-HT/NA/ACh set vs rivals | competitive + readable → go |
| 4–8 | Stage 2 world (charger, goals, gaze), single agent first | modulation helps more here than in balance |
| 6–12 | Stage 3 evolution of the mapping (small agents) | evolved mapping generalises to unseen worlds |
| 10–16 | Stage 4 group + display channel | display carries internal state beyond observables and helps |
| later | Stage 5 PAD readout; real-robot pet demo | — |

**Compute.** Stage 1 runs at robot-sim cost on Saion V100s and IAS. Stage 3 is the
expensive one: size it in week 4, after timing one small agent's lifetime.

## 7. Key references

- Doya 2002, Neural Networks: metalearning and neuromodulation.
- Schweighofer & Doya 2003: meta-learning in RL.
- Doya & Uchibe 2005, Adaptive Behavior: the Cyber Rodent project.
- Elfwing et al. 2008, 2011; Elfwing & Doya 2014: embodied evolution of meta-parameters
  and mating strategies. Verify exact citations.
- Yu & Dayan 2005: expected vs unexpected uncertainty.
- Aston-Jones & Cohen 2005: NA and explore/exploit.
- Xu, van Hasselt & Silver 2018: meta-gradient RL. Jaderberg et al. 2017: PBT.
- Foerster et al. 2016; Lazaridou et al. 2017: emergent communication.
- Crawford & Sobel 1982; Maynard Smith & Harper 2003: honest signalling.
- Hafner et al. 2025, Nature: DreamerV3.

## Alex's list (11-27) — status
1. **Sound.** Built (`embodied/envs/arena.py`, `env.arena.voice: '' | readout | action`): a call = (amplitude,
   f0, contour, tract length), a source-filter voice (Fant 1960; Fitch 2000; Taylor & Reby 2010); two cardioid
   ears give direction by level difference (`hear` obs, 5 floats); calling costs energy (`voice_cost` × base drain
   at full amplitude). Readout mode sets the call from P/A/D (arousal → loud/high, valence → rising/falling,
   dominance → long tract/low pitch, Ohala). `tools/voice_synth.py` renders calls to stereo audio on the video.
2/3. **Seeing the other and mood.** `tools/feel_social.py`, first pass on e45115/16
   (`docs/figs/feel_social_1127.png`): near the charger, the other coming into view → arousal +0.6, pleasure −0.3,
   dominance up (n = 5 events only); far from it, small. Needs longer rollouts (600 s) of the new runs.
4. **Field of view / fovea.** Camera 70° (≈ a phone main camera); retina 1:1 centre ±8 px = 12°, human fovea
   ≈ 5°, macula ≈ 17°, acuity ∝ 1/(1 + E/E2), E2 ≈ 2° (Strasburger et al. 2011). New `env.arena.cam_fov`; sweep
   planned: 70° vs 50° camera × fovea ±8 vs ±12 px.
5. **Gaze → drawn eyes.** The eyes on the screen shift toward what the gaze looks at, with the direction taken
   from the drawn eyes (4 cm below, 1.5 cm behind the camera) to the gaze's floor point, so the parallax is
   corrected (`gaze_eye_shift`, default on: `env.arena.eyes_follow_gaze`); also in `tools/arena_video.py`.
   Emergent (not hand-coded) calls — literature (11-27): curiosity-driven vocal-tract exploration self-organises
   babbling then imitation (Moulin-Frier, Nguyen & Oudeyer 2014, Front. Psychol., doi:10.3389/fpsyg.2013.01006);
   vowel systems self-organise in imitation games (de Boer 2000, J. Phonetics; Oudeyer 2005); speaker/listener
   agents over a continuous acoustic channel learn redundancy (Eloff et al. 2023, arXiv:2111.02827); evolved robots
   and agents invent alarm/safety calls (Floreano et al. 2007; arXiv:2606.02840). Plan: `voice: action` with the
   energy cost, then decode calls from the caller's hidden state and ablate the channel.

### Gaze control (Alex 12-02)
- Chosen (option 2, implemented as `env.arena.gaze_mode agent`): the policy alone decides where and when to look. No size threshold (small jumps = microsaccades, one continuum with saccades; Zuber, Stark & Cook 1965), no hard-coded randomness (landing error only from the policy's mis-aiming), main-sequence duration (21 ms + 2.2 ms/deg; Bahill, Clark & Stark 1975), eye still between jumps, timer: ≥0.1 s between any jumps, ≥0.2 s between jumps > 1°. Possible later: a small effort cost per eye movement if policies keep jittering.
- Later (option 1, not implemented): in HRL, saccades from the manager, microsaccades from the worker — worker gaze = coarse target (may change only at manager goal switches) + fine offset ≤ ±1°.
