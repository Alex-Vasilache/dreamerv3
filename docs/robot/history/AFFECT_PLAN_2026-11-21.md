# Emotions as the signatures of a bounded learner — core research plan

Later programmes (mood, threat, serotonin, PAD structure, expression, cooperation) are
in `AFFECT_PLAN_LATER.md`.

## 1. Question and approach

An agent learning in the real world has to decide how fast to update its beliefs, how
far ahead to look and how much effort to spend. To do this it must estimate hidden
quantities of its world. Following Doya (2002), we hypothesise that some emotions and
their neuromodulators *are* these estimates, together with the control they exert.

A well-trained predictor is expected to approximate the ideal observer (Ortega et al.
2019). Matching the ideal observer is therefore not evidence for anything. The
informative question is where a learner with limited capacity, trained from scratch,
*departs* from the ideal observer, and whether it departs the way humans do. Some of
those departures are what clinicians call anxiety.

**Platform.**
- A phone-driven two-wheeled balancing robot that learns from scratch with DreamerV3,
  and its MuJoCo simulator.
- Published human tasks, which the agent plays itself.

## 2. What "the same" means

We claim functional homology, never felt experience. A learned variable counts as the
counterpart of a biological one only if it passes all three tests below. Labels and
rival labels are stated in advance, and each test is preregistered.

1. **Same role.** It carries a quantity the task requires, validated trial by trial
   against an ideal-observer estimate, not against block labels.
2. **Same dependency, including the same errors.** It responds to manipulations with
   the same sign, *and* it reproduces specific human deviations that the ideal
   observer does not.
3. **Same intervention effect.** Patching it changes behaviour as predicted. It must be
   found in the unmodified network, and the effect must survive off-manifold controls.

## 3. Study 1: noise vs change

**Idea.** A surprise can come from noise, in which case beliefs should stay put. Or it
can come from real change, in which case the agent should relearn fast. Both make
observations more variable, so telling them apart is hard (Piray & Daw 2021). Yu &
Dayan (2005) assign the two estimates to different neuromodulators:
- **volatility** (unexpected uncertainty) to noradrenaline / arousal;
- **stochasticity** (expected uncertainty) to acetylcholine.

So we look for *two* separable signals with opposite effects on the learning rate.

### 1A — The human task (first, cheapest)

**Task.** Piray & Daw 2024: a 2 × 2 stochasticity × volatility prediction task with 643
participants. The data are on disk in `code/rutledge_rl/data/piray2024/`.
- The agent is trained on the task's generator over many blocks.
- It is then tested on the participants' exact sequences.
- Its learning rate is measured with a noise-robust measure (below).

**Measure.** The paper's model-agnostic learning rate (a regression of update on error)
is biased by response noise: noise enters both sides of the regression. A learner that
does not adapt at all, given human-level noise, shows the full human stochasticity
effect (−0.05 vs −0.06), and noise pushes the volatility effect negative. We therefore
use a noise-robust latent measure: per block, fit the learning rate of a delta-rule
belief driven only by the outcomes to the responses (`common.latent_lr`). Noise gives a
fixed learner exactly 0 on this measure and leaves the ideal observer's effects
unchanged.

**Preregistered targets.** These are the human findings the agent should reproduce
(latent measure, experiments 1 / 2, n = 223 / 420):
1. Learning rate rises with volatility (+0.089 / +0.079) and falls with stochasticity
   (−0.095 / −0.098). This is a dependency target; the ideal observer shows it too.
2. Both effects are weaker than the ideal observer's (−0.18, +0.31), and unequally so:
   stochasticity about 0.5×, volatility about 0.27× (a departure).
3. The autocorrelation signature: learning rate rises after positively autocorrelated
   errors and falls after negatively autocorrelated ones (±0.03 in humans). The ideal
   observer shows it without response noise, so it is a dependency target.
4. Individual differences beyond noise (a departure). The null is a uniform population
   using the human mean learning rate of each block, with each person's measured
   response noise. Against it, humans show:
   - twice the spread of per-person effects (sd 0.18–0.20 vs 0.09);
   - more stochasticity-insensitive people (28–29% vs 10%) and more
     volatility-insensitive people (25–32% vs 12–14%);
   - uncorrelated sensitivities (r = 0.01 / −0.07; noise alone gives +0.2 to +0.27),
     consistent with two separate signals.

On the regression measure, the elevated learning rate in low-volatility blocks, the
stochasticity effect and the wrong-sign group sizes are all distorted by response
noise. Those numbers are not targets. (Step 1 results: `code/rutledge_rl/stovol/`.)

**The task pays little for adapting.** On fresh blocks the best single fixed learning
rate (≈ 0.5) loses only 3% squared error against the ideal observer. Weak human
effects may therefore be a rational trade-off, not a failure. The agent analysis
reports how much of this 3% gain each agent captures, and how that changes with
training, beside the effects themselves.

**The bounded-learner test.** Vary the agent's limits across a population:
- capacity (latent size);
- compression (free nats);
- objective (pure prediction vs reward).

Ask which limit produces which human failure mode.
- **Pass:** bounded agents reproduce targets 2 and 4 (and keep 1 and 3) where the
  ideal observer does not. A population varying the limits must give spread beyond
  noise with uncorrelated sensitivities, and the mapping from limit to failure mode must
  be consistent across seeds.
- **Fail:** agents either match the ideal observer, which shows no bounded signature,
  or depart from it in ways humans don't.

**First result: capacity is the wrong limit.** GRU predictors (3–64 units, hidden
noise 0–0.3) and DreamerV3 (up to 1.5M steps) all acquire volatility sensitivity first
and stochasticity sensitivity last. Large nets reach the ideal observer. Humans show
the opposite order: stochasticity at 0.5× ideal, volatility at 0.27×. So limits on
capacity, noise and training depart from the ideal observer in a way humans don't.

**The ecology account (now the lead hypothesis).** The agent is trained on the task's
generator, but people arrive with a prior from life. An ideal observer whose prior rules
out low volatility (≥ 20; the task's low level is 4) fits:
- the human mean learning rate in each block;
- the stochasticity effect (−0.08);
- half the volatility effect (+0.04 vs +0.08).

The test is to raise agents in different worlds (ranges of volatility and noise), test
them on the task without task training, and ask whether a more volatile upbringing gives
the human pattern. Individual differences (target 4) then become differences in
upbringing. This is also the anxiety link: a learner raised to expect change treats noise
as change. A circularity check is preregistered: varying the volatility and noise ranges
independently makes uncorrelated sensitivities expected, so target 4's correlation result
only counts if it holds when upbringings are sampled from a joint distribution.

**First ecology result.** GRUs raised in a world with volatility 20–200 and noise
16–100, never trained on the task, give lr .65 .68 .57 .64, a stochasticity effect of
−0.065 and a volatility effect of +0.050. Like humans, they keep stochasticity better
than volatility relative to the ideal observer. A world that covers the task's calm
level gives the ideal observer instead. The volatility effect is still half the human
one.

**Population result: upbringing explains the means, not the individuals.** In 64 GRUs,
each raised in its own world, each sensitivity is fixed by its own floor (|r| ≥ 0.95).
The circularity is real: the sensitivity correlation copies the correlation of the
floors (−0.13 independent, −0.82 correlated 0.7). Human r ≈ 0 therefore says nothing
about two signals unless life volatility and noise are themselves uncorrelated, and
target 4's correlation clause is dropped as a test. The spread is a third of the human
excess over noise, and no agent has a wrong-sign effect (humans 25–32%). A Bayes
learner with any prior cannot produce wrong signs, so the human wrong-sign groups are
the open departure. Candidates: a misattributing learner (Piray & Daw's lesioned
particle filter, which treats noise as change), or meta-learned rules under
non-stationary training.

**Rivals.** These are fitted to the human data and compared by cross-validated
likelihood:
- the ideal observer;
- Piray & Daw's particle filter;
- the HGF;
- a fixed Kalman filter;
- Pearce-Hall.

### 1B — Find and patch the two signals

- **Probes.** Decode volatility and stochasticity estimates from the latent state.
  Validate them trial by trial against the particle filter's estimates during block
  transitions.
- **Interchange interventions.** Patch the subspace value from a matched state of the
  other block type, using distributed alignment search.
- **Controls.**
  - A random direction of equal norm.
  - Removal of the direction (INLP), reporting its effect.
- **Prediction.** This is the emotion link (Piray & Daw 2024). Removing the
  stochasticity signal makes the agent treat noise as change, so it over-learns in
  noisy, stable blocks. This is an anxiety-like pattern. Removing the volatility signal
  gives the opposite. The pass criterion is this double dissociation.

### 1C — The robot simulator

**Same-quantity manipulation.** Noise and change must act on the same variable, so the
agent cannot separate them by which channel is surprising. Two options:
- per-step jitter in motor gain (stochasticity) vs jumps in motor gain (volatility),
  matched in marginal variance;
- noise on tilt vs jumps in the balance point.

**Design.** Long-lived agents see thousands of unannounced block switches. Repeat the
1A targets and 1B interventions.

**Real robot.** This is an optional transfer test only. A from-scratch real run has far
too few switches for the agent to learn this.

### 1D — Optional second task

Filipowicz et al. 2020: a binary change-point task with tone-evoked pupil (on disk).
- It tests *hazard-dependent updating* against the published adaptive-hazard model
  (`adaptH_params.csv`), not volatility in the Piray–Daw sense.
- Its pupil comparison uses expectation violation scaled by strategy complexity, as in
  the paper.

## 4. Study 2: controllability

**Idea** (Huys & Dayan 2009; Dorfman & Gershman 2019). The agent estimates whether its
actions matter. It uses that estimate to decide how much effort and persistence to
invest. This is the scientific version of the "dominance" axis.

**Manipulation.** Loss of control (motor cuts) vs uncontrollable disturbances (pushes),
matched in the reward lost. The hazard of control blocks is varied and reported, since
it sets how long any after-effect can last.

**Measures.** Persistence after failure, vigour and information-seeking actions. Not
policy entropy: DreamerV3's normalised advantages and entropy bonus predict that
entropy *rises* when control is low. That architectural prediction is preregistered as
the rival to helplessness.

**Targets.**
- Does low control reduce persistence?
- Does the effect carry over into new, controllable situations, a helplessness-like
  departure from optimality?
- Probes and interventions follow 1B.

**Data.** Ligneul et al. 2022 and Spiering et al. 2025 (on disk). The comparison is
against the published arbitration and Bayesian-control models.

## 5. Design principles

- A result that theory guarantees, such as a trained predictor matching the ideal
  observer, is not evidence. Only departures that match humans count.
- Manipulations act on the same quantity, so the world design cannot hand over the
  answer.
- Probes are validated against ideal-observer estimates. Interventions are interchange
  patches with off-manifold controls.
- Agents are checked for components that already encode the answer (fear critics,
  continuation heads). Any added component is declared.
- Policies and world models always learn from scratch.
- No human-participant studies. Human comparisons use published data.

## 6. Timeline and compute

| Weeks | Step | Go / stop |
|---|---|---|
| 1–2 | Ideal observer and particle filter on the Piray & Daw task; reproduce the four human targets | targets reproduced from data |
| 2–3 | Task generator as an agent environment; preregister 1A/1B | — |
| 3–6 | 1A agent population (capacity × compression × objective) | bounded signatures yes / no |
| 6–9 | 1B probes and interchange interventions | double dissociation yes / no |
| 8–12 | 1C robot simulator, same-quantity manipulation | — |
| 10–14 | Study 2 controllability | — |

**Compute.** About 300–500 GPU-h in total, on Saion V100s and the IAS cluster (no Saion
A100s; use `--run.train_ratio 420` on IAS). The 1A runs are small. The 1C runs are long
because they need many switches.

## 7. Key references

- Doya 2002, Neural Networks: metalearning and neuromodulation.
- Yu & Dayan 2005, Neuron: expected vs unexpected uncertainty.
- Piray & Daw 2021, 2024, Nat Commun: stochasticity vs volatility; human subgroups;
  link to anxiety.
- Ortega et al. 2019; Mikulik et al. 2020: meta-learning converges to Bayes.
- Wang et al. 2018, Nat Neurosci: meta-RL and volatility.
- Behrens et al. 2007; Nassar et al. 2010, 2012; Mathys et al. 2011 (HGF).
- Filipowicz et al. 2020, eLife: hazard learning and pupil.
- Huys & Dayan 2009; Dorfman & Gershman 2019; Ligneul et al. 2022; Spiering et al.
  2025: controllability.
- Geiger et al. 2023 (distributed alignment search); Ravfogel et al. 2020 (INLP):
  interventions.
- Hafner et al. 2025, Nature: DreamerV3.
