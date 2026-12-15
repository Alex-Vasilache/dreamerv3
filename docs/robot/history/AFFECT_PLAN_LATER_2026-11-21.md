# Emotions as meta-control — later programmes

These programmes start only after the core plan (`AFFECT_PLAN.md`) has a result. Each
one uses the core plan's rules:
- only departures from the ideal observer that match humans count;
- manipulations act on the same quantity;
- interventions are interchange patches with controls;
- components that already encode the answer are removed or declared.

Each entry lists the known pitfall it must fix before it starts.

## A. Pleasure and mood

**Idea** (Eldar & Niv 2015; Eldar et al. 2016). Mood is momentum, a slow integral of
reward-prediction errors. It biases perception: in a good mood, rewards seem larger.

**Pitfall.** Under global reward shifts, a good world model must represent the reward
level anyway. Finding that latent and clamping it proves nothing.

**Test.** Look for a bias *beyond* the posterior: prediction errors inflated by recent
momentum, after conditioning on the true reward level. Expect a null from an optimal
predictor. A bounded agent showing the bias, and showing it helps under global shifts,
is the result.

**Data.** Rutledge happiness (on disk). Eldar & Niv 2015, availability to be checked.

## B. Threat: fear vs anxiety

**Idea** (Bach & Dayan 2017). Fear tracks the probability of harm. Anxiety tracks
uncertainty about harm.

**Pitfalls.**
- The robot's fear critic and the continuation head already encode the probability of
  harm. Run the test on an agent without them.
- DreamerV3 has no epistemic uncertainty. An ensemble must be added and declared.

**Data.** Tzovara et al. 2018 (on disk). It has a single 50% reinforcement rate, so it
covers learning dynamics only.

## C. Time scales and serotonin

**Idea** (Doya 2002; Doya, Miyazaki & Miyazaki 2021). The best horizon depends on the
time available and on the mixing time.

**Rivals.** Serotonin as uncertainty-scaled learning rate (Grossman et al. 2022) and as
prospective value (Harkin et al. 2025).

**Needs.**
- A waiting task with reward-probability and timing uncertainty.
- Comparisons at equal final performance, so that horizon is not confounded with
  learning speed.

**Animal test.** The Miyazaki et al. (2018) probability × timing-uncertainty
interaction.

## D. Is PAD the right summary?

**Pitfall.** Factor-analysing signals we chose and labelled, three of them mapped
one-to-one onto P, A and D, cannot test PAD.

**Non-circular version.**
1. Start from the unlabelled latent.
2. Find the low-dimensional subspace that controls the agent's meta-control outputs:
   update gain, action entropy, effective horizon and defensive latency. Use
   sensitivity analysis or reduced-rank regression.
3. Use a situation distribution we did not design, e.g. logged real-robot
   deployments.
4. Only then ask whether the axes align with P, A and D. The alignment thresholds are
   preregistered, and the rivals are two axes or more than three.

## E. Expression

**Question.** Are validated affect signals a better compression, per bit, than plain
state for an observer predicting the robot's failures or need for help?

**Controls.** Bandwidth-matched non-affect channels: raw tilt, value, latent principal
components. A yoked channel is only a floor.

**Embodiment.**
- **Face.** Gaze, pupil and lids show validated signals only.
- **Foveated vision.** Saccades as actions make gaze honest. It needs a vision task, a
  second control rate and camera streaming on the phone.
- **Vocal tract.** A small vocal tract with an energy cost. We ask what calls encode
  beyond raw state, not whether they rediscover animal call acoustics.

## F. Cooperation

**Question.** When two robots must cooperate and can see each other's physical state,
do their messages carry internal estimates? Do those messages help?

**Tests.**
- Decode the messages conditional on observed state.
- Ablate the channel.
- Compare against a hand-wired affect channel, with preset margins.

**Cost.** Expensive; budget it when the time comes.
