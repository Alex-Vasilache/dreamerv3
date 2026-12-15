"""Phone-side wrapper around NumpyPolicy: sensors in, wheel commands out.

`numpy_policy.py` is a faithful port of the network. This is the part that
knows about the robot: it reproduces the observation scaling from
`embodied/envs/robot.py:_obs`, owns the RSSM carry across an episode, and
accepts weight updates pushed down the existing bridge socket.

The scaling constants are **not** duplicated here -- they ride in the exported
`.npz` manifest (`tools/robot/dev/export_policy.py`), because a policy fed
inputs scaled differently from how it was trained is wrong in a way nothing downstream can
detect. One source of truth.

Copied verbatim into the app alongside `numpy_policy.py`; numpy is the only
import beyond the standard library.
"""

import os
import tempfile
import threading
import time

import numpy as np

from numpy_policy import NumpyPolicy, expand_delta, is_delta  # noqa: E402  (flat layout on the phone)

__all__ = ['PolicyRunner']


def travel_limit(act, pos, lo, hi, state=None):
  """Scale wheel commands that push the robot further the way it has already
  travelled: none below `lo` of leaky travel (`pos`, the mean of the two
  wheels' leaky distances, phone mm over ~pos_tau s), linearly to 0 at `hi`.
  Reaching `hi` latches: pushing on that way stays blocked until the travel
  is back under `lo` (state, a 1-list holding the blocked direction, keeps
  the latch between calls); a proportional fade alone let a policy that kept
  pushing settle into a steady crawl at hi (e30111, 0.08 m/s). Commands that
  brake or reverse pass whole, so short full-speed catches stay full while
  sustained driving stops. hi <= 0: off. A wheel command a turns its wheel
  backwards (travel -a), so it pushes on when -a has the sign of pos. The
  trainer (embodied/envs/robot.py) and the phone (deploy/policy_runner.py)
  each keep a copy, so change both."""
  if hi <= 0:
    return [float(a) for a in act]
  state = state if state is not None else [0.0]
  side = float(np.sign(pos))
  if state[0] and (abs(pos) < lo or side != state[0]):
    state[0] = 0.0
  if abs(pos) >= hi:
    state[0] = side
  if state[0]:
    k = 0.0
  elif abs(pos) <= lo:
    return [float(a) for a in act]
  else:
    k = min(1.0, max(0.0, (hi - abs(pos)) / max(hi - lo, 1e-6)))
  return [float(a) * k if -float(a) * pos > 0 else float(a) for a in act]


class Fatigue:
  """Fades a wheel command the policy holds: each wheel's output is scaled by
  1 - held/steps, so a command kept within `tol` of where it started, in the
  same direction and beyond `dead`, reaches 0 after `steps` control steps.
  Any larger change (or a reversal) restarts that wheel at full strength.
  Short bursts to catch a fall pass nearly whole; steady driving cannot last.
  steps 0: off. The trainer (embodied/envs/robot.py) and the phone
  (deploy/policy_runner.py) each keep a copy, so change both."""

  def __init__(self, steps=0, tol=0.15, dead=0.05):
    self.set(steps, tol, dead)

  def set(self, steps, tol=0.15, dead=0.05):
    self.steps, self.tol, self.dead = int(steps), float(tol), float(dead)
    self.reset()

  def reset(self):
    self.ref = [None, None]
    self.held = [0, 0]

  def __call__(self, act):
    if self.steps <= 0:
      return [float(a) for a in act]
    out = []
    for i, a in enumerate(act[:2]):
      a, ref = float(a), self.ref[i]
      if (ref is not None and abs(a) > self.dead and a * ref > 0
          and abs(a - ref) <= self.tol):
        self.held[i] += 1
      else:
        self.ref[i], self.held[i] = a, 0
      out.append(a * max(0.0, 1.0 - self.held[i] / self.steps))
    return out


def pain_signal(theta, body, act=None, chosen=None):
  """Pain from the body, 0 (none) to 1+: (pain, front, back). `body` is
  dict(theta_zero, lo, hi, zone): the tilts (rad) the bumpers rest at and
  how far before them closeness starts to hurt. front/back are how deep
  into that zone the body leans toward each bumper (0-1). A reflex that
  overrode the policy (brake, cap, limit: `act` the wheels got, `chosen`
  the policy's) hurts as much as its correction's size. Not a prediction,
  a sensation; the trainer (embodied/envs/robot.py) keeps a copy for the
  cost it records, so change both."""
  rel = float(theta) - float(body['theta_zero'])
  zone = max(float(body['zone']), 1e-6)
  front = min(1.0, max(0.0, (rel - (float(body['hi']) - zone)) / zone))
  back = min(1.0, max(0.0, ((float(body['lo']) + zone) - rel) / zone))
  pain = max(front, back)
  if act is not None and chosen is not None:
    pain += min(1.0, float(np.mean(np.abs(
        np.asarray(act, np.float32) - np.asarray(chosen, np.float32)))))
  return pain, front, back


def impact_pain(rate, prev_rate, iota0, iota1):
  """Impact pain: (pain 0-1, impact). The impact is the change of tilt rate
  over one control step, |w_t - w_{t-1}| (rad/s); pain is 0 below iota0,
  1 from iota1, linear between. The trainer (embodied/envs/robot.py) keeps
  a copy for the cost it records, so change both."""
  if prev_rate is None:
    return 0.0, 0.0
  impact = abs(float(rate) - float(prev_rate))
  span = max(float(iota1) - float(iota0), 1e-6)
  return min(1.0, max(0.0, (impact - float(iota0)) / span)), impact


def emotion_lib_voice(sig, who=None):
  """The arena's readout voice (arena.voice_from_pad, soft loudness) for
  the feelings in `sig`, for logs; the face page computes its own."""
  import emotion as emotion_lib  # noqa: E402  (flat layout on the phone)
  return emotion_lib.voice_from_pad(sig['P'], sig['A'], sig['D'], 0.0, who)


class PolicyRunner:

  def __init__(self, path=None):
    self.policy = None
    self.carry = None
    self.stamp = None
    self.is_first = True
    # Whether the observation of the most recent act() opened an episode. The
    # trainer needs this flag attached to that transition, and act() has
    # already cleared is_first by the time the caller writes the message.
    self.was_first = False
    self.steps = 0
    self.last_ms = 0.0
    self.last_warm_ms = 0.0
    self.last_prepare_ms = 0.0
    self.errors = 0
    self._pre = None      # (carry, is_first, deter) from prepare(), if valid
    # 'train' samples the action, as while collecting; 'eval' takes the
    # distribution's mode, for running a finished policy (the player).
    self.mode = 'train'
    self.prepared = 0     # steps that used a prepared half
    # Emotion (deploy/emotion.py), for weights exported with emotion=True:
    # every FEEL_EVERY steps from the rewards since, empowerment on a thread
    # of its own every EMPOWER_S so the control tick never waits for it.
    self.emotion = None
    self._emotion_state = None
    self._feel = [0.0, 0, False, 0.0, 0.0]  # discounted reward sum, steps, a reset, max pain, reward sum
    self._emo_lock = threading.Lock()
    self._emo_thread = None
    # The leaky wheel distance of a policy that observes 'position'; kept
    # across episodes and weight swaps, as the trainer keeps its own.
    self.pos = np.zeros(2, np.float64)
    self.prev_dist = None
    # Set from the trainer's pause frames; the app applies it to each action.
    self.fatigue = Fatigue()
    self.travel = (0.0, 0.0)   # (lo, hi) from the trainer; see limit()
    self._travel_latch = [0.0]
    # Affect acting on behaviour (modulate(), and the exploration scale in
    # act()), gains from the trainer, 0 = off: vigour scales the action up
    # with excitement (arousal x positive valence); catch drives toward the
    # bumper the body is falling to (wheels back under it) with pain;
    # explore widens the policy's sampling with distressed arousal and
    # narrows it with pain. `body` (theta_zero, lo, hi, zone) for pain.
    self.affect = dict(vigour=0.0, catch=0.0, explore=0.0)
    self.body = None
    # Arousal events (event_threshold > 0): arousal rising that far above
    # its own ~10 s average, at most every EVENT_REFRACTORY s. The newest is
    # `event` ({n, t, intensity}); the app sends it with each observation and
    # the trainer has the learner change its weights at once.
    self.event_threshold = 0.0
    self.event_signal = 'arousal'   # or 'salience'
    self.event = None
    self._arousal_base = None
    self._events = 0
    self.pain = (0.0, 0.0, 0.0)   # (pain, front, back) of the last step
    # body['pain_mode'] 'impact': pain is the change of tilt rate per step
    # (impact_pain), not closeness to a bumper; front/back stay 0.
    self.impact = 0.0
    self._rate = None
    # The emotion model (deploy/emotion.py) and its switches, from the
    # trainer's settings: 'feelings' (the sim arena's readout, P/A/D from
    # four neuromodulators; default since 12-14), 'v2' (pleasure, arousal,
    # dominance) or 'v1'. 'feelings' takes FeelReadout options as a dict
    # under 'feelings' (e.g. sigma0, norm) and 'voice_id' (VOICE_ID slot).
    # efference: score arousal against a prior step taken with the
    # intended action (before the reflex and the limits). Arousal
    # 'pearce_hall' since 11-14 (the bake-off winner): eta per control step,
    # z over arousal_z_s seconds. empower_s: the pause between empowerment
    # rollouts (EMPOWER_S if unset).
    self.emotion_cfg = dict(model='feelings', arousal='pearce_hall_now', empower_steps=16,
                            efference=False, arousal_eta=0.07, arousal_z_s=60.0)
    self.emp_n = 0         # empowerment rollouts finished
    self.emp_ms = 0.0      # the last one's compute time (without the gaps)
    self._intended = None    # the policy's action before reflex and limits
    self._eff_next = None    # efference deter for the next step, if overridden
    self._eff_deter = None   # ... paired with the current last_post
    # The catch reflex (reflex()), off unless the trainer turns it on.
    # Options (all off by default = the first version, 11-12): mode 'slope'
    # or 'search', dmax, offsets, z, window, rising; see reflex().
    self.reflex_cfg = dict(on=False, tmax=0.5, eps=0.1, steps=4, mode='slope',
                           dmax=0.0, offsets='0.25,0.5,1', z=0.0,
                           window=650, zlog=False, tmin=0.0, rising=False,
                           every=1)
    self.reflex_last = 0.0
    self.reflex_threat = 0.0   # T(a) of the intended command, last step
    self.reflex_thr = 0.0      # the limit it was held against
    self.reflex_ms = 0.0       # the reflex's time, last step
    self._rstat = None         # running (n, mean, var) of T(a) for 'z'
    self._rprev = None         # last step's T(a), for 'rising'
    self._rcount = 0           # steps seen, for 'every'
    self._rdelta = 0.0         # the last evaluation's drive change
    self._chosen = None
    self._applied = None
    self._theta = None
    # The camera (numpy_vision.Eye; docs/robot/CAMERA.md): built from the
    # manifest's meta['camera'] when a camera policy installs, or set by the
    # app from the trainer's hello. The app feeds it frames; observe() adds
    # its 'eye' and 'gaze_pos', act() moves the gaze (gaze_act: the action).
    self.eye = None
    self.gaze_act = None
    if path and os.path.exists(path):
      self.load_path(path, stamp='initial')

  # -- weights ------------------------------------------------------------

  @property
  def ready(self):
    return self.policy is not None

  def load_path(self, path, stamp):
    return self.install(NumpyPolicy(path), stamp)

  def install(self, policy, stamp):
    """Swap in an already-parsed policy. Cheap: safe on the control thread.

    Only swap once the new weights have parsed. A half-loaded policy on a
    balancing robot is worse than slightly stale weights. The RSSM carry is
    kept across the swap -- same shapes, and resetting it mid-episode would
    hand the new weights a state they never saw at that point of an episode.
    """
    self.policy = policy
    self.stamp = stamp
    self._pre = None
    fresh = policy.initial()
    if self.carry is None or set(self.carry) != set(fresh) or any(
        np.shape(self.carry[k]) != np.shape(fresh[k]) for k in fresh):
      # First weights, or a different kind of policy (flat <-> HRL, another
      # size): its carry cannot continue this one.
      self.carry = fresh
      self.is_first = True
    self._install_emotion(policy)
    cam = policy.meta.get('camera')
    if cam and (self.eye is None or self.eye.retina.out != cam['eye']):
      try:
        from numpy_vision import Eye   # flat layout on the phone
      except ImportError:
        from dreamerv3.deploy.numpy_vision import Eye
      source = self.eye.source if self.eye is not None else None
      self.eye = Eye(source=source, **cam)
    return policy.meta

  FEEL_EVERY = 4
  # Empowerment drives the slow control/dominance signal (posture-like,
  # tau ~3-10 s in docs/robot/FACE.md), so every 3 s is plenty; each rollout
  # step is followed by a short sleep that hands the interpreter back.
  EMPOWER_S = 3.0
  EMPOWER_GAP_S = 0.016   # one control period at 65 Hz

  def _install_emotion(self, policy):
    if 'emotion' not in policy.meta:
      self.emotion = None
      return
    try:
      import emotion as emotion_lib  # noqa: E402  (flat layout on the phone)
    except ImportError:
      return
    cfg = self.emotion_cfg
    model = cfg.get('model', 'feelings')
    if model == 'feelings' and not hasattr(emotion_lib, 'EmotionFeelings'):
      model = 'v2'   # an older emotion.py on the phone
    v2 = model == 'v2' and hasattr(emotion_lib, 'EmotionV2')
    want = 'feelings' if model == 'feelings' else 'v2' if v2 else 'v1'
    with self._emo_lock:
      emo = self.emotion
      if emo is not None and getattr(emo, 'version', 'v1') == want:
        if want != 'v1':
          emo.set_policy(policy)   # keep the running normalisation
        else:
          emo.p = policy
      elif want == 'feelings':
        hz = float(policy.meta.get('obs_scale', {}).get('hz', 65.0))
        self.emotion = emotion_lib.EmotionFeelings(
            policy, hz=hz, **dict(cfg.get('feelings') or {}))
      elif v2:
        hz = float(policy.meta.get('obs_scale', {}).get('hz', 65.0))
        self.emotion = emotion_lib.EmotionV2(
            policy, hz=hz, tau=max(1, int(10 * hz) // self.FEEL_EVERY),
            arousal=cfg.get('arousal', 'pearce_hall_now'),
            horizon=int(cfg.get('empower_steps', 16)), every=0,
            efference=bool(cfg.get('efference', False)),
            empower_extra=tuple(cfg.get('empower_extra') or ()),
            arousal_eta=float(cfg.get('arousal_eta', 0.07)),
            arousal_z_s=float(cfg.get('arousal_z_s', 60.0)),
            feel_every=self.FEEL_EVERY,
            dominance=cfg.get('dominance', 'empowerment'),
            evidence_k=int(cfg.get('evidence_k', 0)),
            evidence_s=float(cfg.get('evidence_s', 2.0)))
      else:
        self.emotion = emotion_lib.Emotion(
            policy, gamma=policy.meta['emotion']['gamma'], every=0,
            tau=650 // self.FEEL_EVERY)
    if self._emo_thread is None:
      self._emo_thread = threading.Thread(target=self._empower_loop, daemon=True)
      self._emo_thread.start()

  def _empower_loop(self):
    while True:
      pause = self.emotion_cfg.get('empower_s')
      time.sleep(self.EMPOWER_S if pause is None else max(0.0, float(pause)))
      emo, last = self.emotion, getattr(self.policy, 'last_post', None)
      if emo is None or last is None:
        continue
      try:
        busy = 0.0
        slices = getattr(emo, 'empowerment_slices', None)
        if slices is None:   # an older emotion.py
          t0 = time.monotonic()
          value = emo._empowerment(last[0], last[1])
          busy = time.monotonic() - t0
        else:
          # One rollout step at a time, sleeping between them, so the
          # control loop is never held up for the whole rollout.
          it = slices(last[0], last[1])
          while True:
            t0 = time.monotonic()
            value = next(it, StopIteration)
            busy += time.monotonic() - t0
            if value is StopIteration:
              break
            last_value = value
            time.sleep(self.EMPOWER_GAP_S)
          value = last_value
        with self._emo_lock:
          emo.empowerment = value
        self.emp_n += 1
        self.emp_ms = busy * 1e3
      except Exception as e:  # noqa: BLE001 -- the face is never worth a crash
        print('dreamerBridge: empowerment failed: %s' % e)

  def feel(self, reward):
    """After each step, with the reward it scored: updates emotion_state."""
    emo = self.emotion
    if emo is None or getattr(self.policy, 'last_post', None) is None:
      return
    if getattr(emo, 'version', 'v1') == 'feelings':
      return self._feel_feelings(emo, reward)
    if getattr(emo, 'version', 'v1') == 'v2':
      return self._feel_v2(emo, reward)
    acc = self._feel
    acc[0] += (emo.gamma ** acc[1]) * float(reward)
    acc[1] += 1
    acc[2] = acc[2] or self.was_first
    acc[3] = max(acc[3], self.pain[0])
    acc[4] += float(reward)
    if acc[1] < self.FEEL_EVERY:
      return
    deter, stoch, logit = self.policy.last_post
    try:
      with self._emo_lock:
        sig = emo.step(deter, logit, stoch, acc[0], is_first=acc[2],
                       steps=acc[1], pain=min(acc[3], 1.0))
      self._emotion_state = dict(
          valence=sig['face_valence'], arousal=sig['arousal'],
          dominance=sig['dominance'], td=sig['td'], value=sig['value'],
          surprise=sig['surprise'], unexpected=sig['unexpected'],
          novelty=sig['novelty'], empowerment=sig['empowerment'],
          mood=sig['mood'], pain=sig['pain'], hurt=sig['hurt'],
          td_valence=sig['valence'], fear=sig['fear'],
          # For _fast_affect: the 16 Hz parts without pain.
          drive=sig.get('drive'), control=sig.get('control'),
          base_valence=sig.get('base_valence'),
          # For the face page's instruments: the body behind the feeling.
          reward=acc[4] / acc[1], **self._body_state())
      # 'salience': how much this moment stood out in value or hurt, |TD
      # error| (scaled) plus pain (Bromberg-Martin et al. 2010's salience
      # signal). In the sim arousal, led by novelty, fell at bumper hits
      # while the TD error and pain rose (e19410-e19425).
      self._detect_event(
          abs(sig['valence']) + sig['pain'] if self.event_signal == 'salience'
          else sig['arousal'])
    except Exception as e:  # noqa: BLE001
      print('dreamerBridge: emotion failed: %s' % e)
      self.emotion = None
    self._feel = [0.0, 0, False, 0.0, 0.0]

  def _feel_feelings(self, emo, reward):
    """emotion.EmotionFeelings, every control step (the arena steps its
    readout at its control rate; the time constants are in seconds). The
    face page reads P, A, D: `valence` = P, `arousal` = the arena face's
    0.45 + 0.5 A, `dominance` = D, and no pain channel (as the arena's
    faces since 12-02; body pain only enters through the reward)."""
    deter, stoch, logit = self.policy.last_post
    try:
      with self._emo_lock:
        sig = emo.step(deter, logit, stoch, reward, is_first=self.was_first)
      who = self.emotion_cfg.get('voice_id')
      self._emotion_state = dict(
          model='feelings', P=sig['P'], A=sig['A'], D=sig['D'],
          DA=sig['dopamine'], NA=sig['noradrenaline'], **{'5HT': sig['serotonin']},
          ACh=sig['acetylcholine'],
          valence=sig['P'], arousal=sig['face_a'], dominance=sig['D'],
          mood=sig['P'], pain=0.0, body_pain=min(float(self.pain[0]), 1.0),
          td=sig['delta'], td_faded=sig['mood'], value=sig['value'],
          surprise=sig['surprise'], prior_ent=sig['prior_ent'],
          post_ent=sig['post_ent'], unexpected=sig['unexpected'],
          **dict(zip(('voice_amp', 'voice_f0', 'voice_contour', 'voice_tract'),
                     emotion_lib_voice(sig, who))),
          reward=float(reward), **self._body_state())
      self._detect_event(sig['face_a'])
    except Exception as e:  # noqa: BLE001 -- the face is never worth a crash
      print('dreamerBridge: emotion failed: %s' % e)
      self.emotion = None

  def _feel_v2(self, emo, reward):
    """emotion.EmotionV2: each step's outcome (reward minus pain) fades in
    now; every FEEL_EVERY steps the world model adds the outlook's change,
    arousal and the z-scores."""
    acc = self._feel
    pain = min(float(self.pain[0]), 1.0)
    with self._emo_lock:
      emo.tick(reward, pain)
    acc[1] += 1
    acc[2] = acc[2] or self.was_first
    acc[4] += float(reward)
    if acc[1] < self.FEEL_EVERY:
      return
    deter, stoch, logit = self.policy.last_post
    try:
      with self._emo_lock:
        sig = emo.step(deter, logit, stoch, reward, pain, is_first=acc[2],
                       steps=acc[1], eff_deter=self._eff_deter)
      self._emotion_state = dict(
          valence=sig['pleasure'], pleasure=sig['pleasure'],
          arousal=sig['arousal'], dominance=sig['dominance'],
          mood=sig['mood'], pain=pain, threat=sig['threat'],
          fear=sig['threat'], value=sig['value'], outlook=sig['outlook'],
          td=sig['td'], change=sig['change'], o_reward=sig['o_reward'],
          o_pain=sig['o_pain'], surprise=sig['surprise'],
          **{k: v for k, v in sig.items() if k[:3] == 'emp' and k[3:4].isdigit()},
          unexpected=sig['unexpected'], expected=sig['expected'],
          update=sig['update'], efference=sig['efference'],
          **{k: v for k, v in sig.items() if k.startswith('arousal_')},
          empowerment=sig['empowerment'], faded=sig['faded'], model='v2',
          ph_alpha=sig.get('ph_alpha', 0.0),
          ph_now=sig.get('ph_now', 0.0),
          ctl_e=sig.get('ctl_e', 0.0), ctl_ev=sig.get('ctl_ev', 0.0),
          dominance_ev=sig.get('dominance_ev', 0.0),
          p_pain_prior=sig.get('p_pain_prior', 0.0),
          q_pain_post=sig.get('q_pain_post', 0.0),
          value_std=sig.get('value_std', 0.0), threat_std=sig.get('threat_std', 0.0),
          emp_n=self.emp_n, emp_ms=self.emp_ms,
          reward=acc[4] / acc[1], **self._body_state())
      self._detect_event(
          abs(sig['pleasure']) + pain if self.event_signal == 'salience'
          else sig['arousal'])
    except Exception as e:  # noqa: BLE001
      print('dreamerBridge: emotion failed: %s' % e)
      self.emotion = None
    self._feel = [0.0, 0, False, 0.0, 0.0]

  def _body_state(self):
    """For the face page: tilt from upright and the bumpers' tilts (rad),
    the policy's wheel commands and what the wheels got (-1..1). Scalars
    only, each left out while unknown."""
    out = {}
    for name, act in (('chosen', self._chosen), ('act', self._applied)):
      if act is not None:
        out[name + '_l'], out[name + '_r'] = float(act[0]), float(act[1])
    if self._theta is not None:
      zero = float(self.body['theta_zero']) if self.body else 0.0
      out['tilt'] = self._theta - zero
    if self.body:
      out['bumper_back'] = float(self.body['lo'])
      out['bumper_front'] = float(self.body['hi'])
      out['pain_zone'] = float(self.body['zone'])
    return out

  EVENT_REFRACTORY = 2.0
  EVENT_TAU_S = 10.0

  def _detect_event(self, arousal):
    """Phasic arousal: a moment that stands out from the last ~10 s (a
    push, a hit), not a robot that has been lying on a bumper all along."""
    base = self._arousal_base
    n = self.EVENT_TAU_S * self.policy.meta.get('obs_scale', {}).get('hz', 65.0) \
        / self.FEEL_EVERY
    self._arousal_base = arousal if base is None else base + (arousal - base) / n
    if not self.event_threshold or base is None:
      return
    phasic = arousal - base
    now = time.time()
    if phasic >= self.event_threshold and (
        self.event is None or now - self.event['t'] >= self.EVENT_REFRACTORY):
      self._events += 1
      self.event = dict(n=self._events, t=now, intensity=min(1.0, phasic / 0.5))

  def configure(self, settings):
    """The trainer's emotion settings (its pause frames' 'emotion')."""
    if not settings:
      return
    self.affect.update(settings.get('affect') or {})
    if settings.get('body'):
      self.body = dict(settings['body'])
    self.event_threshold = float(settings.get('emotion_event') or 0.0)
    self.event_signal = settings.get('event_signal') or 'arousal'
    if settings.get('reflex'):
      self.reflex_cfg.update(settings['reflex'])
    changed = False
    fe = settings.get('feel_every')
    if fe is not None and max(1, int(fe)) != self.FEEL_EVERY:
      self.FEEL_EVERY = max(1, int(fe))
      changed = True
    cfg = dict(self.emotion_cfg)
    for key, name in (('model', 'model'), ('arousal', 'arousal'),
                      ('empower_steps', 'empower_steps'),
                      ('efference', 'efference'),
                      ('empower_extra', 'empower_extra'),
                      ('arousal_eta', 'arousal_eta'),
                      ('arousal_z_s', 'arousal_z_s'),
                      ('empower_s', 'empower_s'),
                      ('dominance', 'dominance'),
                      ('evidence_k', 'evidence_k'),
                      ('evidence_s', 'evidence_s'),
                      ('feelings', 'feelings'), ('voice_id', 'voice_id')):
      if settings.get(key) is not None:
        cfg[name] = settings[key]
    if cfg != self.emotion_cfg or changed:
      self.emotion_cfg = cfg
      if self.policy is not None:
        with self._emo_lock:
          self.emotion = None
        self._install_emotion(self.policy)

  @staticmethod
  def build_blob(blob, path):
    """Write pushed weights to `path` and parse them; the slow half of an
    update.

    Touches nothing the control loop reads, so it can run on any thread (see
    bridge_link.Receiver); `install` the result on the control thread.

    A delta push (export.encode with a base) is rebuilt first from the push
    stored at `path`, which it must name as its base; otherwise this raises
    and the trainer, told so, sends the next push whole.
    """
    if is_delta(blob):
      blob = expand_delta(blob, path)
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix='.npz', dir=directory)
    with os.fdopen(fd, 'wb') as f:
      f.write(blob)
    os.replace(tmp, path)
    return NumpyPolicy(path)

  def load_blob(self, blob, stamp, directory):
    """Install weights pushed by the trainer. Returns True if they took."""
    try:
      self.install(self.build_blob(
          blob, os.path.join(directory, 'policy.npz')), stamp)
      return True
    except Exception as e:  # noqa: BLE001 -- never let this stop the robot
      self.errors += 1
      print('dreamerBridge: bad weight update %s: %s' % (stamp, e))
      return False

  # -- acting -------------------------------------------------------------

  def reset(self):
    """Start a new episode: drop the RSSM carry and flag the next step."""
    if self.policy is not None:
      self.carry = self.policy.initial()
    self.is_first = True
    self._pre = None
    self._rate = None
    self.fatigue.reset()
    if self.eye is not None:
      self.eye.reset()

  def observe(self, sensors, command=None, track=True):
    """Sensor dict -> the observation the network expects.

    Mirrors `robot.py:_obs`. Kept as its own method so the same scaling can be
    checked against the trainer's without running the network. `command` is
    (forward, turn) in [-1, 1], used only by a policy trained on the command
    task (its manifest lists a 'command' key); None is a centred stick.
    """
    s = self.policy.meta['obs_scale']
    theta = float(sensors['theta'])
    clip = s['obs_clip']
    orientation = np.clip(np.array([
        (theta - s['theta_zero']) / s['obs_theta_scale'],
        float(sensors['angular_velocity']) / s['obs_rate_scale'],
    ], np.float32), -clip, clip)
    wheels = np.clip(np.array([
        float(sensors['wheel_speed_l']), float(sensors['wheel_speed_r']),
    ], np.float32) * s['obs_wheel_scale'], -clip, clip)
    obs = {'orientation': orientation, 'wheels': wheels}
    if 'command' in self.policy.meta['obs_keys']:
      obs['command'] = np.clip(np.asarray(
          command if command is not None else (0.0, 0.0), np.float32), -1, 1)
    if 'position' in self.policy.meta['obs_keys'] and not track:
      # warm() and benchmark() pass made-up sensors with no wheel distances:
      # tracking those threw away the next real step's travel as a counter
      # jump and leaked an extra step, so the phone's position (its policy's
      # input and the travel limiter's) read ~1/3 of the trainer's (e30112).
      obs['position'] = np.clip(
          self.pos * s['obs_pos_scale'], -clip, clip).astype(np.float32)
    elif 'position' in self.policy.meta['obs_keys']:
      # Mirrors robot.py:track_position, one step per observation.
      dist = np.array([float(sensors.get('wheel_distance_l', 0.0)),
                       float(sensors.get('wheel_distance_r', 0.0))])
      step = (np.zeros(2) if self.prev_dist is None
              else dist - self.prev_dist)
      step[np.abs(step) > s['pos_jump']] = 0.0
      self.pos = self.pos * np.exp(-1.0 / (s['pos_tau'] * s['hz'])) + step
      self.prev_dist = dist
      obs['position'] = np.clip(
          self.pos * s['obs_pos_scale'], -clip, clip).astype(np.float32)
    if self.eye is not None:
      obs.update(self.eye.observe(advance=track))
    return obs

  def limit(self, act):
    """The trainer's limits on the action act() chose: fatigue, then travel."""
    act = self.fatigue(act)
    lo, hi = self.travel
    if hi > 0:
      act = travel_limit(act, float(self.pos.mean()), lo, hi, self._travel_latch)
    return act

  def applied(self, act):
    """The wheels got `act`, not the action act() chose (clipped by the
    trainer's cap, held by a pause or a brake, or the trainer's own drive).
    The next step's RSSM input is what really happened, as in replay."""
    self._applied = [float(a) for a in act]
    if self.carry is not None:
      # Only the wheels' part is replaced: a gaze action (camera) stays.
      prev = self.carry['prevact']
      self.carry = dict(self.carry, prevact=np.concatenate([
          np.asarray(act, np.float32), prev[len(act):]]).astype(np.float32))
      self._pre = None
    self._efference(act)
    if (self.body is not None and self._theta is not None
        and self.body.get('pain_mode', 'bumper') != 'impact'):
      self.pain = pain_signal(self._theta, self.body, act, self._chosen)
    self._fast_affect()

  def _efference(self, act):
    """The efference copy: when the wheels got something other than the
    policy's intended action, the deterministic state one prior step on the
    intended action would reach, for the next step's arousal (EmotionV2)."""
    self._eff_next = None
    emo, intended = self.emotion, self._intended
    last = getattr(self.policy, 'last_post', None)
    if (intended is None or last is None or emo is None
        or not hasattr(emo, 'efference_deter')):
      return
    if np.allclose(np.asarray(intended, np.float32),
                   np.asarray(act, np.float32)[:len(intended)], atol=1e-6):
      return
    try:
      self._eff_next = emo.efference_deter(last[0], last[1], intended)
    except Exception as e:  # noqa: BLE001
      print('dreamerBridge: efference failed: %s' % e)

  @property
  def emotion_state(self):
    """What the face page gets. With a camera, also `gaze`: where the retina
    looks in the frame now (x right, y up, in half frames), whoever moves it
    (the policy here, or the trainer), and `cam_up` (the camera's axis
    above the horizon, rad: a positive tilt leans the screen side down). Sent without emotion heads too. face.html turns it into
    the direction the drawn eyes look."""
    st = self._emotion_state
    eye = self.eye
    if eye is None or not eye.gaze_on or not eye.frames:
      return st
    g = eye.gaze   # replaced whole by Eye.move, so this read is consistent
    return dict(st or {}, gaze=[float(g[0]), float(g[1])],
                cam_up=-float(self._theta or 0.0))

  @emotion_state.setter
  def emotion_state(self, state):
    self._emotion_state = state

  def _fast_affect(self):
    """Refresh the fast parts of emotion_state every control step: pain,
    its share of arousal and valence, and the body. The world-model signals
    update every FEEL_EVERY steps; pain is a sensation and reaches the face
    at once (a bumper hit used to wait up to FEEL_EVERY steps; FACE_MATHS.md
    section 6). A new dict each time: the web thread reads it unlocked."""
    st = self._emotion_state
    if st and st.get('model') == 'v2':
      # v2: pain reaches the face through pleasure's outcome term, which
      # feel() fades in every step; refresh it from the current statistics.
      emo = self.emotion
      if emo is not None and hasattr(emo, 'pleasure_now'):
        p = emo.pleasure_now()
        st = dict(st, valence=p, pleasure=p, mood=p,
                  pain=min(float(self.pain[0]), 1.0), **self._body_state())
        self._emotion_state = st
      return
    if not st or st.get('drive') is None:
      return
    pain = min(float(self.pain[0]), 1.0)
    hurt = pain * (1.0 - 0.5 * st['control'])
    pw = self.emotion.pain_w if self.emotion is not None else 1.0
    st = dict(st, pain=pain, hurt=hurt,
              valence=float(min(1.0, max(-1.0, st['base_valence'] - hurt))),
              arousal=float(1.0 / (1.0 + np.exp(-(st['drive'] + pw * 3.0 * pain) / 2.0))),
              **self._body_state())
    self._emotion_state = st

  def prepare(self):
    """Run the observation-independent half of the next step now.

    Call it in the slack after an action has been applied. `act` then only
    has the encode/posterior/actor half left when the observation lands --
    roughly half the time and half the weights, on a core that is cold by
    then anyway.
    """
    if self.policy is None:
      return
    t0 = time.monotonic()
    self._pre = (self.carry, self.is_first,
                 self.policy.precompute(self.carry, self.is_first))
    if self.eye is not None and self.policy.meta.get('cnn'):
      # The next image is fixed already (the gaze moved in act(); the frame
      # is the newest now), so the conv encoder runs here too, off the
      # sensor-to-wheels path; act() finds its tokens cached.
      self.policy.image_tokens(self.eye.prepare())
    self.last_prepare_ms = (time.monotonic() - t0) * 1e3

  def act(self, sensors, command=None):
    """One policy step. Returns (obs, action) with action as a 2-list.

    The observation is returned too because the trainer needs exactly the one
    the action was computed from -- recomputing it there from the same sensors
    would be the same numbers today and a silent divergence the first time
    either side's scaling changes.
    """
    t0 = time.monotonic()
    obs = self.observe(sensors, command)
    self._theta = float(sensors['theta'])
    rate = float(sensors.get('angular_velocity', 0.0))
    pain, self.impact = impact_pain(
        rate, None if self.is_first else self._rate,
        *((self.body or {}).get('iota0', 1.0), (self.body or {}).get('iota1', 3.0)))
    self._rate = rate
    if self.body is not None:
      if self.body.get('pain_mode', 'bumper') == 'impact':
        self.pain = (pain, 0.0, 0.0)
      else:
        self.pain = pain_signal(self._theta, self.body)
    self.policy.explore = self.explore_scale()
    self.was_first = self.is_first
    pre = self._pre
    self._pre = None
    if pre is not None and pre[0] is self.carry and pre[1] == self.is_first:
      deter = pre[2]
      self.prepared += 1
    else:
      deter = self.policy.precompute(self.carry, self.is_first)
    # is_first: an HRL policy's manager re-decides on a reset (its carry
    # from reset() already would; this also covers a carry kept across one).
    act, self.carry = self.policy.finish(obs, self.carry, deter, mode=self.mode,
                                         is_first=self.was_first)
    # The efference state computed at the last applied() belongs to this
    # step's posterior (none at an episode's first step).
    self._eff_deter = None if self.was_first else self._eff_next
    self._eff_next = None
    self.is_first = False
    self.steps += 1
    self.last_ms = (time.monotonic() - t0) * 1e3
    self._chosen = [float(act[0]), float(act[1])]
    if self.eye is not None and len(act) > 2:
      # The gaze action after the wheels' (sorted action keys): the next
      # observation is taken where it moved the eye, as in the arena.
      self.gaze_act = [float(a) for a in act[2:4]]
      self.eye.move(self.gaze_act)
    self._intended = list(self._chosen)
    return obs, list(self._chosen)

  def explore_scale(self):
    """How widely to sample around the policy's mean: wider with arousal
    while the mood is low (distress, a plateau: Aston-Jones & Cohen 2005's
    tonic mode), narrower with pain (do what is known to work)."""
    k = float(self.affect.get('explore', 0.0))
    st = self._emotion_state
    if not k or not st:
      return 1.0
    scale = 1.0 + k * st['arousal'] * max(0.0, -st['mood']) - k * self.pain[0]
    return float(min(2.0, max(0.5, scale)))

  def modulate(self, act):
    """The policy's action after affect, before the trainer's limits.
    Excited (arousal with a good mood) moves bigger: x(1 + vigour x arousal
    x valence+). In pain toward a bumper it drives to catch the fall: a
    positive wheel command drives forward, the way to catch a forward
    lean. The app calls this between act() and limit()."""
    vig, catch = (float(self.affect.get(k, 0.0)) for k in ('vigour', 'catch'))
    st = self._emotion_state
    if vig and st:
      g = 1.0 + vig * st['arousal'] * max(0.0, st['valence'])
      act = [a * g for a in act]
    if catch and self.body is not None:
      _, front, back = self.pain
      act = [a + catch * (front - back) for a in act]
    # What the trainer's limits are measured against: a reflex overriding
    # this hurts (applied), the affect's own change does not.
    self._chosen = [float(min(1.0, max(-1.0, a))) for a in act]
    self._intended = list(self._chosen)
    return self.reflex(list(self._chosen))

  def reflex(self, act):
    """The catch reflex (reflex_cfg 'on'; settings env.robot.catch_*): roll
    the intended command a for `steps` steps through the world model, read
    the threat critic's T(a), and when T(a) is over the limit move the drive
    (both wheels together) to lower it. Needs emotion weights with the
    threat critic (cval). A learned safety filter after ATACOM (Liu et al.
    2025), with the world model for the physics: it fires on a prediction
    and is only as good as the model.

    The limit: `tmax` (absolute), or with z > 0 relative to this run,
    mean + z SD of T(a) (of log T(a) with `zlog`) over a running window of
    `window` steps (an exponential average; silent for the first `window`
    steps; never below `tmin`; see _reflex_limit). `rising`
    fires only while T(a) is above its value one step before.

    mode 'slope' (the first version): k(a) = T(a) - limit, step back along
    its slope, a' = a - k(a) / g with g = (k(a + eps) - k(a - eps)) / 2 eps;
    skipped when |g| is tiny; |a' - a| capped at dmax if dmax > 0.
    mode 'search': try a + d for d in 0, +-offsets (both wheels, clipped)
    in one batch, send the one closest to a whose T is under the limit,
    else the one with the lowest T. Robust to a flat T along the drive.

    every > 1: evaluate every `every` steps and in between add the last
    evaluation's drive change to the new command (a held correction; the
    rollout holds the command `steps` steps anyway), to bound the cost."""
    self.reflex_last = 0.0
    self.reflex_ms = 0.0
    cfg, emo = self.reflex_cfg, self.emotion
    if (not cfg.get('on') or emo is None or not getattr(emo, 'has_threat', False)
        or getattr(self.policy, 'last_post', None) is None):
      return act
    every = max(1, int(cfg.get('every', 1) or 1))
    self._rcount += 1
    if (self._rcount - 1) % every:
      if not self._rdelta:
        return act
      out = [float(min(1.0, max(-1.0, x + self._rdelta))) for x in act]
      self.reflex_last = float(np.mean(np.subtract(out, act)))
      return out
    t0 = time.monotonic()
    self._rdelta = 0.0
    try:
      out = self._reflex(act, cfg, emo)
    except Exception as e:  # noqa: BLE001 -- never let the reflex stop the robot
      print('dreamerBridge: reflex failed: %s' % e)
      out = act
    self.reflex_ms = (time.monotonic() - t0) * 1e3
    return out

  def _reflex_limit(self, t, cfg):
    """The limit for this step's T(a) = t, updating the running stats:
    an exponential mean and variance over ~`window` steps, of log T with
    'zlog' (T floored at 1e-4: scale-free, as the critic's level falls by
    100x while the policy learns). After the warm-up each sample enters
    capped at mean + 2 SD, so the spikes the reflex is for barely widen
    the limit (a 20-step spike: ~5%); a lasting rise still moves it."""
    z = float(cfg.get('z', 0.0) or 0.0)
    if z <= 0:
      return float(cfg.get('tmax', 0.5))
    log = bool(cfg.get('zlog'))
    x = float(np.log(max(t, 1e-4))) if log else t
    window = max(2, int(cfg.get('window', 650)))
    if self._rstat is None:
      self._rstat = (0, x, 0.0)
    n, mu, var = self._rstat
    # The SD has a floor in log space (0.1, a factor 1.1): a critic sitting
    # at the 1e-4 floor through the warm-up left SD 0, the cap below then
    # kept it there, and the limit stuck at 1e-4 (round RF: the reflex fired
    # on every step from minute 1).
    sd = max(float(np.sqrt(var)), 0.1) if log else float(np.sqrt(var))
    if n >= window:
      limit = mu + z * sd
      x = min(x, mu + 2 * sd)
    else:
      limit = float('inf')
    alpha = max(1.0 / window, 1.0 / (n + 1))
    d = x - mu
    mu += alpha * d
    var = (1 - alpha) * (var + alpha * d * d)
    self._rstat = (n + 1, mu, var)
    limit = float(np.exp(limit)) if log and np.isfinite(limit) else float(limit)
    # tmin: never fire below this absolute threat, whatever the run's level.
    return max(limit, float(cfg.get('tmin', 0.0) or 0.0))

  def _reflex(self, act, cfg, emo):
    mode = str(cfg.get('mode', 'slope') or 'slope')
    steps = int(cfg.get('steps', 4))
    deter, stoch, _ = self.policy.last_post
    a = np.asarray(act, np.float32)
    if mode == 'search':
      offs = [float(x) for x in str(cfg.get('offsets', '0.25,0.5,1')).split(',')
              if x.strip()]
      deltas = np.array([0.0] + [s * o for o in sorted(offs) for s in (-1, 1)],
                        np.float32)
      cands = np.clip(a[None] + deltas[:, None], -1.0, 1.0).astype(np.float32)
    elif mode == 'slope':
      eps = float(cfg.get('eps', 0.1))
      cands = np.stack([a, a + eps, a - eps]).astype(np.float32)
    else:
      raise ValueError('reflex mode %r' % mode)
    T = np.asarray(emo.threat_after(deter, stoch, cands, steps), np.float64)
    t0 = float(T[0])
    limit = self._reflex_limit(t0, cfg)
    prev, self._rprev = self._rprev, t0
    self.reflex_threat, self.reflex_thr = t0, limit
    if t0 <= limit or (cfg.get('rising') and prev is not None and t0 <= prev):
      return act
    if mode == 'search':
      ok = np.flatnonzero(T <= limit)
      if len(ok):   # the nearest safe one (after the clip), then the safest
        dist = np.abs(cands[ok] - a[None]).mean(1)
        best = int(ok[np.lexsort((T[ok], np.round(dist, 6)))[0]])
      else:
        best = int(np.argmin(T))
      if best == 0:
        return act
      self._rdelta = float(deltas[best])
      out = [float(min(1.0, max(-1.0, x + self._rdelta))) for x in act]
    else:
      k = T - limit
      g = (k[1] - k[2]) / (2 * eps)
      if abs(g) < 1e-6:
        return act
      delta = float(-k[0] / g)
      dmax = float(cfg.get('dmax', 0.0) or 0.0)
      if dmax > 0:
        delta = float(np.clip(delta, -dmax, dmax))
      self._rdelta = delta
      out = [float(min(1.0, max(-1.0, x + delta))) for x in act]
    self.reflex_last = float(np.mean(np.subtract(out, act)))
    return out

  def warm(self):
    """A throwaway step on the current carry, to bring the core up to speed
    before the real one. Nothing is kept: the carry is not advanced and the
    result is dropped. Only the RNG moves, which is harmless."""
    t0 = time.monotonic()
    sensors = dict(theta=0.0, angular_velocity=0.0,
                   wheel_speed_l=0.0, wheel_speed_r=0.0)
    pre = self._pre
    deter = pre[2] if pre is not None else self.policy.precompute(self.carry)
    self.policy.finish(self.observe(sensors, track=False), self.carry, deter)
    self.last_warm_ms = (time.monotonic() - t0) * 1e3

  # -- diagnostics --------------------------------------------------------

  def benchmark(self, n=30):
    """Time each stage on this device and return a one-line summary.

    Run at startup because the phone is 50-100x slower than the workstation
    the port was written on, and which stage dominates is not predictable from
    there: the first on-robot measurement (2026-09-07) came in at 16.7ms per
    step against a 20ms control period, which is the difference between a 50Hz
    robot and a 28Hz one.
    """
    import numpy as _np
    sensors = dict(theta=0.02, angular_velocity=0.1,
                   wheel_speed_l=10.0, wheel_speed_r=-10.0)
    obs = self.observe(sensors, track=False)
    carry = self.policy.initial()
    p = self.policy
    # Warm up: first touch of each array pays page-in and any lazy dispatch.
    for _ in range(5):
      p.step(obs, carry, is_first=False)

    def timeit(fn):
      t0 = time.monotonic()
      for _ in range(n):
        fn()
      return (time.monotonic() - t0) / n * 1e3

    tokens = p._encode(obs)
    deter = p._core(carry['deter'], carry['stoch'], _np.zeros(2, _np.float32))
    stoch, _ = p._obs_stoch(deter, tokens)
    parts = [
        ('encode', lambda: p._encode(obs)),
        ('core', lambda: p._core(
            carry['deter'], carry['stoch'], _np.zeros(2, _np.float32))),
        ('stoch', lambda: p._obs_stoch(deter, tokens)),
        ('actor', lambda: p._actor(deter, stoch, 'train')),
    ]
    if getattr(p, 'hrl', None):
      # HRL: the manager and the goal decoder run only when the manager
      # decides (every few steps); the reach test runs on the others.
      # 'total' below is a deciding step (the carry is fresh).
      skill = p._sample_skill(p._manager_logits(deter, stoch)['skill'], 'eval')
      goal = p._decode_goal(skill)
      parts += [
          ('manager', lambda: p._manager_logits(deter, stoch)),
          ('goaldec', lambda: p._decode_goal(skill)),
      ]
      if p.hrl.get('reach_mode'):
        parts.append(('reach', lambda: p._reached(goal, deter, stoch)))
    parts.append(('total', lambda: p.step(obs, carry, is_first=False)))
    return '  '.join(f'{name} {timeit(fn):.2f}ms' for name, fn in parts)
