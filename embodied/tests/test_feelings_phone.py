"""The phone's feelings (deploy/emotion.py EmotionFeelings / FeelReadout)
against the arena's readout (embodied/core/feelings.py): same inputs, same
P/A/D and modulators; and the world-model inputs against embodied.jax.outs.

The recorded-rollout check reads an arena rollout with log/nm_* arrays
(FEEL_ROLLOUT, default affect_scratch/diag_1211/flat_e45300_601.npz) and is
skipped where that file is absent (the MacBook)."""

import os
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dreamerv3' / 'deploy'))
sys.path.insert(0, str(ROOT))

import emotion  # noqa: E402
import policy_runner  # noqa: E402
from embodied.core import feelings  # noqa: E402

KEYS = ('P', 'A', 'D', 'dopamine', 'noradrenaline', 'serotonin',
        'acetylcholine', 'delta', 'mood', 'face_a')
ROLLOUT = os.environ.get(
    'FEEL_ROLLOUT',
    '/work/DoyaU/vasilache/work/affect_scratch/diag_1211/flat_e45300_601.npz')
NEED = ('reward', 'nm_value', 'nm_surprise', 'nm_prior_ent', 'nm_post_ent',
        'nm_threat', 'pain', 'first')


def _compare(rec, robots, hz, horizon, against='hook', **kw):
  """Max |phone - arena| per output. against='hook': the arena's live path
  (FaceHook: Feelings.step on Python floats, as the phone does);
  'series': feelings.series, the offline re-render, which feeds the float32
  recordings in unconverted (so float32 arithmetic in places: ~1e-5)."""
  ref = feelings.series(rec, robots, hz, horizon, **kw) if against == 'series' else None
  worst = {k: 0.0 for k in KEYS}
  for k in range(robots):
    f = emotion.FeelReadout(hz, horizon, **kw)
    g = feelings.Feelings(hz, horizon, **kw)
    for t in range(len(rec['reward'])):
      x = (float(rec['reward'][t][k]), float(rec['nm_value'][t][k]),
           float(rec['nm_surprise'][t][k]), float(rec['nm_prior_ent'][t][k]))
      first, post = bool(rec['first'][t][k]), float(rec['nm_post_ent'][t][k])
      r = f.step(*x, first=first, post_ent=post)
      q = ref[k][t] if ref else g.step(*x, float(rec['nm_threat'][t][k]),
                                       float(rec['pain'][t][k]), first, post_ent=post)
      for key in KEYS:
        worst[key] = max(worst[key], abs(r[key] - q[key]))
  return worst


def test_readout_matches_on_random_inputs():
  rng = np.random.default_rng(0)
  T, n = 3000, 2
  rec = dict(reward=rng.normal(0, 0.01, (T, n)),
             nm_value=np.cumsum(rng.normal(0, 0.05, (T, n)), 0),
             nm_surprise=np.abs(rng.normal(3, 2, (T, n))),
             nm_prior_ent=np.abs(rng.normal(20, 3, (T, n))),
             nm_post_ent=np.abs(rng.normal(15, 3, (T, n))),
             nm_threat=np.zeros((T, n)), pain=np.zeros((T, n)),
             first=rng.random((T, n)) < 0.002)
  for kw in ({}, dict(norm='z'), dict(arousal='pearce_hall')):
    worst = _compare(rec, n, 65.0, 130, **kw)
    assert max(worst.values()) < 1e-12, (kw, worst)


@pytest.mark.skipif(not os.path.exists(ROLLOUT), reason='no recorded rollout here')
def test_readout_matches_on_recorded_rollout():
  d = np.load(ROLLOUT, allow_pickle=True)
  rec = {k: np.asarray(d[k]) for k in NEED}
  hz = float(d['hz'])
  horizon = int(d['horizon']) if 'horizon' in d.files else 333
  worst = _compare(rec, rec['reward'].shape[1], hz, horizon)
  print('max |phone - arena live| over', rec['reward'].shape, worst)
  assert max(worst.values()) < 1e-12, worst
  offline = _compare(rec, rec['reward'].shape[1], hz, horizon, 'series')
  print('max |phone - feelings.series|', offline)
  assert max(offline.values()) < 1e-3, offline


# -- the world-model inputs ------------------------------------------------------

D, G, S, C, H, BINS = 8, 2, 4, 3, 6, 15


class ToyPolicy:
  """What EmotionFeelings reads of a NumpyPolicy: `w`, `meta`, `last_post`."""

  def __init__(self, seed=0, hrl=False, valnorm=None):
    rng = np.random.default_rng(seed)
    n = lambda *shape: rng.normal(0, 0.5, shape).astype(np.float32)  # noqa: E731
    w = {}
    w['dyn/prior0/kernel'], w['dyn/prior0/bias'] = n(D, H), n(H)
    w['dyn/prior0norm/scale'] = np.ones(H, np.float32)
    w['dyn/priorlogit/kernel'], w['dyn/priorlogit/bias'] = n(H, S * C), n(S * C)
    critic = 'mgr_extr_val' if hrl else 'val'
    w[f'{critic}/mlp/linear0/kernel'] = n(D + S * C, H)
    w[f'{critic}/mlp/linear0/bias'] = n(H)
    w[f'{critic}/mlp/norm0/scale'] = np.ones(H, np.float32)
    w[f'{critic}/head/logits/kernel'] = n(H, BINS)
    w[f'{critic}/head/logits/bias'] = n(BINS)
    if valnorm:
      for k, v in valnorm[1].items():
        w[f'mgr_extr_valnorm/{k}/value'] = np.float32(v)
    self.w = w
    self.meta = dict(stoch=S, classes=C, blocks=G, dynlayers=0, unimix=0.01,
                     obs_scale=dict(hz=65.0),
                     emotion=dict(gamma=1 - 1 / 130, horizon=130.0,
                                  **({'valnorm': valnorm[0]} if valnorm else {})))
    if hrl:
      self.meta['hrl'] = dict(skill_shape=[4, 4])
    self.last_post = (n(D), np.eye(C, dtype=np.float32)[rng.integers(0, C, S)],
                      n(S, C))


def test_inputs_match_jax_outs():
  jax = pytest.importorskip('jax')
  try:
    jax.devices()
  except RuntimeError:   # a login node: no GPU for the CUDA build
    jax.config.update('jax_platforms', 'cpu')
  import jax.numpy as jnp
  from embodied.jax import outs
  pol = ToyPolicy()
  emo = emotion.EmotionFeelings(pol)
  deter, stoch, logit = pol.last_post
  surprise, prior_ent, post_ent, value = emo.inputs(deter, logit, stoch)
  prior = jnp.asarray(emo.prior_logit(deter))
  dist = lambda x: outs.Agg(outs.OneHot(jnp.asarray(x), 0.01), 1, jnp.sum)  # noqa: E731
  assert surprise == pytest.approx(float(dist(logit).kl(dist(prior))), rel=1e-5)
  assert prior_ent == pytest.approx(float(dist(prior).entropy()), rel=1e-5)
  assert post_ent == pytest.approx(float(dist(logit).entropy()), rel=1e-5)
  # The critic: outs.TwoHot.pred on the head's logits.
  w = pol.w
  x = np.concatenate([deter, stoch.reshape(-1)])
  x = emotion.silu(emotion.rms_norm(x @ w['val/mlp/linear0/kernel']
                                    + w['val/mlp/linear0/bias'], w['val/mlp/norm0/scale']))
  logits = x @ w['val/head/logits/kernel'] + w['val/head/logits/bias']
  bins = jnp.asarray(emotion._bins(BINS), jnp.float32)
  ref = float(outs.TwoHot(jnp.asarray(logits), bins).pred())
  assert value == pytest.approx(ref, rel=1e-5, abs=1e-7)
  del jax


def test_hrl_uses_the_manager_critic_denormalised():
  cfg = dict(impl='meanstd', rate=0.01, limit=1e-8, debias=True)
  stats = dict(mean=0.5, sqrs=2.0, corr=0.5)
  pol = ToyPolicy(hrl=True, valnorm=(cfg, stats))
  emo = emotion.EmotionFeelings(pol)
  assert emo.critic == 'mgr_extr_val'
  mean = 0.5 / 0.5
  assert emo.voff == pytest.approx(mean)
  assert emo.vscale == pytest.approx(np.sqrt(2.0 / 0.5 - mean ** 2))
  raw = emotion.EmotionFeelings(ToyPolicy(hrl=True))
  deter, stoch, logit = pol.last_post
  assert emo.value(deter, stoch) == pytest.approx(
      raw.value(deter, stoch) * emo.vscale + emo.voff)


def test_runner_defaults_to_feelings():
  r = policy_runner.PolicyRunner()
  pol = ToyPolicy()
  r.policy = pol
  r._install_emotion(pol)
  assert isinstance(r.emotion, emotion.EmotionFeelings)
  for i in range(20):
    r.was_first = i == 0
    r.feel(0.01)
  st = r.emotion_state
  assert st['model'] == 'feelings'
  assert all(np.isfinite(v) for k, v in st.items() if k != 'model')
  for k in ('P', 'A', 'D', 'DA', 'NA', '5HT', 'ACh', 'valence', 'arousal',
            'dominance', 'mood', 'voice_amp', 'voice_f0'):
    assert k in st, k
  assert st['valence'] == st['P'] and st['arousal'] == pytest.approx(
      min(1.0, max(0.0, 0.45 + 0.5 * st['A'])))
  # Old models stay selectable; new weights keep the readout's statistics.
  emo = r.emotion
  r._install_emotion(pol)
  assert r.emotion is emo and emo.readout.v_prev is not None


def test_camera_gaze_reaches_the_face():
  """With a camera the face gets where the retina looks, with or without
  emotion heads, whoever moves the gaze; without one nothing changes."""
  from dreamerv3.deploy.numpy_vision import Eye
  from dreamerv3.deploy.policy_runner import PolicyRunner
  r = PolicyRunner()
  assert r.emotion_state is None
  r.eye = Eye()
  assert r.emotion_state is None   # no camera frame yet
  r.eye.set_frame(np.zeros((192, 192, 3), np.uint8))
  r.eye.move([1.0, -1.0])
  st = r.emotion_state
  assert np.allclose(st['gaze'], r.eye.gaze) and st['gaze'][0] > 0 > st['gaze'][1]
  r._theta = 0.1                   # leaning screen side down
  r.emotion_state = dict(valence=0.2)
  st = r.emotion_state
  assert st['valence'] == 0.2 and st['cam_up'] == -0.1
  r.eye = None
  assert r.emotion_state == dict(valence=0.2)
