import importlib
import os
import pathlib
import sys
from functools import partial as bind

folder = pathlib.Path(__file__).parent
sys.path.insert(0, str(folder.parent))
sys.path.insert(1, str(folder.parent.parent))
__package__ = folder.name

import collections
import re

import elements
import embodied
import numpy as np
import portal
import ruamel.yaml as yaml


class TorchTensorBoardOutput:
  """TensorBoard scalars without a TensorFlow dependency.

  elements.logger.TensorBoardOutput imports tensorflow, which is a heavy
  dependency to add purely to write scalars and is not installed in this venv.
  torch's SummaryWriter produces the same event files.
  """

  def __init__(self, logdir, fps=20, pattern=r'.*'):
    from torch.utils.tensorboard import SummaryWriter
    self._writer = SummaryWriter(str(logdir), flush_secs=20)
    self._pattern = re.compile(pattern)

  def __call__(self, summaries):
    for step, name, value in summaries:
      if not self._pattern.search(name):
        continue
      try:
        if isinstance(value, str):
          self._writer.add_text(name, value, step)
          continue
        value = np.asarray(value)
        if value.ndim == 0:
          self._writer.add_scalar(name, float(value), step)
        elif value.ndim == 1:
          self._writer.add_histogram(name, value, step)
        elif value.ndim in (2, 3):
          image = value if value.ndim == 3 else value[..., None]
          if image.dtype != np.uint8:
            image = (255 * np.clip(image, 0, 1)).astype(np.uint8)
          self._writer.add_image(name, image, step, dataformats='HWC')
        # Videos are skipped: add_video needs moviepy, and episode footage is
        # already available through the wandb output.
      except Exception:
        # A logging backend must never take the run down with it, which is
        # exactly what the tensorflow import did.
        continue
    self._writer.flush()


class WandBOutputWithFPS(elements.logger.WandBOutput):
  """WandBOutput that passes a configurable fps to wandb.Video for faster gifs."""

  def __init__(self, name, video_fps=4, report_video_fps=None, videos=True, **kwargs):
    super().__init__(name, **kwargs)
    self._video_fps = video_fps
    # Report videos are subsampled by report_video_time_stride, so they need a
    # proportionally lower fps to appear at the same speed as episode videos.
    self._report_video_fps = report_video_fps if report_video_fps is not None else video_fps
    self._videos = videos

  def __call__(self, summaries):
    import wandb
    bystep = collections.defaultdict(dict)
    for step, name, value in summaries:
      if not self._pattern.search(name):
        continue
      if isinstance(value, str):
        bystep[step][name] = value
      elif len(value.shape) == 0:
        bystep[step][name] = float(value)
      elif len(value.shape) == 1:
        bystep[step][name] = wandb.Histogram(value)
      elif len(value.shape) in (2, 3):
        value = value[..., None] if len(value.shape) == 2 else value
        assert value.shape[3] in [1, 3, 4], value.shape
        if value.dtype != np.uint8:
          value = (255 * np.clip(value, 0, 1)).astype(np.uint8)
        value = np.transpose(value, [2, 0, 1])
        bystep[step][name] = wandb.Image(value)
      elif len(value.shape) == 4:
        if not self._videos:
          continue
        assert value.shape[3] in [1, 3, 4], value.shape
        value = np.transpose(value, [0, 3, 1, 2])
        if value.dtype != np.uint8:
          value = (255 * np.clip(value, 0, 1)).astype(np.uint8)
        # Episode rollout videos (epstats/) are 1 frame/step → use full fps.
        # Report videos are stride-subsampled → use the lower report fps.
        fps = self._video_fps if name.startswith('epstats/') else self._report_video_fps
        bystep[step][name] = wandb.Video(value, fps=fps, format='gif')
    for step, metrics in bystep.items():
      self._wandb.log(metrics, step=step)


def main(argv=None):
  from .agent import Agent
  [elements.print(line) for line in Agent.banner]

  configs = elements.Path(folder / 'configs.yaml').read()
  configs = yaml.YAML(typ='safe').load(configs)
  parsed, other = elements.Flags(configs=['defaults']).parse_known(argv)
  config = elements.Config(configs['defaults'])
  for name in parsed.configs:
    config = config.update(configs[name])
  config = elements.Flags(config).parse(other)
  config = robot_timing(config)
  config = config.update(logdir=(
      config.logdir.format(timestamp=elements.timestamp())))

  if 'JOB_COMPLETION_INDEX' in os.environ:
    config = config.update(replica=int(os.environ['JOB_COMPLETION_INDEX']))
  print('Replica:', config.replica, '/', config.replicas)

  logdir = elements.Path(config.logdir)
  print('Logdir:', logdir)
  print('Run script:', config.script)
  if not config.script.endswith(('_env', '_replay')):
    logdir.mkdir()
    if config.script != 'online_actor':
      config.save(logdir / 'config.yaml')

  def init():
    elements.timer.global_timer.enabled = config.logger.timer

  portal.setup(
      errfile=config.errfile and logdir / 'error',
      clientkw=dict(logging_color='cyan'),
      serverkw=dict(logging_color='cyan'),
      initfns=[init],
      ipv6=config.ipv6,
  )

  args = elements.Config(
      **config.run,
      neuromod=dict(config.agent.neuromod, horizon=config.agent.horizon),
      faces=bool(config.task.startswith('arena')
                 and config.env.arena.get('faces', False)),
      replica=config.replica,
      replicas=config.replicas,
      logdir=config.logdir,
      batch_size=config.batch_size,
      batch_length=config.batch_length,
      report_length=config.report_length,
      consec_train=config.consec_train,
      consec_report=config.consec_report,
      replay_context=config.replay_context,
      online_actor_flush_steps=config.online_actor_flush_steps,
      online_sync_every=config.online_sync_every,
      online_publish_every=config.online_publish_every,
      # The phone's face (env.robot.weights_emotion) needs the critic and the
      # reward head in the published weights, beside the acting ones.
      # Under HRL the readout's critic is the manager's (mgr_extr_val and its
      # valnorm); a flat agent has neither, so the regex is the same for both.
      online_publish_extra=(
          '^(val|rew|cval|cst|retnorm|cretnorm|mgr_extr_val|mgr_extr_valnorm)/'
          if bool(
          config.env.get('robot', {}).get('weights_emotion', False)) else ''),
      online_replay_sync_interval=config.online_replay_sync_interval,
      online_max_train_repeats=config.online_max_train_repeats,
      online_ratio_switch=config.online_ratio_switch,
      online_ratio_late=config.online_ratio_late,
      online_ratio_switch_reward=config.online_ratio_switch_reward,
      online_wm_ratio=config.online_wm_ratio,
      online_freeze_model_at=config.online_freeze_model_at,
      online_freeze_ac_at=config.online_freeze_ac_at,
      online_learner_fps=config.online_learner_fps,
      online_sp=config.online_sp,
      online_arousal=config.online_arousal,
      online_progress=config.online_progress,
  )

  if config.script == 'train':
    if config.online_learning:
      actor_agent = bind(make_agent, config)
      if config.online_actor_cpu:
        actor_agent = bind(make_agent, config.update(
            jax=config.jax.update(platform='cpu', prealloc=False)))
      actor_replay = bind(make_online_actor_replay, config, 'replay')
      embodied.run.online.launch(
          bind(make_agent, config),
          bind(make_env, config),
          bind(make_logger, config),
          bind(make_replay, config, 'replay'),
          bind(make_stream, config),
          args,
          make_actor_agent=actor_agent,
          make_actor_replay=actor_replay)
    else:
      embodied.run.train(
          bind(make_agent, config),
          bind(make_replay, config, 'replay'),
          bind(make_env, config),
          bind(make_stream, config),
          bind(make_logger, config),
          args)

  elif config.script == 'online_learner':
    embodied.run.online.standalone_learner(
        bind(make_agent, config),
        bind(make_logger, config),
        bind(make_replay, config, 'replay'),
        bind(make_stream, config),
        args)

  elif config.script == 'online_actor':
    actor_agent = bind(make_agent, config)
    if config.online_actor_cpu:
      actor_agent = bind(make_agent, config.update(
          jax=config.jax.update(platform='cpu', prealloc=False)))
    embodied.run.online.standalone_actor(
        actor_agent,
        bind(make_env, config),
        bind(make_logger, config),
        bind(make_online_actor_replay, config, 'replay'),
        args)

  elif config.script == 'train_eval':
    embodied.run.train_eval(
        bind(make_agent, config),
        bind(make_replay, config, 'replay'),
        bind(make_replay, config, 'eval_replay', 'eval'),
        bind(make_env, config),
        bind(make_env, config),
        bind(make_stream, config),
        bind(make_logger, config),
        args)

  elif config.script == 'eval_only':
    embodied.run.eval_only(
        bind(make_agent, config),
        bind(make_env, config),
        bind(make_logger, config),
        args)

  elif config.script == 'parallel':
    embodied.run.parallel.combined(
        bind(make_agent, config),
        bind(make_replay, config, 'replay'),
        bind(make_replay, config, 'replay_eval', 'eval'),
        bind(make_env, config),
        bind(make_env, config),
        bind(make_stream, config),
        bind(make_logger, config),
        args)

  elif config.script == 'parallel_env':
    is_eval = config.replica >= args.envs
    embodied.run.parallel.parallel_env(
        bind(make_env, config), config.replica, args, is_eval)

  elif config.script == 'parallel_envs':
    is_eval = config.replica >= args.envs
    embodied.run.parallel.parallel_envs(
        bind(make_env, config), bind(make_env, config), args)

  elif config.script == 'parallel_replay':
    embodied.run.parallel.parallel_replay(
        bind(make_replay, config, 'replay'),
        bind(make_replay, config, 'replay_eval', 'eval'),
        bind(make_stream, config),
        args)

  else:
    raise NotImplementedError(config.script)


def make_agent(config):
  from .agent import Agent
  env = make_env(config, 0)
  # 'log/' is diagnostics; 'executed/' is the action an env with its own
  # controller reports back (see embodied/core/driver.py). Neither is an
  # observation, so neither belongs in the agent's spaces -- a decoder head
  # would otherwise be built for it and the RSSM asked to predict it.
  internal = ('log/', 'executed/')
  notlog = lambda k: not k.startswith(internal)
  obs_space = {k: v for k, v in env.obs_space.items() if notlog(k)}
  act_space = {k: v for k, v in env.act_space.items() if k != 'reset'}
  env.close()
  if config.random_agent:
    return embodied.RandomAgent(obs_space, act_space)
  cpdir = elements.Path(config.logdir)
  cpdir = cpdir.parent if config.replicas > 1 else cpdir
  return Agent(obs_space, act_space, elements.Config(
      **config.agent,
      logdir=config.logdir,
      seed=config.seed,
      jax=config.jax,
      batch_size=config.batch_size,
      batch_length=config.batch_length,
      # The code-count memory derives its decay and insertion weight from the
      # replay window rather than hardcoding them, so it needs these two.
      train_ratio=config.run.train_ratio,
      replay_size=config.replay.size,
      replay_context=config.replay_context,
      report_length=config.report_length,
      replica=config.replica,
      replicas=config.replicas,
      # A learning-rate multiplier the learner can set (online_arousal).
      lr_scale_var=bool(config.online_arousal.lr) or bool(
          getattr(config, 'online_wm_ratio', 0)) or bool(
          config.online_freeze_model_at) or bool(config.online_freeze_ac_at),
  ))


def make_logger(config):
  step = elements.Counter()
  logdir = config.logdir
  multiplier = config.env.get(config.task.split('_')[0], {}).get('repeat', 1)
  outputs = []
  outputs.append(elements.logger.TerminalOutput(config.logger.filter, 'Agent'))
  for output in config.logger.outputs:
    if output == 'jsonl':
      outputs.append(elements.logger.JSONLOutput(logdir, 'metrics.jsonl'))
      outputs.append(elements.logger.JSONLOutput(
          logdir, 'scores.jsonl', 'episode/score'))
    elif output == 'tensorboard':
      # torch is in the MacBook venv but not in the Saion dreamerv3 env, and a
      # missing scalar writer is no reason to lose a robot run: skip it the way
      # a missing WandB key is skipped. metrics.jsonl still has everything, and
      # tools/jsonl_to_tensorboard.py backfills the event files.
      try:
        outputs.append(TorchTensorBoardOutput(logdir, config.logger.fps))
      except ImportError as e:
        print(f'TensorBoard output needs torch ({e}), skipping it')
    elif output == 'expa':
      exp = logdir.split('/')[-4]
      run = '/'.join(logdir.split('/')[-3:])
      proj = 'embodied' if logdir.startswith(('/cns/', 'gs://')) else 'debug'
      outputs.append(elements.logger.ExpaOutput(
          exp, run, proj, config.logger.user, config.flat))
    elif output == 'wandb':
      import hashlib, os as _os
      # In online-learning mode (actor + learner in separate processes), both
      # processes call make_logger() → wandb.init().  Sharing the same run_id
      # creates two competing WandB connections: the learner's report metrics
      # and videos end up in a local run-dir that is "shadowed" by the actor's
      # resumed connection, so they never appear on the dashboard.
      #
      # Fix: give each role its own run_id within a shared WandB group so both
      # actor (epstats) and learner (train/report) metrics appear, without
      # conflicts.  Non-online runs use the original single run_id (no group).
      is_online = (
          config.online_learning or
          config.script in ('online_actor', 'online_learner'))
      is_actor = (
          _os.environ.get('DREAMERV3_ACTOR_PROCESS') or
          config.script == 'online_actor')
      name = '/'.join(logdir.split('/')[-3:])
      group_id = hashlib.md5(logdir.encode()).hexdigest()[:8]
      if is_online:
        role = 'actor' if is_actor else 'learner'
        run_id = group_id + f'_{role}'
        run_name = name + f'/{role}'
      else:
        run_id = group_id
        run_name = name
      kwargs = dict(
          mode=config.logger.wandb_mode,
          config=config.flat,
          id=run_id,
          resume='allow',
          # Without dir, wandb caches under the cwd (code/dreamerv3/wandb on
          # /apps, 50G quota); 747 cached runs filled it on 2026-10-15.
          dir=_os.environ.get('WANDB_DIR') or logdir,
      )
      if is_online:
        kwargs['group'] = group_id
        kwargs['job_type'] = 'actor' if is_actor else 'learner'
      if config.logger.wandb_project:
        kwargs['project'] = config.logger.wandb_project
      if config.logger.wandb_entity:
        kwargs['entity'] = config.logger.wandb_entity
      wandb_fps = int(getattr(config.logger, 'wandb_fps', 4))
      report_video_fps = int(getattr(config.logger, 'report_wandb_fps', 5))
      wandb_videos = bool(getattr(config.logger, 'wandb_videos', False))
      try:
        outputs.append(WandBOutputWithFPS(
            run_name, video_fps=wandb_fps, report_video_fps=report_video_fps,
            videos=wandb_videos, **kwargs))
      except Exception as e:
        print(f'WandB init failed, skipping WandB output: {e}')
    elif output == 'scope':
      outputs.append(elements.logger.ScopeOutput(elements.Path(logdir)))
    else:
      raise NotImplementedError(output)
  logger = elements.Logger(step, outputs, multiplier)
  return logger


def make_online_actor_replay(config, folder, mode='train'):
  cap = config.online_actor_replay_size
  if cap:
    config = config.update(replay=config.replay.update(size=cap))
  # The actor's copy only writes experience; tagging (M1) is the learner's.
  return make_replay(config, folder, mode, tag=False)


def make_replay(config, folder, mode='train', tag=True):
  batlen = config.batch_length if mode == 'train' else config.report_length
  consec = config.consec_train if mode == 'train' else config.consec_report
  capacity = config.replay.size if mode == 'train' else config.replay.size / 10
  train_need = config.consec_train * config.batch_length + config.replay_context
  report_need = (
      config.consec_report * config.report_length + config.replay_context)
  # Train and report streams sample the same replay; chunks must cover both.
  length = max(train_need, report_need) if mode == 'train' else (
      consec * batlen + config.replay_context)
  assert config.batch_size * length <= capacity

  if folder == 'replay' and config.online_learning:
    directory = elements.Path(config.logdir) / 'online_shared' / 'experience'
  else:
    directory = elements.Path(config.logdir) / folder
  if config.replicas > 1:
    directory /= f'{config.replica:05}'
  kwargs = dict(
      length=length, capacity=int(capacity), online=config.replay.online,
      chunksize=config.replay.chunksize, directory=directory,
      is_beta=float(getattr(config.agent, 'replay_is_beta', 0.0)))
  if folder == 'replay' and config.online_learning:
    kwargs['save_wait'] = True
    if mode == 'train' and config.replay.get('holdout', 0.0):
      kwargs['holdout'] = config.replay.holdout
      kwargs['holdout_age'] = int(config.replay.get('holdout_age', 7800))
  tagcfg = dict(config.replay.get('tag', None) or {})
  if tag and mode == 'train' and float(tagcfg.get('share', 0.0) or 0.0):
    kwargs['tag'] = tagcfg

  if config.replay.fracs.uniform < 1 and mode == 'train':
    assert config.jax.compute_dtype in ('bfloat16', 'float32'), (
        'Gradient scaling for low-precision training can produce invalid loss '
        'outputs that are incompatible with prioritized replay.')
    recency = 1.0 / np.arange(1, capacity + 1) ** config.replay.recexp
    selectors = embodied.replay.selectors
    kwargs['selector'] = selectors.Mixture(dict(
        uniform=selectors.Uniform(),
        priority=selectors.Prioritized(**config.replay.prio),
        recency=selectors.Recency(recency),
    ), config.replay.fracs)

  return embodied.replay.Replay(**kwargs)


def make_env(config, index, **overrides):
  suite, task = config.task.split('_', 1)
  if suite == 'memmaze':
    from embodied.envs import from_gym
    import memory_maze  # noqa
  ctor = {
      'dummy': 'embodied.envs.dummy:Dummy',
      'gym': 'embodied.envs.from_gym:FromGym',
      'dm': 'embodied.envs.from_dmenv:FromDM',
      'crafter': 'embodied.envs.crafter:Crafter',
      'dmc': 'embodied.envs.dmc:DMC',
      'atari': 'embodied.envs.atari:Atari',
      'atari100k': 'embodied.envs.atari:Atari',
      'dmlab': 'embodied.envs.dmlab:DMLab',
      'minecraft': 'embodied.envs.minecraft:Minecraft',
      'loconav': 'embodied.envs.loconav:LocoNav',
      'pinpad': 'embodied.envs.pinpad:PinPad',
      'stovol': 'embodied.envs.stovol:StoVol',
      'spr': 'embodied.envs.spr_life:SPRLife',
      'arena': 'embodied.envs.arena:Arena',
      'robot': 'embodied.envs.robot:SmartphoneRobot',
      'langroom': 'embodied.envs.langroom:LangRoom',
      'procgen': 'embodied.envs.procgen:ProcGen',
      'bsuite': 'embodied.envs.bsuite:BSuite',
      'memmaze': lambda task, **kw: from_gym.FromGym(
          f'MemoryMaze-{task}-v0', **kw),
  }[suite]
  if isinstance(ctor, str):
    module, cls = ctor.split(':')
    module = importlib.import_module(module)
    ctor = getattr(module, cls)
  kwargs = config.env.get(suite, {})
  kwargs.update(overrides)
  if suite == 'arena':
    # Slots of one world share a seed; the slot is index % robots.
    kwargs.pop('use_seed', None)
    kwargs['seed'] = int(config.seed)
    kwargs['index'] = index
  if kwargs.pop('use_seed', False):
    kwargs['seed'] = hash((config.seed, index)) % (2 ** 32 - 1)
  if kwargs.pop('use_logdir', False):
    kwargs['logdir'] = elements.Path(config.logdir) / f'env{index}'
  if suite == 'robot' and config.agent.use_hrl and (
      kwargs.get('onboard') or kwargs.get('sim_phone')):
    # The phone's numpy policy runs the HRL acting path (manager, goal
    # decoder, reach test, worker) for the arms deploy/export.py supports;
    # for any other HRL agent act from here over the pipelined link instead.
    from dreamerv3.deploy import export as exportlib
    why = exportlib.hrl_unsupported(config)
    if why and kwargs.get('sim_phone'):
      raise ValueError(f'env.robot.sim_phone: the numpy policy cannot run '
                       f'this HRL agent ({why})')
    if why:
      print(f'[robot] the onboard numpy policy cannot run this HRL agent '
            f'({why}); HRL acts from the trainer (env.robot.onboard False)')
      kwargs['onboard'] = False
  if suite == 'robot' and (kwargs.get('onboard') or kwargs.get('sim_phone')):
    # The env pushes policy weights to the phone, so it has to be able to build
    # the on-device .npz -- which needs the agent config, not just env.robot.
    # Passed as a whole rather than picked apart so the manifest stays a single
    # source of truth in dreamerv3/deploy/export.py.
    kwargs['config'] = config
    kwargs['policy_dir'] = elements.Path(config.logdir) / 'online_shared'
  if suite == 'robot':
    # Pausing the robot or the training from the phone's dashboard; the
    # online learner reads the same file (embodied/run/online.py).
    kwargs['pause_file'] = (
        elements.Path(config.logdir) / 'online_shared' / 'pause.json')
  # Other suites apply action repeat inside their own constructor; the robot
  # cannot, because the phone owns the control clock and must keep sensing at
  # full rate while the agent decides less often.
  repeat = kwargs.pop('repeat', 1) if suite in ('robot', 'spr') else 1
  if suite == 'robot':
    kwargs.pop('horizon_s', None)  # agent-side, see robot_timing
    # env.robot.sim: the same task against a simulated body (robot_sim.py).
    sim = {k: kwargs.pop(k) for k in list(kwargs) if k.startswith('sim')}
    # env.robot.life: a life in an arena (robot_life.py, AFFECT_PLAN.md).
    life = {k: kwargs.pop(k) for k in list(kwargs) if k.startswith('life')}
    model = sim.pop('sim_model', 'pendulum')  # runs from before MuJoCo
    if sim.pop('sim', False):
      if model == 'mujoco' and life.pop('life', False):
        from embodied.envs import robot_life
        ctor = bind(robot_life.RobotLife, **sim, **life)
      elif model == 'mujoco':
        from embodied.envs import robot_mujoco
        ctor = bind(robot_mujoco.RobotMujoco, **sim)
      else:
        assert model == 'pendulum', model
        from embodied.envs import robot_sim
        ctor = bind(robot_sim.RobotSim, **sim)
  env = ctor(task, **kwargs)
  if repeat > 1:
    env = embodied.wrappers.ActionRepeat(env, repeat)
  return wrap_env(env, config)


def robot_timing(config):
  """Derive the robot's step-counted settings from env.robot.hz.

  The control rate is one number, env.robot.hz. The return horizon is given in
  seconds (env.robot.horizon_s; 0 keeps agent.horizon as set) and the
  episode too (env.robot.episode_s, applied in the env), so neither needs
  changing with the rate. The simulated robot is paced to the same rate.
  """
  if not config.task.startswith('robot_') or 'hz' not in config.env.robot:
    return config
  robot = config.env.robot
  update = {}
  if robot.horizon_s:
    update['agent.horizon'] = int(round(robot.hz * robot.horizon_s))
  if robot.sim:
    update['env.realtime_hz'] = float(robot.hz)
  return config.update(update) if update else config


def wrap_env(env, config):
  for name, space in env.act_space.items():
    if not space.discrete:
      env = embodied.wrappers.NormalizeAction(env, name)
  env = embodied.wrappers.UnifyDtypes(env)
  env = embodied.wrappers.CheckSpaces(env)
  for name, space in env.act_space.items():
    if not space.discrete:
      env = embodied.wrappers.ClipAction(env, name)
  if config.agent.neuromod.enable:
    from embodied.core.neuromod import NeuromodObs
    env = NeuromodObs(env, config.agent.neuromod.temp0,
                      config.agent.neuromod.ach0)
  if config.env.get('action_delay', 0):
    env = embodied.wrappers.ActionDelay(env, config.env.action_delay)
  if config.env.get('realtime_hz', 0):
    env = embodied.wrappers.RealTime(env, config.env.realtime_hz)
  return env


def make_stream(config, replay, mode):
  train_need = config.consec_train * config.batch_length + config.replay_context
  report_need = (
      config.consec_report * config.report_length + config.replay_context)
  fn = bind(replay.sample, config.batch_size, mode)
  if mode == 'train' and (config.cmd_relabel or config.cmd_mirror):
    from embodied.envs.robot_relabel import CommandRelabel
    relabel = CommandRelabel(
        config.env.robot, config.cmd_relabel, config.cmd_mirror, config.seed)
    sample = fn
    fn = lambda: relabel(sample())
  stream = embodied.streams.Stateless(fn)
  stream = embodied.streams.Consec(
      stream,
      length=config.batch_length if mode == 'train' else config.report_length,
      consec=config.consec_train if mode == 'train' else config.consec_report,
      prefix=config.replay_context,
      # Longer stored sequences (for report) forbid strict==True on train slices.
      strict=(mode == 'train' and report_need <= train_need),
      contiguous=True)

  return stream


if __name__ == '__main__':
  main()
