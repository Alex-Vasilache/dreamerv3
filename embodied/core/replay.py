import threading
import time
import zlib
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial as bind

import elements
import numpy as np

from . import chunk as chunklib
from . import limiters
from . import selectors


class Replay:

  def __init__(
      self, length, capacity=None, directory=None, chunksize=1024,
      online=False, selector=None, save_wait=False, name='unnamed', seed=0,
      holdout=0.0, holdout_age=0, tag=None, is_beta=0.0):

    self.length = length
    self.capacity = capacity
    self.chunksize = chunksize
    self.name = name

    self.sampler = selector if selector is not None else selectors.Uniform(seed)  # Mixture has __len__ (empty = falsy)
    # Importance-sampling correction for non-uniform sampling (Schaul et al.
    # 2016): each batch carries ``replay_weight`` = (1 / (N P(i)))^beta per
    # sequence, divided by the batch max. beta 0 = no key added.
    self.is_beta = float(is_beta)

    self.chunks = {}
    self.refs = {}
    self.refs_lock = threading.RLock()

    self.items = {}
    self.fifo = deque()
    self.itemid = 0

    self.current = {}
    self.streams = defaultdict(deque)
    self.rwlock = elements.RWLock()

    self.online = online
    if online:
      self.lengths = defaultdict(int)
      self.queue = deque()

    if directory:
      self.directory = elements.Path(directory)
      self.directory.mkdir()
      self.workers = ThreadPoolExecutor(16, 'replay_saver')
      self.saved = set()
    else:
      self.directory = None
    self.save_wait = save_wait

    # Held-out recent experience (learning-progress probe, 2026-11-10): items
    # whose chunk hashes into the `holdout` fraction are kept out of the
    # sampler until they are `holdout_age` items old, then released for
    # training. Whole chunks are held out so that held-out and training
    # sequences barely overlap. sample_heldout() draws from the held items.
    self.holdout = float(holdout or 0.0)
    self.holdout_age = int(holdout_age or 0)
    self.held = deque()
    self.held_set = set()
    self.held_lock = threading.Lock()
    self.held_rng = np.random.default_rng(seed + 1)

    # Retroactive pain tagging (docs/robot/LIT_EMOTION_LEARNING.md M1):
    # `tag` = dict(share, window, cost, drop). An item (one training
    # sequence) is tagged when it holds a step t, itself out of contact
    # (cost_t < cost), followed within `window` steps in the same episode by
    # an event: cost_k >= cost (pain), or, with drop > 0, a one-step reward
    # drop r_{k-1} - r_k >= drop. A `share` of the training samples is drawn
    # uniformly from tagged items, the rest from the normal selector, and
    # tagged items are never evicted (they stay outside the capacity count).
    tag = dict(tag or {})
    self.tag_share = float(tag.get('share', 0.0) or 0.0)
    if self.tag_share:
      self.tag_window = int(tag.get('window', 65))
      self.tag_cost = float(tag.get('cost', 0.05))
      self.tag_drop = float(tag.get('drop', 0.0) or 0.0)
      self.tag_sampler = selectors.Uniform(seed + 2)
      self.tag_rng = np.random.default_rng(seed + 3)
      self.tagged = set()
      self.protected = set()

    self.metrics = {'samples': 0, 'inserts': 0, 'updates': 0}
    self._loaded_items = {}

  def __len__(self):
    return len(self.items)

  def stats(self):
    ratio = lambda x, y: x / y if y else np.nan
    m = self.metrics
    chunk_nbytes = sum(x.nbytes for x in list(self.chunks.values()))
    stats = {
        'items': len(self.items),
        'chunks': len(self.chunks),
        'streams': len(self.streams),
        'ram_gb': chunk_nbytes / (1024 ** 3),
        'inserts': m['inserts'],
        'samples': m['samples'],
        'updates': m['updates'],
        'replay_ratio': ratio(self.length * m['samples'], m['inserts']),
    }
    if self.tag_share:
      stats['tagged'] = len(self.tagged)
      stats['tagged_frac'] = ratio(len(self.tagged), len(self.items))
      stats['tag_protected'] = len(self.protected)
    for key in self.metrics:
      self.metrics[key] = 0
    return stats

  @elements.timer.section('replay_add')
  def add(self, step, worker=0):
    step = {k: v for k, v in step.items() if not k.startswith('log/')}
    with self.rwlock.reading:
      step = {k: np.asarray(v) for k, v in step.items()}

      if worker not in self.current:
        chunk = chunklib.Chunk(self.chunksize)
        with self.refs_lock:
          self.refs[chunk.uuid] = 1
        self.chunks[chunk.uuid] = chunk
        self.current[worker] = (chunk.uuid, 0)

      chunkid, index = self.current[worker]
      step['stepid'] = np.frombuffer(
          bytes(chunkid) + index.to_bytes(4, 'big'), np.uint8)
      stream = self.streams[worker]
      chunk = self.chunks[chunkid]
      assert chunk.length == index, (chunk.length, index)
      chunk.append(step)
      assert chunk.length == index + 1, (chunk.length, index + 1)
      stream.append((chunkid, index))
      with self.refs_lock:
        self.refs[chunkid] += 1

      index += 1
      if index < chunk.size:
        self.current[worker] = (chunkid, index)
      else:
        self._complete(chunk, worker)
      assert len(self.streams) == len(self.current)

      if len(stream) >= self.length:
        # Increment is not thread safe thus inaccurate but faster than locking.
        self.metrics['inserts'] += 1
        chunkid, index = stream.popleft()
        self._insert(chunkid, index)

        if self.online and self.lengths[worker] % self.length == 0:
          self.queue.append((chunkid, index))

      if self.online:
        self.lengths[worker] += 1

  @elements.timer.section('replay_sample')
  def sample(self, batch, mode='train'):
    message = f'Replay buffer {self.name} is empty'
    limiters.wait(lambda: len(self.sampler), message)
    seqs, is_online, weights = zip(*[self._sample(mode) for _ in range(batch)])
    data = self._assemble_batch(seqs, 0, self.length)
    data = self._annotate_batch(data, is_online, True)
    if self.is_beta > 0:
      w = np.asarray(weights, np.float64)
      w = w / w.max()
      data['replay_weight'] = np.repeat(
          w[:, None], data['is_first'].shape[1], 1).astype(np.float32)
    return data

  def _weight(self, prob):
    if not self.is_beta or not np.isfinite(prob) or prob <= 0:
      return 1.0
    return (1.0 / (len(self.sampler) * prob)) ** self.is_beta

  @elements.timer.section('replay_update')
  def update(self, data):
    stepid = data.pop('stepid')
    priority = data.pop('priority', None)
    assert stepid.ndim == 3, stepid.shape
    self.metrics['updates'] += int(np.prod(stepid.shape[:-1]))
    if priority is not None:
      assert priority.ndim == 2, priority.shape
      self.sampler.prioritize(
          stepid.reshape((-1, stepid.shape[-1])),
          priority.flatten())
    if data:
      for i, stepid in enumerate(stepid):
        stepid = stepid[0].tobytes()
        chunkid = elements.UUID(stepid[:-4])
        index = int.from_bytes(stepid[-4:], 'big')
        values = {k: v[i] for k, v in data.items()}
        try:
          self._setseq(chunkid, index, values)
        except KeyError:
          pass

  def _sample(self, mode):
    assert mode in ('train', 'report', 'eval'), mode
    if mode == 'train':
      # Increment is not thread safe thus inaccurate but faster than locking.
      self.metrics['samples'] += 1
    while True:
      try:
        if self.online and self.queue and mode == 'train':
          chunkid, index = self.queue.popleft()
          is_online = True
          weight = 1.0   # fresh data, seen once in order
        elif (self.tag_share and mode == 'train' and len(self.tag_sampler)
              and self.tag_rng.random() < self.tag_share):
          itemid = self.tag_sampler()
          chunkid, index = self.items[itemid]
          is_online = False
          weight = 1.0   # tagged-pain share: not corrected
        else:
          with elements.timer.section('sample'):
            if self.is_beta > 0 and hasattr(self.sampler, 'sample_with_prob'):
              itemid, prob = self.sampler.sample_with_prob()
              weight = self._weight(prob)
            else:
              itemid = self.sampler()
              weight = 1.0
          chunkid, index = self.items[itemid]
          is_online = False
        seq = self._getseq(chunkid, index, concat=False)
        return seq, is_online, weight
      except KeyError:
        continue

  def _insert(self, chunkid, index):
    protected = len(self.protected) if self.tag_share else 0
    while self.capacity and len(self.items) - protected >= self.capacity:
      if not self._remove():
        break
      protected = len(self.protected) if self.tag_share else 0
    itemid = self.itemid
    self.itemid += 1
    self.items[itemid] = (chunkid, index)
    self.fifo.append(itemid)
    if self.holdout and self._is_held(chunkid):
      with self.held_lock:
        self.held.append(itemid)
        self.held_set.add(itemid)
    else:
      stepids = self._getseq(chunkid, index, ['stepid'])['stepid']
      self.sampler[itemid] = stepids
      self._tag(itemid, chunkid, index, stepids)
    if self.holdout:
      self._release_held()

  def _tag(self, itemid, chunkid, index, stepids):
    if not self.tag_share:
      return
    keys = [k for k in ('cost', 'reward', 'is_first')
            if k in self.chunks[chunkid].data]
    if 'cost' not in keys and not self.tag_drop:
      return
    seq = self._getseq(chunkid, index, keys)
    if pain_tag(seq.get('cost'), seq.get('reward'), seq.get('is_first'),
                self.tag_window, self.tag_cost, self.tag_drop):
      self.tagged.add(itemid)
      self.tag_sampler[itemid] = stepids

  def _is_held(self, chunkid):
    h = zlib.crc32(bytes(chunkid)) / 2 ** 32
    return h < self.holdout

  def _release_held(self):
    while True:
      with self.held_lock:
        if not self.held or self.held[0] > self.itemid - 1 - self.holdout_age:
          return
        itemid = self.held.popleft()
        if itemid not in self.held_set:
          continue
        self.held_set.discard(itemid)
      if itemid in self.items:
        chunkid, index = self.items[itemid]
        try:
          stepids = self._getseq(chunkid, index, ['stepid'])['stepid']
        except KeyError:
          continue
        self.sampler[itemid] = stepids
        self._tag(itemid, chunkid, index, stepids)

  def num_heldout(self):
    return len(self.held_set)

  def sample_heldout(self, batch, mode='report'):
    """A batch of sequences from the held-out recent items (never trained on)."""
    limiters.wait(lambda: len(self.held_set) > 0, 'No held-out items yet')
    seqs = []
    while len(seqs) < batch:
      with self.held_lock:
        ids = list(self.held_set)
      if not ids:
        time.sleep(0.05)
        continue
      itemid = ids[self.held_rng.integers(0, len(ids))]
      try:
        chunkid, index = self.items[itemid]
        seqs.append(self._getseq(chunkid, index, concat=False))
      except KeyError:
        continue
    data = self._assemble_batch(seqs, 0, self.length)
    return self._annotate_batch(data, [False] * batch, True)

  def _remove(self):
    if not self.fifo:
      return False
    itemid = self.fifo.popleft()
    if self.tag_share and itemid in self.tagged:
      # Tagged items are kept: out of the FIFO and the capacity count, still
      # in both samplers, their chunk references held.
      self.protected.add(itemid)
      return True
    held = False
    if self.holdout:
      with self.held_lock:
        held = itemid in self.held_set
        self.held_set.discard(itemid)
    if not held:
      try:
        del self.sampler[itemid]
      except KeyError:
        if not self.holdout:
          raise
    chunkid, index = self.items.pop(itemid)
    with self.refs_lock:
      if chunkid not in self.refs:
        # The chunk this item lived in has already been dropped. `load()`
        # walks a snapshot of self.chunks and calls _insert() as it goes, and
        # _insert() evicts when at capacity, so a load that fills the buffer
        # can retire a chunk while items pointing into it are still queued.
        # Discarding the item is what _sample() already does on exactly this
        # condition; raising here instead killed the robot learner 1.5h into
        # the 2026-09-07 session and cost 75 minutes of robot time.
        return True
      self.refs[chunkid] -= 1
      if self.refs[chunkid] < 1:
        del self.refs[chunkid]
        chunk = self.chunks.pop(chunkid, None)
        if chunk is not None and chunk.succ in self.refs:
          self.refs[chunk.succ] -= 1
    return True

  def _getseq(self, chunkid, index, keys=None, concat=True):
    chunk = self.chunks[chunkid]
    available = chunk.length - index
    if available >= self.length:
      with elements.timer.section('get_slice'):
        seq = chunk.slice(index, self.length)
        if not concat:
          seq = {k: [v] for k, v in seq.items()}
        return seq
    else:
      with elements.timer.section('get_compose'):
        parts = [chunk.slice(index, available)]
        remaining = self.length - available
        while remaining > 0:
          chunk = self.chunks[chunk.succ]
          used = min(remaining, chunk.length)
          parts.append(chunk.slice(0, used))
          remaining -= used
        seq = {k: [p[k] for p in parts] for k in keys or parts[0].keys()}
        if concat:
          seq = {k: np.concatenate(v, 0) for k, v in seq.items()}
        return seq

  def _setseq(self, chunkid, index, values):
    length = len(next(iter(values.values())))
    chunk = self.chunks[chunkid]
    available = chunk.length - index
    if available >= length:
      with elements.timer.section('set_slice'):
        return chunk.update(index, length, values)
    else:
      with elements.timer.section('set_compose'):
        part = {k: v[:available] for k, v in values.items()}
        values = {k: v[available:] for k, v in values.items()}
        chunk.update(index, available, part)
        remaining = length - available
        while remaining > 0:
          chunk = self.chunks[chunk.succ]
          used = min(remaining, chunk.length)
          part = {k: v[:used] for k, v in values.items()}
          values = {k: v[used:] for k, v in values.items()}
          chunk.update(0, used, part)
          remaining -= used

  # def dataset(self, batch, length=None, consec=None, prefix=0, report=False):
  #   length = length or self.length
  #   consec = consec or (self.length - prefix) // length
  #   assert consec <= (self.length - prefix) // length, (
  #       self.length, length, consec, prefix)
  #   limiters.wait(lambda: len(self.sampler), 'Replay buffer is empty')
  #   # For performance, each batch should be consecutive in memory, rather than
  #   # a non-consecutive view into a longer batch. For example, this allows
  #   # near-instant serialization when sending over the network.
  #   while True:
  #     seqs, is_online = zip(*[self._sample(report) for _ in range(batch)])
  #     for i in range(consec):
  #       offset = i * length
  #       data = self._assemble_batch(seqs, offset, offset + length + prefix)
  #       data = self._annotate_batch(data, is_online, is_first=(i == 0))
  #       data['consec'] = np.full(data['is_first'].shape, i, np.int32)
  #       yield data

  @elements.timer.section('assemble_batch')
  def _assemble_batch(self, seqs, start, stop):
    shape = (len(seqs), stop - start)
    data = {
        key: np.empty((*shape, *parts[0].shape[1:]), parts[0].dtype)
        for key, parts in seqs[0].items()}
    for n, seq in enumerate(seqs):
      st, dt = 0, 0  # Source and destination time index.
      for p in range(len(seq['stepid'])):
        partlen = len(seq['stepid'][p])
        if start < st + partlen:
          part_start = max(0, start - st)
          part_stop = min(stop - st, partlen)
          num = part_stop - part_start
          for k in data.keys():
            data[k][n, dt: dt + num] = seq[k][p][part_start: part_stop]
          dt += num
        st += partlen
        if st >= stop:
          break
    return data

  @elements.timer.section('annotate_batch')
  def _annotate_batch(self, data, is_online, is_first):
    data = data.copy()
    # if self.online:
    #   broadcasted = [[x] for x in is_online]
    #   data['is_online'] = np.full(data['is_first'].shape, broadcasted, bool)
    if 'is_first' in data:
      if is_first:
        data['is_first'] = data['is_first'].copy()
        data['is_first'][:, 0] = True
      if 'is_last' in data:
        # Make sure that abandoned episodes have is_last set.
        next_is_first = np.roll(data['is_first'], shift=-1, axis=1)
        next_is_first[:, -1] = False
        data['is_last'] = data['is_last'] | next_is_first
    return data

  @elements.timer.section('replay_save')
  def save(self):
    if self.directory:
      with self.rwlock.writing:
        for worker, (chunkid, _) in self.current.items():
          chunk = self.chunks[chunkid]
          if chunk.length > 0:
            self._complete(chunk, worker)
        promises = []
        for chunk in self.chunks.values():
          if chunk.length > 0 and chunk.uuid not in self.saved:
            self.saved.add(chunk.uuid)
            promises.append(self.workers.submit(chunk.save, self.directory))
        if self.save_wait:
          [promise.result() for promise in promises]
    return None

  @elements.timer.section('replay_load')
  def load(self, data=None, directory=None, amount=None):

    directory = directory or self.directory
    amount = amount or self.capacity or np.inf
    if not directory:
      return
    revsorted = lambda x: list(reversed(sorted(list(x))))
    directory = elements.Path(directory)
    names_loaded = revsorted(x.filename for x in list(self.chunks.values()))
    names_ondisk = revsorted(x.name for x in directory.glob('*.npz'))
    names_ondisk = [x for x in names_ondisk if x not in names_loaded]
    if not names_ondisk:
      return

    numitems = self._numitems(names_loaded + names_ondisk)
    uuids = [elements.UUID(x.split('-')[1]) for x in names_ondisk]
    total = 0
    numchunks = 0
    for uuid in uuids:
      numchunks += 1
      total += numitems[uuid]
      if total >= amount:
        break

    load = bind(chunklib.Chunk.load, error='none')
    filenames = [directory / x for x in names_ondisk[:numchunks]]

    with ThreadPoolExecutor(16, 'replay_loader') as pool:
      chunks = [x for x in pool.map(load, filenames) if x]

    with self.rwlock.writing:
      self.saved.update([chunk.uuid for chunk in chunks])
      with self.refs_lock:
        for chunk in chunks:
          self.chunks[chunk.uuid] = chunk
          self.refs.setdefault(chunk.uuid, 0)
        # Insert counts must include successor chunks already resident in RAM.
        numitems = self._numitems(list(self.chunks.values()))
        for chunk in reversed(list(self.chunks.values())):
          target = numitems[chunk.uuid]
          prev = self._loaded_items.get(chunk.uuid, 0)
          delta = max(0, target - prev)
          if delta:
            self.refs[chunk.uuid] += delta
            if chunk.succ in self.refs and prev == 0:
              self.refs[chunk.succ] += 1
            for index in range(prev, target):
              self._insert(chunk.uuid, index)
          self._loaded_items[chunk.uuid] = target

  @elements.timer.section('complete_chunk')
  def _complete(self, chunk, worker):
    succ = chunklib.Chunk(self.chunksize)
    with self.refs_lock:
      self.refs[chunk.uuid] -= 1
      self.refs[succ.uuid] = 2
    self.chunks[succ.uuid] = succ
    self.current[worker] = (succ.uuid, 0)
    chunk.succ = succ.uuid
    return succ

  def _numitems(self, chunks):
    chunks = [x.filename if hasattr(x, 'filename') else x for x in chunks]
    if not chunks:
      return 0
    chunks = list(reversed(sorted([elements.Path(x).stem for x in chunks])))
    times, uuids, succs, lengths = zip(*[x.split('-') for x in chunks])
    uuids = [elements.UUID(x) for x in uuids]
    succs = [elements.UUID(x) for x in succs]
    lengths = {k: int(v) for k, v in zip(uuids, lengths)}
    future = {}
    for uuid, succ in zip(uuids, succs):
      future[uuid] = lengths[uuid] + future.get(succ, 0)
    numitems = {}
    for uuid, succ in zip(uuids, succs):
      numitems[uuid] = lengths[uuid] + 1 - self.length + future.get(succ, 0)
    numitems = {k: np.clip(v, 0, lengths[k]) for k, v in numitems.items()}
    return numitems

  def _notempty(self, reason=False):
    if reason:
      return (True, 'ok') if len(self.sampler) else (False, 'empty buffer')
    else:
      return bool(len(self.sampler))


def pain_tag(cost, reward=None, is_first=None, window=65, thresh=0.05,
             drop=0.0):
  """M1's tag for one sequence (see Replay `tag`): True when some step t with
  cost_t < thresh is followed, at t + 1 .. t + window and with no episode start
  in (t, k], by an event k: cost_k >= thresh, or (drop > 0) a reward drop
  reward_{k-1} - reward_k >= drop. cost/reward/is_first: arrays of shape (T,)."""
  ref = cost if cost is not None else reward
  T = len(ref)
  event = np.zeros(T, bool)
  calm = np.ones(T, bool)
  if cost is not None:
    cost = np.asarray(cost, np.float32).reshape(T)
    event |= cost >= thresh
    calm = cost < thresh
  if drop and reward is not None:
    reward = np.asarray(reward, np.float32).reshape(T)
    event[1:] |= (reward[:-1] - reward[1:]) >= drop
  seg = (np.cumsum(np.asarray(is_first, bool).reshape(T))
         if is_first is not None else np.zeros(T, int))
  for k in np.flatnonzero(event):
    lo = max(0, k - int(window))
    if k > lo and np.any(calm[lo:k] & (seg[lo:k] == seg[k])):
      return True
  return False
