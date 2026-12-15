"""Source-filter voices for an arena rollout -> stereo WAV (and onto a video).

  python tools/voice_synth.py ROLL.npz OUT.wav [--video IN.mp4 --out_video OUT.mp4]

Each robot's call (amp, f0, contour, tract; embodied/envs/arena.py, voice)
is rendered with a small source-filter model, the textbook account of
mammal calls (Fant 1960; Fitch 2000; Taylor & Reby 2010):
  source  a glottal pulse train at f0 (harmonics falling at -12 dB/octave),
          f0 = 180-720 Hz (a small animal), gliding up or down within each
          syllable by `contour` (valence),
  filter  three formants (F1-F3 of a neutral tube, 700/1220/2600 Hz at the
          reference length) scaled by 1 / tract length: a longer tract
          (higher `tract`, dominance) gives lower, closer formants,
  rhythm  syllables of 0.12-0.30 s (shorter when louder/aroused) with gaps.
If the rollout has no recorded calls, the readout voice is computed from the
feelings (arena.voice_from_pad). Robots are panned by their x position as
the video camera sees the arena.
"""
import argparse, importlib.util, math, os, subprocess, sys, wave
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..'))
SR = 22050
F_REF = np.array([700.0, 1220.0, 2600.0])
BW = np.array([90.0, 110.0, 160.0])


def load_feel(name='feelings'):
  spec = importlib.util.spec_from_file_location(name, os.path.join(here, '..', 'embodied', 'core', name + '.py'))
  m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
  return m


def voice_from_pad(p, a, d, pain=0.0, who=None):
  from embodied.envs.arena import voice_from_pad as vfp
  return vfp(p, a, d, pain, who)


def voice_original(p, a, d, pain=0.0, who=None):
  """The 11-27 readout voice of the first e45174 video (Alex liked it):
  loudness max(A, 0)^1.5, with A from the original feelings (feelings_v1:
  Pearce-Hall arousal). Optional robot identity as in arena.VOICE_ID."""
  v = np.array([np.clip(max(a, 0.0) ** 1.5 + 0.6 * pain, 0, 1), np.clip(0.8 * a - 0.4 * d + 0.5 * pain, -1, 1),
                np.clip(p, -1, 1), np.clip(d, -1, 1)])
  if who is not None:
    from embodied.envs.arena import VOICE_ID
    df, dt = VOICE_ID[int(who) % len(VOICE_ID)]
    v[1] += df; v[3] += dt
  return v


def formant_gain(freq, tract):
  L = 1.0 + 0.3 * tract                      # relative tract length
  F = F_REF / L
  g = np.zeros_like(freq)
  for f, b in zip(F, BW):
    g += 1.0 / np.sqrt(1 + ((freq - f) / (b / 2)) ** 2)
  return g


def synth(calls, hz, seconds, gate=0.12):
  """calls: (T, 4) per control step. Returns mono float32 audio."""
  n = int(seconds * SR)
  out = np.zeros(n, np.float32)
  t_ctrl = np.arange(len(calls)) / hz
  phase, syl_t, syl_on, syl_len = 0.0, 0.0, False, 0.2
  blk = int(0.01 * SR)
  env = 0.0
  for b0 in range(0, n, blk):
    t = b0 / SR
    i = min(len(calls) - 1, int(t * hz))
    amp, f0n, contour, tract = np.nan_to_num(calls[i])
    amp = min(max(amp, 0.0), 1.0); f0n = min(max(f0n, -1.5), 1.5)
    contour = min(max(contour, -1.0), 1.0); tract = min(max(tract, -1.5), 1.5)
    calling = amp > gate
    syl_t += blk / SR
    if syl_on and syl_t > syl_len:
      syl_on, syl_t = False, 0.0
    elif not syl_on and calling and syl_t > 0.06 + 0.1 * (1 - amp):
      syl_on, syl_t = True, 0.0
      syl_len = 0.30 - 0.18 * amp
    target = amp if syl_on else 0.0
    # Glide only within a syllable: syl_t keeps growing during silence, and
    # an unclamped glide sent f0 toward 0 Hz (millions of harmonics, OOM).
    ph = min(1.0, syl_t / max(syl_len, 1e-3))
    f0 = 360.0 * 2 ** f0n * 2 ** (0.4 * contour * (ph - 0.5))
    hs = np.arange(1, int(4000 / f0) + 1)
    ha = (1.0 / hs ** 2) * formant_gain(hs * f0, tract)
    ts = np.arange(blk) / SR
    e = env + (target - env) * np.minimum(1, ts / 0.015)
    x = (ha[:, None] * np.sin(2 * np.pi * hs[:, None] * (phase + f0 * ts[None]))).sum(0)
    out[b0:b0 + blk] = (e * x)[:max(0, min(blk, n - b0))]
    phase = (phase + f0 * blk / SR) % 1.0
    env = e[-1]
  return out


def main():
  p = argparse.ArgumentParser()
  p.add_argument('roll'); p.add_argument('out')
  p.add_argument('--seconds', type=float, default=60.0)
  p.add_argument('--video', default=''); p.add_argument('--out_video', default='')
  p.add_argument('--ffmpeg', default='')
  p.add_argument('--readout', action='store_true',
                 help='ignore recorded calls; voice from the current feelings')
  p.add_argument('--style', default='current', choices=['current', 'original', 'hybrid', 'gated'],
                 help='original: voice of the first video (feelings_v1 + max(A,0)^1.5)')
  p.add_argument('--no_id', action='store_true', help='same voice for both robots')
  p.add_argument('--pan', default='side', choices=['side', 'position'],
                 help='side: robot 1 on the left, robot 2 on the right, matching the '
                      'video panels (Alex 12-02); position: by x in the arena')
  a = p.parse_args()
  d = dict(np.load(a.roll, allow_pickle=True))
  hz = float(d['hz']); T, n = d['x'].shape
  seconds = min(a.seconds, T / hz)
  voice = d.get('voice')
  if a.style == 'gated':
    # Current feelings (arousal from world-model surprise) with the original
    # loudness rule max(A, 0)^1.5: silent at or below usual arousal (Alex 12-02).
    cur = load_feel().series(d, n, hz)
    voice = np.stack([[voice_original(r['P'], r['A'], r['D'], r['face_p'], who=None if a.no_id else k)
                       for r in cur[k]] for k in range(n)], 1)
    print('gated voice: current A, original loudness')
  elif a.style == 'hybrid':
    # Arousal = current A (NA from world-model surprise + 0.3 ACh) plus
    # 0.5 x the Pearce-Hall associability level |delta| (as in feelings_v1;
    # Li et al. 2011 Nat Neurosci: associability tracks amygdala and skin
    # conductance). Readout only; current voice mapping and identities.
    cur = load_feel().series(d, n, hz); old = load_feel('feelings_v1').series(d, n, hz)
    # Loudness as in the original video (Alex 12-02): max(A, 0)^1.5, so a
    # robot is silent at or below its usual arousal and calls only when
    # clearly above it (A > ~0.24 with the synth gate 0.12).
    voice = np.stack([[voice_original(rc['P'], float(np.clip(rc['A'] + 0.5 * ro['A'], -1, 1)), rc['D'], rc['face_p'],
                                      who=None if a.no_id else k) for rc, ro in zip(cur[k], old[k])] for k in range(n)], 1)
    print('hybrid voice: A + 0.5 * Pearce-Hall arousal, original loudness')
  elif a.style == 'original':
    feel = load_feel('feelings_v1'); ser = feel.series(d, n, hz)
    voice = np.stack([[voice_original(r['P'], r['A'], r['D'], r['face_p'], who=None if a.no_id else k) for r in ser[k]] for k in range(n)], 1)
    print('original-style voice (feelings_v1)')
  elif a.readout or voice is None or not np.any(voice[..., 0] > 0):
    feel = load_feel(); ser = feel.series(d, n, hz)
    voice = np.stack([[voice_from_pad(r['P'], r['A'], r['D'], r['face_p'], who=None if a.no_id else k) for r in ser[k]] for k in range(n)], 1)
    print('no recorded calls: readout voice from feelings')
  half = float(d.get('half', 1.0))
  L = np.zeros(int(seconds * SR), np.float32); R = np.zeros_like(L)
  for k in range(n):
    mono = synth(voice[:, k], hz, seconds)
    if a.pan == 'side':
      pan = np.full(len(mono), -0.8 if k == 0 else 0.8)
    else:
      xs = np.interp(np.arange(len(mono)) / SR, np.arange(T) / hz, d['x'][:, k])
      pan = np.clip(xs / half, -1, 1) * 0.8
    L += mono * np.sqrt((1 - pan) / 2); R += mono * np.sqrt((1 + pan) / 2)
  st = np.stack([L, R], 1); st /= max(1e-6, np.abs(st).max()) / 0.8
  with wave.open(a.out, 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((st * 32767).astype(np.int16).tobytes())
  print('wrote', a.out, f'{seconds:.0f} s; calling fraction per robot:', (voice[:int(seconds*hz), :, 0] > 0.12).mean(0).round(2))
  if a.video and a.out_video:
    ff = a.ffmpeg
    if not ff:
      import imageio_ffmpeg; ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, '-y', '-loglevel', 'error', '-i', a.video, '-i', a.out, '-c:v', 'copy',
                    '-c:a', 'aac', '-b:a', '128k', '-shortest', a.out_video], check=True)
    print('wrote', a.out_video)


if __name__ == '__main__':
  main()
