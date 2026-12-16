"""Stage 1 unit tests for the macro codec. Run: python -m pytest dreamerv3/paper1."""

import numpy as np

from dreamerv3.paper1 import macro


def test_bins_exact_up_to_M_and_cover():
  for M in (4, 8, 16):
    e = macro.bin_edges(M, 256)
    widths = np.diff(e)
    assert (widths[e[:-1] <= M] == 1).all()
    assert (widths[e[:-1] > M] >= 2).all() or M >= 256
    for L in range(1, 257):
      k, lo, hi = macro.bin_of(L, M, 256)
      assert lo <= L <= hi
    # Relative width beyond M is about 1/M.
    big = e[:-1] > 2 * M
    rel = widths[big] / e[:-1][big]
    assert rel.max() <= 2.0 / M + 1e-9


def test_exact_round_trip_discrete():
  rng = np.random.default_rng(0)
  for M in (4, 8):
    for D in range(1, M + 1):
      for n in (4, 5, 17):
        idx = rng.integers(0, n, D)
        C = macro.encode(macro.one_hot(idx, n), M)
        s = macro.decode(C, D)
        assert np.allclose(s, macro.one_hot(idx, n), atol=1e-9)
        smp = macro.sample(C, D, rng, discrete=True, kappa=30.0)
        assert len(smp) == D and (smp == idx).all()


def test_exact_round_trip_continuous():
  rng = np.random.default_rng(1)
  for D in range(1, 9):
    a = rng.uniform(-1, 1, (D, 8))
    C = macro.encode(a, 8)
    assert np.allclose(macro.decode(C, D), a, atol=1e-9)


def test_held_action_any_length():
  for D in (1, 7, 30, 128):
    C = macro.encode(macro.one_hot(np.full(D, 3), 5), 8)
    assert np.allclose(C[1:], 0, atol=1e-9) and np.allclose(C[0], np.eye(5)[3])
    rng = np.random.default_rng(2)
    smp = macro.sample(C, D, rng, discrete=True)
    assert (smp == 3).all()


def test_coefficient_range():
  # One-hot inputs give |C_0| <= 1 and |C_m| <= 2: scaling to [-1, 1] is fixed.
  rng = np.random.default_rng(3)
  for _ in range(200):
    D = int(rng.integers(1, 129))
    C = macro.encode(macro.one_hot(rng.integers(0, 5, D), 5), 8)
    assert np.abs(C[0]).max() <= 1 + 1e-9 and np.abs(C).max() <= 2 + 1e-9
