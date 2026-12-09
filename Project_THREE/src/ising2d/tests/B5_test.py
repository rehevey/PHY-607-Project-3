"""Binder-cumulant version of test B5, with configurable sizes, T scan and seeds.

    U4 = 1 - <M^4> / (3 <M^2>^2)

U4 -> 2/3 deep in the ordered phase and -> 0 in the disordered phase. Curves
for different lattice sizes cross at T_c with only small finite-size
corrections, so the crossing is a sharper estimate of T_c than the |M|
crossing used in test_B5.

Everything is configurable through environment variables (defaults in
brackets):

    B5_SIZES   lattice sizes, comma-separated   [8,16,32]
    B5_TMIN    lowest temperature               [2.0]
    B5_TMAX    highest temperature              [2.6]
    B5_TSTEP   temperature spacing              [0.05]
    B5_BURN    burn-in sweeps per chain         [1000]
    B5_SWEEPS  measured sweeps per chain        [4000]
    B5_CHAINS  independent chains per (N, T)    [4]   (must be >= 2)
    B5_NSEEDS  run seeds 0..NSEEDS-1            [SEEDS from _util]
    B5_TOL     allowed |T_cross - T_c|          [0.1]
    B5_PLOT    directory to save U4(T) plots    [unset = pytest tmp_path]

Example of how to run in terminal:
    B5_NSEEDS=5 B5_TMIN=1.8 B5_TMAX=3.0 pytest --pyargs ising2d.tests.B5_test -v -s

The Binder-cumulant code itself lives in :mod:`ising2d.analysis`; the
``ising2d-binder`` command runs the same scan outside pytest.
"""

import os

import numpy as np
import pytest

from ising2d.analysis import TC, binder_crossings, binder_scan, plot_binder

from ._util import SEEDS, load_ising

ising = load_ising()

# Default parameters
SIZES = [int(v) for v in os.environ.get("B5_SIZES", "8,16,32").split(",")]
T_MIN = float(os.environ.get("B5_TMIN", 2.0))
T_MAX = float(os.environ.get("B5_TMAX", 2.6))
T_STEP = float(os.environ.get("B5_TSTEP", 0.05))
N_BURN = int(os.environ.get("B5_BURN", 1000))
N_MEAS = int(os.environ.get("B5_SWEEPS", 4000))
N_CHAINS = int(os.environ.get("B5_CHAINS", 4))
TOL = float(os.environ.get("B5_TOL", 0.1))
_nseeds = os.environ.get("B5_NSEEDS")
B5_SEEDS = list(range(int(_nseeds))) if _nseeds else list(SEEDS)
PLOT_DIR = os.environ.get("B5_PLOT")

TS = np.round(np.arange(T_MIN, T_MAX + T_STEP / 2, T_STEP), 4)


@pytest.mark.slow
@pytest.mark.parametrize("seed", B5_SEEDS)
def test_B5_binder_crossing(seed, tmp_path):
    assert N_CHAINS >= 2, "B5_CHAINS must be >= 2 to estimate error bars"
    rng = np.random.default_rng(1500 + seed)

    U, SE = binder_scan(
        SIZES, TS, rng, n_chains=N_CHAINS, n_burn=N_BURN, n_meas=N_MEAS,
        sweep=ising.metropolis_sweep,
    )

    print(f"\nseed {seed}:  T      " + "  ".join(f"U4(N={n:<2d})      " for n in SIZES))
    for k, T in enumerate(TS):
        row = "  ".join(f"{U[n][k]:.4f}±{SE[n][k]:.4f}" for n in SIZES)
        print(f"         {T:5.3f}  {row}")

    path = plot_binder(SIZES, TS, U, SE, os.path.join(PLOT_DIR or tmp_path,
                                                      f"binder_seed{seed}.png"))
    print(f"plot: {path}")

    # Sanity: U4 falls from the ordered to the disordered side of the scan.
    for n in SIZES:
        assert U[n][0] > U[n][-1], (n, U[n][0], U[n][-1])

    for (small, large), Tx in binder_crossings(SIZES, TS, U, SE).items():
        print(f"crossing N={small} vs N={large}: T = {Tx}  (Onsager {TC:.4f})")
        assert Tx is not None, (
            "no clean crossing; curves too noisy or scan misses T_c. "
            "Raise B5_SWEEPS / B5_CHAINS or widen the scan.",
            small,
            large,
        )
        assert abs(Tx - TC) < TOL, (small, large, Tx)
