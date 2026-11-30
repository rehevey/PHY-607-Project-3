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
    B5_NSEEDS  run seeds 0..NSEEDS-1            [SEEDS from conftest]
    B5_TOL     allowed |T_cross - T_c|          [0.1]
    B5_PLOT    directory to save U4(T) plots    [unset = pytest tmp_path]

Example:
    B5_NSEEDS=5 B5_TMIN=1.8 B5_TMAX=3.0 pytest test_binder.py -v -s
"""

import math
import os
from pathlib import Path

import numpy as np
import pytest

from conftest import SEEDS, load_ising

ising = load_ising()
TC = 2.0 / math.log(1.0 + math.sqrt(2.0))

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


def binder_point(n, T, rng):
    """U4 at one (N, T) from N_CHAINS independent chains.

    Returns (U4 from pooled moments, standard error from chain-to-chain spread).
    Half the chains start all-up, half random, so a chain that has not
    equilibrated shows up as a large standard error.
    """
    m2s, m4s, U_chain = [], [], []
    for c in range(N_CHAINS):
        if c % 2 == 0:
            s = np.ones((n, n), np.int8)
        else:
            s = rng.choice([-1, 1], size=(n, n)).astype(np.int8)
        for _ in range(N_BURN):
            ising.metropolis_sweep(s, 1.0, float(T), rng)
        M = np.empty(N_MEAS)
        for k in range(N_MEAS):
            ising.metropolis_sweep(s, 1.0, float(T), rng)
            M[k] = s.mean()
        m2, m4 = np.mean(M**2), np.mean(M**4)
        m2s.append(m2)
        m4s.append(m4)
        U_chain.append(1.0 - m4 / (3.0 * m2**2))
    m2, m4 = np.mean(m2s), np.mean(m4s)
    U = 1.0 - m4 / (3.0 * m2**2)
    se = np.std(U_chain, ddof=1) / math.sqrt(N_CHAINS)
    return float(U), float(se)


def crossing(Ts, d, sd, z=2.0):
    """Temperature where d = U_large - U_small changes sign from + to -.

    Noise makes d flicker around zero far from T_c (both U4 -> 2/3 at low T,
    both -> 0 at high T), so a naive sign change can be spurious. Instead:
    find the first point where d is significantly negative, take the last
    significantly positive point before it, and fit a weighted straight line
    to d between them. Returns None if no such bracket exists.
    """
    pos = np.where(d > z * sd)[0]
    neg = np.where(d < -z * sd)[0]
    if pos.size == 0:
        return None
    neg = neg[neg > pos[0]]
    if neg.size == 0:
        return None
    hi = neg[0]
    lo = pos[pos < hi][-1]
    x, y, w = Ts[lo : hi + 1], d[lo : hi + 1], 1.0 / np.maximum(sd[lo : hi + 1], 1e-12)
    slope, icept = np.polyfit(x, y, 1, w=w)
    if slope >= 0:
        return None
    return float(-icept / slope)


def save_plot(U, SE, seed, out_dir):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    for n in SIZES:
        ax.errorbar(TS, U[n], yerr=SE[n], marker="o", ms=3, capsize=2, label=f"N={n}")
    ax.axvline(TC, color="k", ls="--", lw=0.8, label="Onsager $T_c$")
    ax.set_xlabel("T")
    ax.set_ylabel("$U_4$")
    ax.legend()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"binder_seed{seed}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


@pytest.mark.slow
@pytest.mark.parametrize("seed", B5_SEEDS)
def test_B5_binder_crossing(seed, tmp_path):
    assert N_CHAINS >= 2, "B5_CHAINS must be >= 2 to estimate error bars"
    rng = np.random.default_rng(1500 + seed)

    U, SE = {}, {}
    for n in SIZES:
        vals = [binder_point(n, T, rng) for T in TS]
        U[n] = np.array([v[0] for v in vals])
        SE[n] = np.array([v[1] for v in vals])

    print(f"\nseed {seed}:  T      " + "  ".join(f"U4(N={n:<2d})      " for n in SIZES))
    for k, T in enumerate(TS):
        row = "  ".join(f"{U[n][k]:.4f}±{SE[n][k]:.4f}" for n in SIZES)
        print(f"         {T:5.3f}  {row}")

    path = save_plot(U, SE, seed, PLOT_DIR or tmp_path)
    if path:
        print(f"plot: {path}")

    # Sanity: U4 falls from the ordered to the disordered side of the scan.
    for n in SIZES:
        assert U[n][0] > U[n][-1], (n, U[n][0], U[n][-1])

    for small, large in zip(SIZES, SIZES[1:]):
        d = U[large] - U[small]
        sd = np.sqrt(SE[large] ** 2 + SE[small] ** 2)
        Tx = crossing(TS, d, sd)
        print(f"crossing N={small} vs N={large}: T = {Tx}  (Onsager {TC:.4f})")
        assert Tx is not None, (
            "no clean crossing; curves too noisy or scan misses T_c. "
            "Raise B5_SWEEPS / B5_CHAINS or widen the scan.",
            small,
            large,
            np.round(d, 4),
            np.round(sd, 4),
        )
        assert abs(Tx - TC) < TOL, (small, large, Tx)
