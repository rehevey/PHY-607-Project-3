"""Finite-size analysis on top of the Metropolis sampler.

* Chain helpers: over-dispersed starting lattices and a Metropolis chain that
  records energy per site and magnetisation per sweep.
* Binder cumulant ``U4 = 1 - <M^4> / (3 <M^2>^2)``. ``U4 -> 2/3`` deep in the
  ordered phase and ``-> 0`` in the disordered phase; curves for different
  lattice sizes cross at ``T_c`` with only small finite-size corrections.

Every function that runs a chain takes ``sweep`` (default
:func:`ising2d.model.metropolis_sweep`), so another implementation of the
sweep can be analysed with the same code.
"""

import math
from pathlib import Path

import numpy as np

from .model import bond_sum, metropolis_sweep

#: Onsager critical temperature of the infinite 2D lattice (J = k_B = 1).
TC = 2.0 / math.log(1.0 + math.sqrt(2.0))


# ---------------------------------------------------------------------------
# Chain helpers
# ---------------------------------------------------------------------------


def checkerboard(n):
    """Antiferromagnetic ``n x n`` lattice (``+1`` / ``-1`` alternating)."""
    i, j = np.indices((n, n))
    return ((-1) ** (i + j)).astype(np.int8)


def starts(n, rng):
    """Over-dispersed starts: all-up, all-down, random and (even n) checkerboard."""
    out = {
        "up": np.ones((n, n), np.int8),
        "down": -np.ones((n, n), np.int8),
        "random": rng.choice([-1, 1], size=(n, n)).astype(np.int8),
    }
    if n % 2 == 0:
        out["checker"] = checkerboard(n)
    return out


def run_chain(init, J, T, n_sweeps, rng, n_burn=0, sweep=metropolis_sweep):
    """Metropolis chain from ``init``.

    Returns
    -------
    E, M : ndarray, shape (n_sweeps,)
        Energy per site and mean spin after each sweep following ``n_burn``
        burn-in sweeps.
    """
    s = np.asarray(init).astype(np.int8).copy()
    n = s.shape[0]
    for _ in range(n_burn):
        sweep(s, J, T, rng)
    E = np.empty(n_sweeps)
    M = np.empty(n_sweeps)
    for k in range(n_sweeps):
        sweep(s, J, T, rng)
        E[k] = -J * bond_sum(s) / n**2
        M[k] = s.mean()
    return E, M


def run_magnetization(init, T, n_sweeps, rng, n_burn=1000, J=1.0, sweep=metropolis_sweep):
    """Mean spin per sweep of a Metropolis chain (after ``n_burn`` sweeps)."""
    s = np.asarray(init).astype(np.int8).copy()
    for _ in range(n_burn):
        sweep(s, J, T, rng)
    M = np.empty(n_sweeps)
    for k in range(n_sweeps):
        sweep(s, J, T, rng)
        M[k] = s.mean()
    return M


# ---------------------------------------------------------------------------
# Binder cumulant
# ---------------------------------------------------------------------------


def binder_cumulant(M):
    """``U4 = 1 - <M^4> / (3 <M^2>^2)`` of a sample of magnetisations."""
    M = np.asarray(M, dtype=float)
    m2, m4 = np.mean(M**2), np.mean(M**4)
    return float(1.0 - m4 / (3.0 * m2**2))


def binder_point(n, T, rng, n_chains=4, n_burn=1000, n_meas=4000, J=1.0,
                 sweep=metropolis_sweep):
    """U4 at one ``(N, T)`` from ``n_chains`` independent chains.

    Half the chains start all-up, half random, so a chain that has not
    equilibrated shows up as a large standard error.

    Returns
    -------
    U : float
        U4 from the moments pooled over chains.
    se : float
        Standard error from the chain-to-chain spread (needs ``n_chains >= 2``).
    """
    if n_chains < 2:
        raise ValueError("n_chains must be >= 2 to estimate an error bar")
    m2s, m4s, U_chain = [], [], []
    for c in range(n_chains):
        if c % 2 == 0:
            s = np.ones((n, n), np.int8)
        else:
            s = rng.choice([-1, 1], size=(n, n)).astype(np.int8)
        M = run_magnetization(s, float(T), n_meas, rng, n_burn=n_burn, J=J, sweep=sweep)
        m2, m4 = np.mean(M**2), np.mean(M**4)
        m2s.append(m2)
        m4s.append(m4)
        U_chain.append(1.0 - m4 / (3.0 * m2**2))
    m2, m4 = np.mean(m2s), np.mean(m4s)
    U = 1.0 - m4 / (3.0 * m2**2)
    se = np.std(U_chain, ddof=1) / math.sqrt(n_chains)
    return float(U), float(se)


def binder_scan(sizes, Ts, rng, verbose=False, **kwargs):
    """U4 and its standard error for every size in ``sizes`` and T in ``Ts``.

    Extra keyword arguments go to :func:`binder_point`.

    Returns
    -------
    U, SE : dict of int -> ndarray, shape (len(Ts),)
    """
    U, SE = {}, {}
    for n in sizes:
        vals = []
        for T in Ts:
            vals.append(binder_point(n, T, rng, **kwargs))
            if verbose:
                print(f"  N={n:<3d} T={T:5.3f}  U4={vals[-1][0]:.4f}±{vals[-1][1]:.4f}",
                      flush=True)
        U[n] = np.array([v[0] for v in vals])
        SE[n] = np.array([v[1] for v in vals])
    return U, SE


def binder_crossing(Ts, d, sd, z=2.0):
    """Temperature where ``d = U_large - U_small`` changes sign from + to -.

    Find the first point where ``d`` is significantly negative, take the last
    significantly positive point before it, and fit a weighted straight line to
    ``d`` between them. Returns ``None`` if no such bracket exists.
    """
    Ts, d, sd = (np.asarray(a, dtype=float) for a in (Ts, d, sd))
    pos = np.where(d > z * sd)[0]
    neg = np.where(d < -z * sd)[0]
    if pos.size == 0:
        return None
    neg = neg[neg > pos[0]]
    if neg.size == 0:
        return None
    hi = neg[0]
    lo = pos[pos < hi][-1]
    x, y = Ts[lo : hi + 1], d[lo : hi + 1]
    w = 1.0 / np.maximum(sd[lo : hi + 1], 1e-12)
    slope, icept = np.polyfit(x, y, 1, w=w)
    if slope >= 0:
        return None
    return float(-icept / slope)


def binder_crossings(sizes, Ts, U, SE, z=2.0):
    """Crossing temperature of each consecutive pair of sizes.

    Returns
    -------
    dict of (small, large) -> float or None
    """
    out = {}
    for small, large in zip(sizes, sizes[1:]):
        d = U[large] - U[small]
        sd = np.sqrt(SE[large] ** 2 + SE[small] ** 2)
        out[(small, large)] = binder_crossing(Ts, d, sd, z=z)
    return out


def plot_binder(sizes, Ts, U, SE, path):
    """Save U4(T) with error bars for each size, with the Onsager T_c marked."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for n in sizes:
        ax.errorbar(Ts, U[n], yerr=SE[n], marker="o", ms=3, capsize=2, label=f"N={n}")
    ax.axvline(TC, color="k", ls="--", lw=0.8, label="Onsager $T_c$")
    ax.set_xlabel("T")
    ax.set_ylabel("$U_4$")
    ax.legend()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path
