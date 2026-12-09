"""Diagnostic figures for the Metropolis sampler.

* :func:`magnetization_histogram`: on a 4x4 lattice, histograms of M per spin
  from all-up and all-down starts, below (T = 1.5) and above (T = 3.0) T_c.
* :func:`trace_plots`: energy and |M| traces on an 8x8 lattice at T = 3.5 from
  over-dispersed starts (all-up, all-down, random, checkerboard).
"""

import os

import numpy as np

from .analysis import run_chain, run_magnetization, starts


def magnetization_histogram(path="M_histogram.png", seed=600, n=4,
                            temperatures=(1.5, 3.0), n_sweeps=40_000, n_burn=1000):
    """Histogram of M per spin from up and down starts at each temperature."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    # M takes values in steps of 2/n**2; centre one bin on each value.
    step = 2.0 / n**2
    edges = -1.0 - step / 2 + step * np.arange(n**2 + 2)

    fig, axes = plt.subplots(1, len(temperatures), figsize=(4.5 * len(temperatures), 3.5),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, T in zip(axes, temperatures):
        up = run_magnetization(np.ones((n, n), np.int8), T, n_sweeps, rng, n_burn=n_burn)
        dn = run_magnetization(-np.ones((n, n), np.int8), T, n_sweeps, rng, n_burn=n_burn)
        ax.hist(np.concatenate([up, dn]), bins=edges, density=True, alpha=0.6,
                label="pooled")
        ax.hist(up, bins=edges, density=True, histtype="step", label="up start")
        ax.hist(dn, bins=edges, density=True, histtype="step", label="down start")
        ax.set_title(f"{n}x{n}, T = {T}")
        ax.set_xlabel("M per spin")
    axes[0].set_ylabel("density")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return os.path.abspath(path)


def trace_plots(path="traces.png", seed=900, n=8, T=3.5, n_sweeps=2000):
    """E/N^2 and |M| traces from over-dispersed starting lattices."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    for name, init in starts(n, rng).items():
        E, M = run_chain(init, 1.0, T, n_sweeps, rng, n_burn=0)
        ax[0].plot(E, lw=0.6, label=name)
        ax[1].plot(np.abs(M), lw=0.6, label=name)
    ax[0].set_ylabel("E/N^2")
    ax[1].set_ylabel("|M|")
    ax[0].set_xlabel("sweep")
    ax[1].set_xlabel("sweep")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return os.path.abspath(path)


def make_all(out_dir="."):
    """Write both figures into ``out_dir``; returns their paths."""
    os.makedirs(out_dir, exist_ok=True)
    return [
        magnetization_histogram(os.path.join(out_dir, "M_histogram.png")),
        trace_plots(os.path.join(out_dir, "traces.png")),
    ]
