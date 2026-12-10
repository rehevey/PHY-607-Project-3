"""2D Ising model: Metropolis sampler and Bayesian inference of (J, T)."""

__version__ = "0.1.0"

from .model import (  # noqa: E402,F401
    IsingModel,
    IsingPosterior,
    bond_sum,
    delta_E,
    energy,
    enumerate_states,
    integrated_autocorr_time,
    metropolis_hastings,
    metropolis_sweep,
    run_part_a_tests,
    run_part_b,
    state_index,
)
from .analysis import (  # noqa: E402,F401
    TC,
    binder_crossing,
    binder_crossings,
    binder_cumulant,
    binder_point,
    binder_scan,
    plot_binder,
    run_chain,
    starts,
)
