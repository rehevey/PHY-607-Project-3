"""Command-line entry point: ``ising2d`` (installed console script)."""

import argparse
import sys

import matplotlib

matplotlib.use("Agg")  # figures are only saved to file; no display needed

from . import __version__  # noqa: E402
from .model import run_part_a_tests, run_part_b  # noqa: E402


def build_parser():
    p = argparse.ArgumentParser(
        prog="ising2d",
        description=(
            "2D Ising model: Metropolis sampler checks (Part A) and Bayesian "
            "inference of (J, T) with MH, emcee and a grid (Part B)."
        ),
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for Part B (default 42)")
    p.add_argument("-K", type=int, default=50,
                   help="number of observed 4x4 lattices (default 50)")
    p.add_argument("--J", type=float, default=1.0, help="true coupling J (default 1.0)")
    p.add_argument("--T", type=float, default=2.5, help="true temperature T (default 2.5)")
    p.add_argument("--figure", default="ising_posterior.png",
                   help="output path for the posterior plot (default ising_posterior.png)")
    p.add_argument("--no-emcee", action="store_true", help="skip the emcee comparison")
    p.add_argument("--skip-part-a", action="store_true", help="skip the Part A checks")
    p.add_argument("--skip-part-b", action="store_true", help="skip the Part B inference")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    if not args.skip_part_a:
        print("=== Part A: spin-level checks ===")
        run_part_a_tests()

    if not args.skip_part_b:
        print("\n=== Part B: Bayesian inference ===")
        use_emcee = not args.no_emcee
        if use_emcee:
            try:
                import emcee  # noqa: F401
            except ImportError:
                print("emcee not installed; running MH and grid only.")
                use_emcee = False
        run_part_b(
            seed=args.seed,
            K=args.K,
            truth=(args.J, args.T),
            use_emcee=use_emcee,
            figure_path=args.figure,
        )
    return 0


def _csv(type_):
    return lambda text: [type_(v) for v in text.split(",") if v]


def binder_main(argv=None):
    """``ising2d-binder``: Binder-cumulant scan and T_c estimate from U4 crossings."""
    import numpy as np

    from .analysis import TC, binder_crossings, binder_scan, plot_binder

    p = argparse.ArgumentParser(
        prog="ising2d-binder",
        description=(
            "Scan U4 = 1 - <M^4>/(3<M^2>^2) over temperature for several lattice "
            "sizes and estimate T_c from where the curves cross. The defaults match "
            "test B5 and take a long time (pure-Python sweeps on up to 32x32); use "
            "smaller --sizes / --sweeps for a quick look."
        ),
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--sizes", type=_csv(int), default=[8, 16, 32],
                   help="lattice sizes, comma-separated (default 8,16,32)")
    p.add_argument("--tmin", type=float, default=2.0, help="lowest T (default 2.0)")
    p.add_argument("--tmax", type=float, default=2.6, help="highest T (default 2.6)")
    p.add_argument("--tstep", type=float, default=0.05, help="T spacing (default 0.05)")
    p.add_argument("--burn", type=int, default=1000, help="burn-in sweeps per chain (default 1000)")
    p.add_argument("--sweeps", type=int, default=4000,
                   help="measured sweeps per chain (default 4000)")
    p.add_argument("--chains", type=int, default=4,
                   help="independent chains per (N, T), >= 2 (default 4)")
    p.add_argument("--seed", type=int, default=1500, help="RNG seed (default 1500)")
    p.add_argument("--figure", default="binder.png", help="output plot (default binder.png)")
    args = p.parse_args(argv)
    if args.chains < 2:
        p.error("--chains must be >= 2")

    Ts = np.round(np.arange(args.tmin, args.tmax + args.tstep / 2, args.tstep), 4)
    rng = np.random.default_rng(args.seed)
    print(f"Binder scan: sizes {args.sizes}, {Ts.size} temperatures "
          f"{Ts[0]}..{Ts[-1]}, {args.chains} chains x {args.sweeps} sweeps")
    U, SE = binder_scan(args.sizes, Ts, rng, verbose=True, n_chains=args.chains,
                        n_burn=args.burn, n_meas=args.sweeps)

    print("\n  T      " + "  ".join(f"U4(N={n:<2d})      " for n in args.sizes))
    for k, T in enumerate(Ts):
        print(f"  {T:5.3f}  " + "  ".join(f"{U[n][k]:.4f}±{SE[n][k]:.4f}" for n in args.sizes))
    print()
    for (small, large), Tx in binder_crossings(args.sizes, Ts, U, SE).items():
        txt = "no clean crossing" if Tx is None else f"T = {Tx:.4f}"
        print(f"crossing N={small} vs N={large}: {txt}  (Onsager T_c = {TC:.4f})")
    path = plot_binder(args.sizes, Ts, U, SE, args.figure)
    print(f"\nSaved figure to {path}")
    return 0


def figures_main(argv=None):
    """``ising2d-figures``: M histogram and over-dispersed trace plots."""
    from .figures import make_all

    p = argparse.ArgumentParser(
        prog="ising2d-figures",
        description="Write M_histogram.png (4x4, T=1.5 and 3.0) and traces.png "
                    "(8x8, T=3.5, over-dispersed starts).",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--out-dir", default=".", help="directory for the figures (default .)")
    args = p.parse_args(argv)
    for path in make_all(args.out_dir):
        print("saved to", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
