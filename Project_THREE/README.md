# ising2d

2D Ising model on a periodic N x N lattice:

* **Part A**: single-site Metropolis sampler, with checks of the energy
  change, detailed balance, and the stationary distribution against exact
  enumeration.
* **Part B**: Bayesian inference of the coupling `J` and temperature `T` from
  exactly sampled 4x4 lattices, comparing a hand-written Metropolis-Hastings
  sampler, `emcee`, and a brute-force grid posterior.
* **Finite-size analysis**: Binder cumulant `U4 = 1 - <M^4>/(3<M^2>^2)` scans
  and a T_c estimate from where the curves for different lattice sizes cross.
* **Diagnostic figures**: magnetisation histograms and over-dispersed trace
  plots.
* **Test suite** (installed with the package): tests A-F, P4 and the Binder
  crossing test B5.

## Package layout

```
src/ising2d/
    model.py       Ising model, Metropolis sweep, exact enumeration, posterior, MH
    analysis.py    chain helpers and Binder cumulant scan / crossing
    figures.py     M histogram and trace plots
    cli.py         the installed commands
    tests/         pytest suite (test_ising.py, B5_test.py)
```

## Install

```bash
python -m pip install .
```

For development (editable install plus pytest):

```bash
python -m pip install -e ".[test]"
```

Dependencies (installed automatically): numpy, scipy, matplotlib, emcee.

## Run the simulation

The `ising2d` command is installed with the package:

```bash
ising2d
```

Options:

```bash
ising2d --help
ising2d --seed 7 -K 100 --J 1.2 --T 3.0 --figure posterior.png
ising2d --skip-part-a        # inference only
python -m ising2d            # same as `ising2d`
```

## Binder cumulant and figures

```bash
ising2d-binder                                   # defaults of test B5 (slow)
ising2d-binder --sizes 4,8 --sweeps 500 --chains 2   # quick look
ising2d-figures --out-dir figures
```

## Use as a library

```python
import numpy as np
import ising2d

rng = np.random.default_rng(0)
spins = rng.choice([-1, 1], size=(16, 16)).astype(np.int8)
ising2d.metropolis_sweep(spins, J=1.0, T=2.0, rng=rng)
print(ising2d.energy(spins))
```

## Tests

The tests are installed as `ising2d.tests`, so they run from any directory
once the package is installed with the `test` extra:

```bash
python -m pip install ".[test]"
pytest --pyargs ising2d.tests -m "not slow"     # fast tests
pytest --pyargs ising2d.tests                   # everything (slow)
```

From a checkout, plain `pytest -m "not slow"` works too. The Binder test is
configured with environment variables, for example:

```bash
B5_NSEEDS=5 B5_TMIN=1.8 B5_TMAX=3.0 pytest --pyargs ising2d.tests.B5_test -v -s
```

Set `ISING_MODULE=/path/to/file.py` to run the suite against a different
implementation file.
