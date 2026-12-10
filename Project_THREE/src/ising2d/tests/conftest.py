"""Shared test setup.

* Uses the non-interactive matplotlib backend.
* Registers the ``slow`` marker (run fast tests only with ``-m "not slow"``).

``SEEDS`` and ``load_ising`` live in ``_util.py``.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running statistical test")
