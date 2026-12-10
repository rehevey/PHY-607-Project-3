"""Helpers shared by the test modules.

* ``load_ising``: the implementation under test. By default the installed
  ``ising2d.model``; set ``ISING_MODULE`` to a file path to test another file.
* ``SEEDS``: seeds used by the slow tests. Raise with ``ISING_NSEEDS=10``.
"""

import importlib
import importlib.util
import os

os.environ.setdefault("MPLBACKEND", "Agg")

SEEDS = list(range(int(os.environ.get("ISING_NSEEDS", "3"))))


def load_ising():
    path = os.environ.get("ISING_MODULE")
    if path is None:
        return importlib.import_module("ising2d.model")
    spec = importlib.util.spec_from_file_location("ising_impl", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
