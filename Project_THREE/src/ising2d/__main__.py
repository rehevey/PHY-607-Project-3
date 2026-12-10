"""Allow ``python -m ising2d``."""

import sys

from .cli import main

sys.exit(main())
