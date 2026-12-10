"""``python -m perturbstats``: the same command as the ``perturbstats`` console script."""

import sys

from perturbstats.cli import main

if __name__ == "__main__":
    sys.exit(main())
