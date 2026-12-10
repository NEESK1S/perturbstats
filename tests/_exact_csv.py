"""Read a CSV with pandas so that every float is exactly the number written in the file.

The tests compare what perturbstats reads with the fixture "as pandas reads it". pandas 2's
default C float parser is not correctly rounded: about a quarter of the fixture's values
(for example ``0.9082970298332481``) come back one unit in the last place off, while
perturbstats parses the text with Python's ``float`` (exact). ``float_precision="round_trip"``
makes pandas 2 exact; pandas 3 is exact by default and deprecates that option.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

_EXACT_FLOATS: dict[str, Any] = (
    {"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}
)


def read_csv_exact(path: Path | str, **kwargs: Any) -> pd.DataFrame:
    """``pandas.read_csv`` with floats parsed exactly on every supported pandas version."""
    return pd.read_csv(path, **_EXACT_FLOATS, **kwargs)
