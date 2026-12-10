"""A metric's numbers do not depend on which other metrics are present, on any CPU kernel.

compare() computes one metric at a time, but the statistics functions accept many columns at
once, and their results for a column must be bit-identical either way. A single matrix-matrix
product over all columns broke this: how BLAS rounds one column depended on the other columns
and on the CPU kernel OpenBLAS picked, so ``test_columns_are_independent_of_each_other_*``
passed on one machine and failed on GitHub's runners. OpenBLAS chooses its kernel when NumPy
is loaded, so each kernel is checked in a fresh subprocess with ``OPENBLAS_CORETYPE`` set
(the check itself is ``_column_independence_check.py``).
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("_column_independence_check.py")
X86 = platform.machine().lower() in {"x86_64", "amd64", "i386", "i686", "x86"}

# None: whatever OpenBLAS picks for this CPU. The named kernels are x86 ones; Haswell is the
# one most x86 CI machines get, Zen the AMD one, Nehalem the oldest (SSE only).
KERNELS = [None, "Haswell", "Zen", "Nehalem", "Sandybridge"]
# Kernel names OpenBLAS may report for a requested one: builds without a separate Zen kernel
# (such as NumPy's wheels) run Zen machines on the Haswell kernel.
ALIASES = {"zen": {"zen", "haswell"}}


@pytest.mark.parametrize("kernel", KERNELS, ids=[k or "default" for k in KERNELS])
def test_columns_are_independent_on_every_kernel(kernel: str | None) -> None:
    if kernel is not None and not X86:
        pytest.skip(f"OPENBLAS_CORETYPE={kernel} has no effect on {platform.machine()}")
    env = dict(os.environ)
    env.pop("OPENBLAS_CORETYPE", None)
    if kernel is not None:
        env["OPENBLAS_CORETYPE"] = kernel
    done = subprocess.run(
        [sys.executable, str(SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    lines = done.stdout.splitlines()
    assert done.returncode == 0, done.stdout + done.stderr
    assert lines[-1] == "OK", done.stdout + done.stderr
    corename = lines[0]
    if kernel is not None and corename != "unknown":
        # The variable really selected the kernel (else this case would test nothing new).
        accepted = ALIASES.get(kernel.lower(), {kernel.lower()})
        assert corename.lower() in accepted, f"asked for {kernel}, OpenBLAS uses {corename}"
