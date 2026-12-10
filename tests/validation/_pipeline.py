"""The comparison chain applied to a simulated dataset, for the validation tests.

Not a test module (its name does not start with ``test_``). It composes the existing public
functions in the order a user's comparison runs them, so the validation tests check the whole
chain on data with a known truth, not each piece on its own. A later checklist item adds the
public ``compare()``; until then this helper stands in for it.
"""

from __future__ import annotations

import numpy as np

from perturbstats import SimulatedScores, read_pair, resolve_directions
from perturbstats.metrics import direction_sign
from perturbstats.stats import Verdict, adjust_pvalues, sign_flip_test, signed_gap, verdicts
from perturbstats.stats.multitest import Method

__all__ = ["verdicts_for"]


def verdicts_for(
    sim: SimulatedScores,
    *,
    alpha: float = 0.05,
    method: Method = "bh",
    n_perm: int = 1000,
    seed: int = 0,
) -> list[Verdict]:
    """Return the verdict of each metric of ``sim``, in metric order.

    Chain: ``read_pair`` -> ``resolve_directions`` / ``direction_sign`` -> ``signed_gap`` ->
    ``sign_flip_test`` (grouped when ``sim`` has groups) -> ``adjust_pvalues`` -> ``verdicts``
    of the mean gap and the adjusted p-value.

    Examples
    --------
    >>> import perturbstats as ps
    >>> sim = ps.simulate_scores(50, ["pearson_delta", "mae"], gap=0.2, seed=1)
    >>> verdicts_for(sim)
    ['A better', 'A better']
    """
    pair = read_pair(sim.a, sim.b, group_col=sim.group_col)
    directions = resolve_directions(pair.metrics)
    signs = np.array([direction_sign(directions[m]) for m in pair.metrics], dtype=np.float64)
    gaps = signed_gap(pair.a, pair.b, signs)
    test = sign_flip_test(gaps, n_perm=n_perm, seed=seed, groups=pair.groups)
    p_adjusted = adjust_pvalues(test.p_value, method=method)
    return verdicts(test.statistic, p_adjusted, alpha=alpha)
