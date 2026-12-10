# perturbstats

[![CI](https://github.com/NEESK1S/perturbstats/actions/workflows/ci.yml/badge.svg)](https://github.com/NEESK1S/perturbstats/actions/workflows/ci.yml)

There are now dozens of public models that predict how cells respond to a perturbation, and they are ranked by average scores from tools such as Arc Institute's cell-eval, rarely with any sense of how sure we can be. perturbstats answers one question for a model builder: **does model A really beat model B on this dataset, and is the gap bigger than the noise in the data itself?** It reports, per metric, the gap with a 95% range, a multiple-testing-adjusted verdict and a comparison to the real-versus-real noise in the data.

Status: under development, v0.1 not released.

## Development

```bash
uv run ruff check .          # lint
uv run ruff format --check . # formatting
uv run mypy src              # type check (strict)
uv run pre-commit install    # run the same checks on every commit
```

Licence: MIT (see [LICENSE](LICENSE)).
