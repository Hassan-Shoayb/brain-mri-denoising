# Working agreement

Shaibu Hassan owns the research decisions. The research supervisor guides
methodology, literature review, experimental design and interpretation.
Codex is responsible for implementation, reproducibility and technical checks.

## Scope and decisions

- Work incrementally on the milestone the researcher requests. Stop for review
  at its boundary. Do not implement unrequested research stages.
- Read the [overview](docs/research_overview.md) and
  [decision log](docs/decision_log.md) first. Respect approved decisions and
  treat proposals as provisional until the researcher approves them.
- Never silently change a configuration, default, seed or scientific method.
  Explain a proposed change and obtain approval for methodological changes.
  Record meaningful decisions, reasons, status and implications in the log.
- Explain technical choices and limitations in plain language. Update the
  README and relevant documentation when behavior or setup changes.
- Never fabricate results, observations, references or claims. Keep software
  checks separate from research evidence. Record only actual approved runs
  in the [experiment log](docs/experiment_log.md).

## Data and reproducibility

- Preserve raw files unchanged. Follow [the data guide](data/README.md).
  Keep data, generated outputs and credentials out of commits and notebooks.
  Never force-add ignored data.
- Obtain explicit instructions before publishing a dataset or changing
  repository visibility. The repository is public. Permission to publish
  the code does not extend to datasets.
- Use project-relative paths and the uv environment. Keep `pyproject.toml`
  and `uv.lock` consistent. Explain dependency changes and verify a clean
  installation after changing the environment.
- Keep foundation checks CPU-only and synthetic. Before committing, run
  relevant tests, `uv run --locked ruff check .` and
  `uv run --locked ruff format --check .`. Run the full suite with
  `uv run --locked pytest -q` when feasible. Review the staged diff for
  unintended changes, large files, sensitive content and generated artifacts.
