# NarrativeGraph runbook

| | |
|---|---|
| Service owner | Muja Kayadan |
| On-call rotation | Single-maintainer research repository (best-effort) |
| Escalation | GitHub Issues on `mujakayadan/cinema-narrative-gnn` |
| Dashboards | Local experiment artifacts in `paper/figures/results_summary.json` |

## Deploy

1. Ensure `uv` (`>=0.11`) and MiKTeX (`pdflatex`, `biber`) are installed.
2. Run the test suite and benchmark:
   ```powershell
   cd D:\Codes\cinema-narrative-gnn
   uv sync --extra dev --link-mode=copy
   uv run pytest -v
   uv run python scripts/run_study.py
   ```
3. Compile the research manuscript and verify zero errors:
   ```powershell
   pdflatex -interaction=nonstopmode -output-directory paper paper/main.tex
   biber paper/main
   pdflatex -interaction=nonstopmode -output-directory paper paper/main.tex
   ```
4. Merge feature branches (`<user>/<type>/<kebab-name>`) into `dev` via PR, then promote `dev` to `main`.

## Rollback

- **Code/model regression:** `git revert <commit-sha>` on a new branch from `dev` and re-run `uv run pytest -v`.
- **Manuscript/figure regression:** Restore `paper/main.tex`, `paper/refs.bib`, or `paper/figures/*` from the prior tagged commit and recompile `paper/main.pdf`.

## Configuration and secrets

- No runtime secrets are required for the synthetic benchmark or NumPy `NarrativeTGN` training.
- Optional API keys for literature/data enrichment (`SEMANTIC_SCHOLAR_API_KEY`, `ZENODO_TOKEN`) are read exclusively from environment variables or Bitwarden (`bw`) and never committed to git.

## Monitoring and alerts

| Alert | Severity | Meaning | First response |
|---|---|---|---|
| `CI_TEST_FAILURE` | High | `pytest` unit or integration test failed | Run `uv run pytest -v` locally; inspect failing assertion in `tests/test_pipeline.py` |
| `GENRE_ACC_BELOW_SLO` | Medium | Held-out genre accuracy dropped below `0.85` | Check `paper/figures/results_summary.json`; verify seed, learning rate, and dataset balance |
| `LATEX_BUILD_BROKEN` | Medium | `paper/main.pdf` failed to compile or has undefined citations | Run `latex_preview` on `paper/main.tex`; verify all `\cite{}` keys exist in `paper/refs.bib` |

## Incident response

1. Reproduce the failure locally with `uv run pytest -v` and `uv run python scripts/run_study.py`.
2. Isolate whether the regression is in `schema.py`/`dataset.py`, `model.py`, `motifs.py`, or `paper/main.tex`.
3. Fix on a feature branch, verify all tests and `paper/main.pdf` compile cleanly, and open a PR to `dev`.

## Backup and restore

- Source code, ADRs, `TODO.md`, `paper/main.tex`, and `paper/refs.bib` are versioned in Git.
- Generated large datasets (IMDb TSVs, PyTorch checkpoints) live outside git and are reproducible via `scripts/run_study.py` or local ingestion scripts.

## Disaster recovery

- Full workspace recovery from clean machine: clone repository, run `uv sync --extra dev`, run `uv run python scripts/run_study.py`, and recompile `paper/main.pdf` (RTO < 15 minutes; RPO = 0 for git-tracked artifacts).

## Routine operations

- Monthly: Update pinned versions in `pyproject.toml` and `uv.lock`, re-run `uv run pytest -v`, and re-verify `paper/main.pdf`.
- Before Zenodo/blog release: Run `research-paper-publisher` checklist and confirm DOI metadata in `.zenodo.json`.
