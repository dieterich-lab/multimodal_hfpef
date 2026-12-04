# multimodal_hfpef

Multimodal modelling of heart failure with preserved ejection fraction (HFpEF).

## Quick start
```bash
uv sync                          # once: creates .venv and installs all packages
uv run pre-commit install        # once: turns on the git safety checks
mkdir -p logs                    # once: folder for SLURM job logs (not in git)
```
Requires [`uv`](https://docs.astral.sh/uv/) (already installed on the cluster at `~/.local/bin/uv`).

## Layout
```
configs/      experiment configs (YAML), one per experiment
data/         NOT in git: raw/ processed/  (see data/README.md)
outputs/      NOT in git: one folder per run (config + git commit + results)
logs/         NOT in git: SLURM job logs
scripts/      entry points + job.sh (SLURM job template)
src/multimodal_hfpef/   reusable code (import as `multimodal_hfpef`)
CLAUDE.md     instructions/context for Claude Code
```

## Everyday workflow
1. Make a new config: `cp configs/default.yaml configs/my_experiment.yaml`, edit it.
2. **Commit your code**, then run:
   `uv run python scripts/<your_script>.py --config configs/my_experiment.yaml`
   (or on the cluster: `sbatch scripts/job.sh scripts/<your_script>.py configs/my_experiment.yaml`).
   Your script should call `start_run()` from `multimodal_hfpef.run`, which creates the run folder.
3. Each run folder (`outputs/<YYYY-MM-DD>/<HHMMSS>_<name>/`, one date folder per day) records the exact git commit + config, so any result can be traced and reproduced.

## Adding packages
`uv add scikit-learn` (remove with `uv remove scikit-learn`; updates `pyproject.toml` and `uv.lock`; commit both).
Never `pip install` into the environment directly: it would not be tracked.

## Safety nets (run automatically on `git commit`; run manually with `uv run pre-commit run --all-files`)
- Blocks anything inside `data/` or `outputs/`, and any file > 1 MB
- Blocks private keys; `.env` files (for passwords / API keys) are git-ignored
- Lints and formats Python with ruff
