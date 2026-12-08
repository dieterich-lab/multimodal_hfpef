"""Run tracking: every experiment gets its own folder with everything needed to reproduce it.

Usage:
    from multimodal_hfpef.run import start_run
    cfg, run_dir = start_run("configs/default.yaml")
    # ... train / analyse, save results into run_dir ...

Creates outputs/<YYYY-MM-DD>/<HHMMSS>_<name>[_job<id>]/ containing:
    config.yaml  - exact config used
    run_info.yaml - git commit, uncommitted-changes flag, python & package versions, host, seed
"""

import os
import platform
import random
import socket
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import yaml

from multimodal_hfpef.paths import OUTPUTS, ROOT


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path) -> dict:
    """Load a YAML config. A config with `base: configs/<other>.yaml` starts from that file and
    only overrides the keys it lists (used for variants, e.g. a different control definition)."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if "base" in cfg:
        cfg = _merge(load_config(ROOT / cfg.pop("base")), cfg)
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def start_run(config_path: str | Path, allow_dirty: bool = False) -> tuple[dict, Path]:
    """Load config, seed everything, create the run folder and record provenance."""
    cfg = load_config(config_path)
    dirty = _git("status", "--porcelain", "--untracked-files=no") not in ("", "unknown")
    if dirty and not allow_dirty:
        print(
            "WARNING: uncommitted changes - this run cannot be exactly reproduced. "
            "Commit first, or pass allow_dirty=True to silence this.",
            file=sys.stderr,
        )

    seed = cfg.get("seed", 42)
    set_seed(seed)

    name = cfg.get("run_name", Path(config_path).stem)
    # The SLURM job id (if any) is added so that jobs started in the same second do not clash
    # and each run folder can be matched to its log file (logs/<job-name>_<id>.out).
    # Layout: outputs/<YYYY-MM-DD>/<HHMMSS>_<run_name>[_job<id>]/  (one folder per day)
    job = os.environ.get("SLURM_JOB_ID")
    now = datetime.now()
    run_dir = OUTPUTS / f"{now:%Y-%m-%d}" / f"{now:%H%M%S}_{name}{f'_job{job}' if job else ''}"
    run_dir.mkdir(parents=True, exist_ok=False)

    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    info = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "uncommitted_changes": dirty,
        "config_file": str(config_path),
        "seed": seed,
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "python": platform.python_version(),
        "packages": {d.metadata["Name"]: d.version for d in metadata.distributions()},
    }
    with open(run_dir / "run_info.yaml", "w") as f:
        yaml.safe_dump(info, f, sort_keys=False)

    print(f"Run folder: {run_dir}")
    return cfg, run_dir
