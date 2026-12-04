# Data

**Nothing in this folder is committed to git** (only this README and empty `.gitkeep` files).
Patient data must stay on the cluster / approved storage.

| Folder       | Contents                                   | Rules                         |
|--------------|--------------------------------------------|-------------------------------|
| `raw/`       | Original data exactly as received          | Read-only. Never modify.      |
| `processed/` | Final model-ready datasets                 | Re-creatable from code.       |

If data lives elsewhere (e.g. a shared lab folder), symlink it instead of copying:
`ln -s /path/to/shared/hfpef data/raw/hfpef`

## Data inventory
Keep this table up to date: it is how you (and Claude) know what each file is.

| File / folder | Modality | Source / date received | Notes |
|---------------|----------|------------------------|-------|
|               |          |                        |       |
