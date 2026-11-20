"""Training-only metadata (RQ3). Implemented in milestone M4; M2 supports mode 'none' only."""
from __future__ import annotations


def hooks_for(cfg: dict):
    mode = cfg.get("metadata", {}).get("mode", "none")
    if mode == "none":
        return None
    raise NotImplementedError(f"metadata mode '{mode}' is added in milestone M4")
