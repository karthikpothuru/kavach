"""Resolve one runtime for both entry points while protecting earlier stores."""

import os
from pathlib import Path

from kavach.domain import BusinessError


def runtime_path(value: str | Path | None = None) -> Path:
    base = Path.cwd().resolve() / "runtime"
    path = Path(value or os.getenv("KAVACH_RUNTIME") or base / "v3.5").resolve()
    protected_root = Path(path.anchor) / "agent-AI-workspace"
    protected = {
        "insurance-policy-enquiry",
        "insurance_policy_enquiry",
        "insurance_policy_enquiry_maas_deployment",
        "kavach-v2-backup",
        "kavach-v3.0-archive",
        "kavach-v3.1.1-archive",
        "kavach-v3.2-archive",
        "kavach-v3.3-enhancement-kit",
        "kavach-v3.1-enhancement-kit",
        "kavach-v3.2-enhancement-kit",
    }
    if (
        path == base
        or any(path.is_relative_to((protected_root / name).resolve())
               for name in ("kavach-v3.3", "kavach", "kavach-v3.5-archive"))
        or (
            path.is_relative_to(base)
            and path.relative_to(base).parts[0].startswith(("v3.1", "v3.2", "v3.3", "v3.4"))
        )
        or protected.intersection(part.casefold() for part in path.parts)
    ):
        raise BusinessError("RUNTIME_ISOLATION", "Select an isolated v3.5 runtime directory.")
    return path
