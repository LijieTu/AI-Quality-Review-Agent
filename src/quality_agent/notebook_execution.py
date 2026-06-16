from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NotebookExecutionOptions:
    enabled: bool = False
    timeout_seconds: float = 120.0
    copy_limit_mb: float = 250.0

