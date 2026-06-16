from __future__ import annotations

import os
import shutil
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from quality_agent.agents.base import ReviewAgent
from quality_agent.loaders import InputBundle
from quality_agent.models import AgentReport, Severity
from quality_agent.notebook_execution import NotebookExecutionOptions
from quality_agent.notebook_tools import NotebookSummary


EXCLUDED_COPY_DIRS = {
    ".git",
    ".hg",
    ".mypy_cache",
    ".pytest_cache",
    ".quality_agent",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "node_modules",
}


class NotebookExecutionTimeout(RuntimeError):
    pass


class NotebookExecutionFailed(RuntimeError):
    pass


class NotebookExecutionUnavailable(RuntimeError):
    pass


class NotebookCopyLimitExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class ExecutionDependencies:
    nbformat: Any
    notebook_client: Any
    cell_execution_error: type[BaseException]
    cell_timeout_error: type[BaseException]


@dataclass(frozen=True)
class ExecutionResult:
    status: str
    duration_seconds: float
    executed_cell_count: int
    kernel_name: Optional[str]


class NotebookExecutionAgent(ReviewAgent):
    name = "notebook_execution"

    def __init__(self, options: Optional[NotebookExecutionOptions] = None) -> None:
        self.options = options or NotebookExecutionOptions()

    def review(
        self,
        bundle: InputBundle,
        notebook: Optional[NotebookSummary],
        notebook_error: Optional[str] = None,
    ) -> AgentReport:
        if not self.options.enabled:
            return self.report([], enabled=False, status="disabled", temp_execution=True)
        if not bundle.notebook_path:
            return self.report([], enabled=True, status="skipped_no_notebook", temp_execution=True)
        if notebook_error:
            return self.report(
                [],
                enabled=True,
                status="skipped_parse_error",
                timeout_seconds=self.options.timeout_seconds,
                duration_seconds=0.0,
                executed_cell_count=0,
                kernel_name=None,
                temp_execution=True,
            )

        started = time.perf_counter()
        try:
            deps = _load_execution_dependencies()
            result = _execute_in_temp_project(bundle, self.options, deps)
            return self.report(
                [],
                enabled=True,
                status=result.status,
                timeout_seconds=self.options.timeout_seconds,
                duration_seconds=round(result.duration_seconds, 3),
                executed_cell_count=result.executed_cell_count,
                kernel_name=result.kernel_name,
                temp_execution=True,
            )
        except ImportError as exc:
            return self.report(
                [
                    self.finding(
                        "dependencies_missing",
                        Severity.MEDIUM,
                        0.9,
                        "Notebook execution dependencies are not installed",
                        str(exc),
                        "Install the execution extra, for example `pip install -e .[execute]`, then rerun with --execute-notebook.",
                        bundle.notebook_path,
                        tags=["notebook", "execution", "infrastructure"],
                    )
                ],
                enabled=True,
                status="dependency_missing",
                timeout_seconds=self.options.timeout_seconds,
                duration_seconds=round(time.perf_counter() - started, 3),
                executed_cell_count=0,
                kernel_name=notebook.kernel_name if notebook else None,
                temp_execution=True,
            )
        except NotebookCopyLimitExceeded as exc:
            return self.report(
                [
                    self.finding(
                        "copy_limit_exceeded",
                        Severity.MEDIUM,
                        0.88,
                        "Notebook execution copy limit was exceeded",
                        str(exc),
                        "Increase --notebook-copy-limit-mb or reduce the project artifacts needed for execution.",
                        bundle.notebook_path,
                        tags=["notebook", "execution", "infrastructure"],
                    )
                ],
                enabled=True,
                status="copy_limit_exceeded",
                timeout_seconds=self.options.timeout_seconds,
                duration_seconds=round(time.perf_counter() - started, 3),
                executed_cell_count=0,
                kernel_name=notebook.kernel_name if notebook else None,
                temp_execution=True,
            )
        except NotebookExecutionTimeout as exc:
            return self.report(
                [
                    self.finding(
                        "execution_timeout",
                        Severity.HIGH,
                        0.9,
                        "Notebook execution timed out",
                        str(exc),
                        "Reduce notebook runtime or raise --notebook-timeout-seconds for legitimate long-running analyses.",
                        bundle.notebook_path,
                        tags=["notebook", "execution", "reproducibility"],
                    )
                ],
                enabled=True,
                status="timeout",
                timeout_seconds=self.options.timeout_seconds,
                duration_seconds=round(time.perf_counter() - started, 3),
                executed_cell_count=0,
                kernel_name=notebook.kernel_name if notebook else None,
                temp_execution=True,
            )
        except NotebookExecutionUnavailable as exc:
            return self.report(
                [
                    self.finding(
                        "execution_unavailable",
                        Severity.MEDIUM,
                        0.86,
                        "Notebook execution environment is unavailable",
                        str(exc),
                        "Run the execution check in an environment that can start Jupyter kernels and has the required runtime permissions.",
                        bundle.notebook_path,
                        tags=["notebook", "execution", "infrastructure"],
                    )
                ],
                enabled=True,
                status="execution_unavailable",
                timeout_seconds=self.options.timeout_seconds,
                duration_seconds=round(time.perf_counter() - started, 3),
                executed_cell_count=0,
                kernel_name=notebook.kernel_name if notebook else None,
                temp_execution=True,
            )
        except NotebookExecutionFailed as exc:
            return self.report(
                [
                    self.finding(
                        "execution_failed",
                        Severity.CRITICAL,
                        0.94,
                        "Notebook failed when executed from a clean run",
                        str(exc),
                        "Fix the failing cell, dependencies, paths, or data assumptions, then rerun from a clean kernel.",
                        bundle.notebook_path,
                        tags=["notebook", "execution", "reproducibility"],
                    )
                ],
                enabled=True,
                status="execution_error",
                timeout_seconds=self.options.timeout_seconds,
                duration_seconds=round(time.perf_counter() - started, 3),
                executed_cell_count=0,
                kernel_name=notebook.kernel_name if notebook else None,
                temp_execution=True,
            )


def _load_execution_dependencies() -> ExecutionDependencies:
    try:
        import ipykernel  # noqa: F401
        import nbformat
        from nbclient import NotebookClient
        from nbclient.exceptions import CellExecutionError, CellTimeoutError
    except ImportError as exc:
        raise ImportError("Notebook execution requires nbclient, nbformat, and ipykernel.") from exc
    return ExecutionDependencies(
        nbformat=nbformat,
        notebook_client=NotebookClient,
        cell_execution_error=CellExecutionError,
        cell_timeout_error=CellTimeoutError,
    )


def _execute_in_temp_project(
    bundle: InputBundle,
    options: NotebookExecutionOptions,
    deps: ExecutionDependencies,
) -> ExecutionResult:
    if not bundle.notebook_path:
        raise NotebookExecutionFailed("No notebook path was available for execution.")
    with tempfile.TemporaryDirectory(prefix="quality-agent-notebook-") as temp_dir:
        temp_root = Path(temp_dir) / "project"
        copied_files = _copy_project_for_execution(bundle.project_path, temp_root, options.copy_limit_mb)
        notebook_copy = _copied_notebook_path(bundle.project_path, bundle.notebook_path, temp_root)
        if not notebook_copy.exists():
            notebook_copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(bundle.notebook_path, notebook_copy)
            copied_files += 1
        result = _execute_notebook_copy(notebook_copy, options.timeout_seconds, deps)
        return ExecutionResult(
            status="passed",
            duration_seconds=result.duration_seconds,
            executed_cell_count=result.executed_cell_count,
            kernel_name=result.kernel_name,
        )


def _copy_project_for_execution(project_path: Path, destination: Path, copy_limit_mb: float) -> int:
    files = list(_iter_copyable_files(project_path))
    total_bytes = sum(path.stat().st_size for path in files)
    limit_bytes = int(copy_limit_mb * 1024 * 1024)
    if total_bytes > limit_bytes:
        raise NotebookCopyLimitExceeded(
            f"Copyable project files total {total_bytes} bytes, above the configured limit of {limit_bytes} bytes."
        )
    copied = 0
    for source in files:
        relative = source.relative_to(project_path)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied += 1
    return copied


def _iter_copyable_files(project_path: Path) -> List[Path]:
    files: List[Path] = []
    for root, dirnames, filenames in os.walk(project_path):
        dirnames[:] = [
            dirname
            for dirname in dirnames
            if dirname not in EXCLUDED_COPY_DIRS and not dirname.startswith(".")
        ]
        root_path = Path(root)
        for filename in filenames:
            source = root_path / filename
            if source.is_symlink() or not source.is_file():
                continue
            files.append(source)
    return files


def _copied_notebook_path(project_path: Path, notebook_path: Path, temp_root: Path) -> Path:
    try:
        return temp_root / notebook_path.relative_to(project_path)
    except ValueError:
        return temp_root / notebook_path.name


def _execute_notebook_copy(
    notebook_path: Path,
    timeout_seconds: float,
    deps: ExecutionDependencies,
) -> ExecutionResult:
    started = time.perf_counter()
    try:
        notebook = deps.nbformat.read(str(notebook_path), as_version=4)
        kernel_name = notebook.get("metadata", {}).get("kernelspec", {}).get("name")
        nbclient_timeout = max(1, int(round(timeout_seconds)))
        client = deps.notebook_client(
            notebook,
            timeout=nbclient_timeout,
            kernel_name=kernel_name or None,
            resources={"metadata": {"path": str(notebook_path.parent)}},
        )
        runtime_dir = notebook_path.parent / ".quality_agent_runtime"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        with _temporary_environment(
            {
                "IPYTHONDIR": str(runtime_dir / "ipython"),
                "JUPYTER_CONFIG_DIR": str(runtime_dir / "jupyter_config"),
                "JUPYTER_RUNTIME_DIR": str(runtime_dir / "jupyter_runtime"),
                "MPLCONFIGDIR": str(runtime_dir / "matplotlib"),
            }
        ):
            client.execute()
    except deps.cell_timeout_error as exc:
        raise NotebookExecutionTimeout(f"Notebook execution exceeded {timeout_seconds} seconds: {exc}") from exc
    except deps.cell_execution_error as exc:
        raise NotebookExecutionFailed(str(exc)) from exc
    except TimeoutError as exc:
        raise NotebookExecutionTimeout(f"Notebook execution exceeded {timeout_seconds} seconds: {exc}") from exc
    except PermissionError as exc:
        raise NotebookExecutionUnavailable(f"{type(exc).__name__}: {exc}") from exc
    except Exception as exc:
        raise NotebookExecutionUnavailable(f"{type(exc).__name__}: {exc}") from exc

    executed_cells = sum(
        1
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") == "code" and cell.get("execution_count") is not None
    )
    return ExecutionResult(
        status="passed",
        duration_seconds=time.perf_counter() - started,
        executed_cell_count=executed_cells,
        kernel_name=kernel_name,
    )


@contextmanager
def _temporary_environment(values: Dict[str, str]) -> Iterator[None]:
    old_values = {key: os.environ.get(key) for key in values}
    for path in values.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    try:
        os.environ.update(values)
        yield
    finally:
        for key, old_value in old_values.items():
            if old_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_value
