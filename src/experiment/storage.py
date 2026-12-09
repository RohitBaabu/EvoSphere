"""Unique run directory allocation, JSON metadata/summaries, and CSV streaming."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import IO, Any

from src.experiment.config import ExperimentConfig, experiment_config_to_dict
from src.simulation.engine import SimulationStats

METRICS_COLUMNS: tuple[str, ...] = (
    "step",
    "time",
    "population_size",
    "births",
    "deaths",
    "total_births",
    "total_deaths",
    "average_energy",
    "average_age",
    "total_resources",
    "total_capacity",
)

VALID_RUN_STATUSES: frozenset[str] = frozenset(
    {"running", "completed", "stopped", "failed"}
)
VALID_STORAGE_STATES: frozenset[str] = frozenset(
    {"uninitialized", "initializing", "open", "closed"}
)


def sanitize_run_name(name: str) -> str:
    """Convert an experiment name into a filesystem-safe directory slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return cleaned or "experiment"


def allocate_unique_run_dir(
    output_root: str | Path,
    name: str,
    seed: int,
    *,
    timestamp: datetime | None = None,
) -> Path:
    """Create and return a new unique run directory without overwriting existing runs."""
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)

    ts = datetime.now(timezone.utc) if timestamp is None else timestamp
    ts_str = ts.strftime("%Y%m%d_%H%M%S")
    slug = sanitize_run_name(name)
    base_name = f"{ts_str}_{slug}_seed{seed}"

    candidate = root / base_name
    counter = 1
    while True:
        try:
            candidate.mkdir(parents=False, exist_ok=False)
            return candidate
        except FileExistsError:
            candidate = root / f"{base_name}_{counter:03d}"
            counter += 1


def _write_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    """Create and write a JSON file using exclusive ``"x"`` mode without overwriting."""
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` to ``path`` atomically via a temporary sibling file."""
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


class ExperimentRunStorage:
    """Manages disk artifacts (`config.json`, `metadata.json`, `metrics.csv`, `summary.json`).

    Lifecycle states:
        ``uninitialized`` -> ``initializing`` -> ``open`` -> ``closed``.
    Normal writes (``record_stats``, ``flush``, ``write_summary``, and non-failure
    ``write_metadata``) require state ``"open"``. If ``initialize()`` fails
    partway (state ``"initializing"``), ``write_metadata(status="failed", ...)``
    is permitted until ``close()`` transitions the instance to ``"closed"``. Once
    ``"closed"``, all writes are rejected and repeated ``close()`` calls are
    safe no-ops.
    """

    def __init__(
        self,
        run_dir: Path,
        config: ExperimentConfig,
        resolved_seed: int,
    ) -> None:
        if not isinstance(run_dir, Path):
            raise TypeError(
                f"run_dir must be a Path, got {type(run_dir).__name__}."
            )
        if not isinstance(config, ExperimentConfig):
            raise TypeError(
                f"config must be an ExperimentConfig, got {type(config).__name__}."
            )

        self._run_dir: Path = run_dir
        self._config: ExperimentConfig = config
        self._resolved_seed: int = resolved_seed
        self._started_at_utc: str = datetime.now(timezone.utc).isoformat()
        self._metrics_path: Path = run_dir / "metrics.csv"
        self._metadata_path: Path = run_dir / "metadata.json"
        self._summary_path: Path = run_dir / "summary.json"
        self._config_path: Path = run_dir / "config.json"

        self._csv_file: IO[str] | None = None
        self._csv_writer: Any = None
        self._state: str = "uninitialized"
        self._recorded_rows: int = 0
        self._last_recorded_step: int | None = None

    @property
    def run_dir(self) -> Path:
        """Return the directory storing artifacts for this run."""
        return self._run_dir

    @property
    def run_id(self) -> str:
        """Return the unique identifier (directory name) of this run."""
        return self._run_dir.name

    @property
    def recorded_rows(self) -> int:
        """Return the number of data rows written to ``metrics.csv``."""
        return self._recorded_rows

    @property
    def last_recorded_step(self) -> int | None:
        """Return the step index of the most recent CSV row, or ``None``."""
        return self._last_recorded_step

    @property
    def state(self) -> str:
        """Return current storage lifecycle state."""
        return self._state

    @property
    def is_closed(self) -> bool:
        """Return whether this storage instance has been closed."""
        return self._state == "closed"

    def _require_open(self, operation: str) -> None:
        """Verify that storage is actively open before performing a normal write."""
        if self._state != "open":
            raise RuntimeError(
                f"Cannot {operation} when storage state is {self._state!r} "
                "(expected 'open')."
            )

    def initialize(self) -> None:
        """Create ``config.json``, initial ``metadata.json``, and ``metrics.csv`` safely.

        Refuses to overwrite existing experiment artifacts or re-initialize once
        initialization has begun.
        """
        if self._state != "uninitialized":
            raise RuntimeError(
                f"Cannot initialize storage from state {self._state!r}; "
                "storage has already been initialized or closed."
            )

        for artifact in (
            self._config_path,
            self._metadata_path,
            self._metrics_path,
            self._summary_path,
        ):
            if artifact.exists():
                raise FileExistsError(
                    f"Refusing to overwrite existing experiment artifact: {artifact}."
                )

        self._run_dir.mkdir(parents=True, exist_ok=True)
        self._state = "initializing"

        _write_json_exclusive(
            self._config_path, experiment_config_to_dict(self._config)
        )
        initial_metadata = self._build_metadata_payload(
            status="running",
            steps_executed=0,
            elapsed_wall_seconds=0.0,
            extinction_reached=False,
            extinction_step=None,
        )
        _write_json_exclusive(self._metadata_path, initial_metadata)

        self._csv_file = self._metrics_path.open(
            "x", encoding="utf-8", newline=""
        )
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(METRICS_COLUMNS)
        self._csv_file.flush()
        self._state = "open"

    def record_stats(self, stats: SimulationStats) -> bool:
        """Append one ``SimulationStats`` row to ``metrics.csv`` if not yet recorded."""
        self._require_open("record metrics")
        if self._csv_writer is None or self._csv_file is None:
            raise RuntimeError("Storage metrics writer is not open.")
        if (
            self._last_recorded_step is not None
            and stats.step_index <= self._last_recorded_step
        ):
            return False

        pop = stats.population
        self._csv_writer.writerow(
            (
                stats.step_index,
                stats.time,
                pop.size,
                pop.births,
                pop.deaths,
                pop.total_births,
                pop.total_deaths,
                pop.average_energy,
                pop.average_age,
                stats.total_resources,
                stats.total_capacity,
            )
        )
        self._last_recorded_step = stats.step_index
        self._recorded_rows += 1
        return True

    def flush(self) -> None:
        """Flush buffered CSV rows to disk when storage is open."""
        self._require_open("flush metrics")
        if self._csv_file is not None and not self._csv_file.closed:
            self._csv_file.flush()

    def _build_metadata_payload(
        self,
        *,
        status: str,
        steps_executed: int,
        elapsed_wall_seconds: float,
        extinction_reached: bool,
        extinction_step: int | None,
        error_type: str | None = None,
        error_message: str | None = None,
    ) -> dict[str, Any]:
        if status not in VALID_RUN_STATUSES:
            raise ValueError(
                f"Invalid run status {status!r}; expected one of "
                f"{sorted(VALID_RUN_STATUSES)}."
            )
        finished_at = (
            None if status == "running" else datetime.now(timezone.utc).isoformat()
        )
        return {
            "run_id": self.run_id,
            "name": self._config.name,
            "description": self._config.description,
            "tags": list(self._config.tags),
            "status": status,
            "resolved_seed": self._resolved_seed,
            "planned_steps": self._config.effective_num_steps,
            "steps_executed": steps_executed,
            "recorded_rows": self._recorded_rows,
            "record_interval": self._config.record_interval,
            "stop_on_extinction": self._config.stop_on_extinction,
            "extinction_reached": extinction_reached,
            "extinction_step": extinction_step,
            "started_at_utc": self._started_at_utc,
            "finished_at_utc": finished_at,
            "elapsed_wall_seconds": elapsed_wall_seconds,
            "error_type": error_type,
            "error_message": error_message,
        }

    def write_metadata(
        self,
        *,
        status: str,
        steps_executed: int,
        elapsed_wall_seconds: float,
        extinction_reached: bool,
        extinction_step: int | None,
        error_type: str | None = None,
        error_message: str | None = None,
    ) -> Path:
        """Atomically write ``metadata.json`` with current execution status.

        Permitted when storage is ``"open"``, or when ``status == "failed"``
        following partial initialization (state ``"initializing"``). Rejected when
        ``"uninitialized"`` or ``"closed"``.
        """
        if self._state == "open":
            pass
        elif self._state == "initializing" and status == "failed":
            pass
        else:
            raise RuntimeError(
                f"Cannot write metadata with status={status!r} when storage state "
                f"is {self._state!r}."
            )
        payload = self._build_metadata_payload(
            status=status,
            steps_executed=steps_executed,
            elapsed_wall_seconds=elapsed_wall_seconds,
            extinction_reached=extinction_reached,
            extinction_step=extinction_step,
            error_type=error_type,
            error_message=error_message,
        )
        _write_json_atomic(self._metadata_path, payload)
        return self._metadata_path

    def write_summary(self, summary: dict[str, Any]) -> Path:
        """Atomically write ``summary.json`` with final run metrics."""
        self._require_open("write summary")
        _write_json_atomic(self._summary_path, summary)
        return self._summary_path

    def close(self) -> None:
        """Flush and close the CSV file handle idempotently, marking storage closed."""
        if self._state == "closed":
            return
        try:
            if self._csv_file is not None and not self._csv_file.closed:
                try:
                    self._csv_file.flush()
                finally:
                    self._csv_file.close()
        finally:
            self._csv_file = None
            self._csv_writer = None
            self._state = "closed"
