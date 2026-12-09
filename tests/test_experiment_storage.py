"""Unit tests for unique run directories, CSV streaming, and metadata persistence."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import pytest

from src.experiment.config import ExperimentConfig, resolve_experiment_config
from src.experiment.storage import (
    METRICS_COLUMNS,
    ExperimentRunStorage,
    allocate_unique_run_dir,
    sanitize_run_name,
)
from src.simulation.engine import Simulation


class TestExperimentStorage:
    """Tests for non-overwriting run folders, CSV columns, and metadata writes."""

    def test_sanitize_and_unique_directory_allocation_never_overwrites(
        self, tmp_path: Path
    ) -> None:
        assert sanitize_run_name("  My Exp / #1!  ") == "My_Exp_1"
        assert sanitize_run_name("///") == "experiment"

        fixed_ts = datetime(2026, 12, 9, 19, 30, 0, tzinfo=timezone.utc)
        d1 = allocate_unique_run_dir(
            tmp_path, "Baseline Run", 42, timestamp=fixed_ts
        )
        d2 = allocate_unique_run_dir(
            tmp_path, "Baseline Run", 42, timestamp=fixed_ts
        )
        d3 = allocate_unique_run_dir(
            tmp_path, "Baseline Run", 42, timestamp=fixed_ts
        )

        assert d1 != d2 != d3
        assert d1.is_dir() and d2.is_dir() and d3.is_dir()
        assert d1.name == "20261209_193000_Baseline_Run_seed42"
        assert d2.name.endswith("_001")
        assert d3.name.endswith("_002")

    def test_csv_streaming_deduplication_and_metadata_writes(
        self, tmp_path: Path
    ) -> None:
        cfg = resolve_experiment_config(ExperimentConfig(name="storage_test"), seed=11)
        run_dir = allocate_unique_run_dir(tmp_path, cfg.name, 11)
        storage = ExperimentRunStorage(run_dir, cfg, resolved_seed=11)

        with pytest.raises(RuntimeError):
            storage.record_stats(Simulation(cfg.simulation).snapshot())

        storage.initialize()
        assert (run_dir / "config.json").is_file()
        meta_init = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        assert meta_init["status"] == "running"
        assert meta_init["resolved_seed"] == 11

        sim = Simulation(cfg.simulation)
        s0 = sim.snapshot()
        assert storage.record_stats(s0) is True
        # Duplicate step index must be ignored safely
        assert storage.record_stats(s0) is False

        s1 = sim.step()
        assert storage.record_stats(s1) is True
        storage.flush()
        storage.write_metadata(
            status="completed",
            steps_executed=1,
            elapsed_wall_seconds=0.05,
            extinction_reached=False,
            extinction_step=None,
        )
        storage.write_summary({"status": "completed", "steps_executed": 1})
        with pytest.raises(ValueError):
            storage.write_metadata(
                status="unknown",
                steps_executed=1,
                elapsed_wall_seconds=0.0,
                extinction_reached=False,
                extinction_step=None,
            )
        storage.close()
        assert storage.state == "closed"
        assert storage.is_closed is True

        with (run_dir / "metrics.csv").open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))

        assert tuple(rows[0]) == METRICS_COLUMNS
        assert len(rows) == 3  # header + step 0 + step 1
        assert int(rows[1][0]) == 0
        assert int(rows[2][0]) == 1

        meta_done = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        assert meta_done["status"] == "completed"
        assert meta_done["recorded_rows"] == 2

        # Re-initializing a closed storage instance is rejected cleanly
        with pytest.raises(RuntimeError, match="Cannot initialize storage"):
            storage.initialize()

    @pytest.mark.parametrize(
        "existing_name, sentinel",
        [
            ("config.json", '{"sentinel": true}\n'),
            ("metadata.json", '{"status": "completed"}\n'),
            ("metrics.csv", "step,time\n0,0.0\n"),
            ("summary.json", '{"final_population": 12}\n'),
        ],
    )
    def test_initialize_refuses_to_overwrite_existing_artifacts(
        self, tmp_path: Path, existing_name: str, sentinel: str
    ) -> None:
        cfg = resolve_experiment_config(ExperimentConfig(name="protected"), seed=7)
        target_dir = tmp_path / "existing_run"
        target_dir.mkdir()
        artifact = target_dir / existing_name
        artifact.write_text(sentinel, encoding="utf-8")

        storage = ExperimentRunStorage(target_dir, cfg, resolved_seed=7)
        with pytest.raises(FileExistsError):
            storage.initialize()

        # Existing file contents remain completely untouched
        assert artifact.read_text(encoding="utf-8") == sentinel

    def test_lifecycle_rejects_writes_before_init_and_after_close(
        self, tmp_path: Path
    ) -> None:
        cfg = resolve_experiment_config(ExperimentConfig(name="lifecycle"), seed=12)
        run_dir = allocate_unique_run_dir(tmp_path, cfg.name, 12)
        storage = ExperimentRunStorage(run_dir, cfg, resolved_seed=12)
        stats = Simulation(cfg.simulation).snapshot()

        assert storage.state == "uninitialized"
        assert storage.is_closed is False

        # Before initialization: all metric, metadata (including failed), flush, summary writes fail
        with pytest.raises(RuntimeError):
            storage.record_stats(stats)
        with pytest.raises(RuntimeError):
            storage.flush()
        with pytest.raises(RuntimeError):
            storage.write_summary({"status": "completed"})
        for status in ("running", "completed", "failed"):
            with pytest.raises(RuntimeError):
                storage.write_metadata(
                    status=status,
                    steps_executed=0,
                    elapsed_wall_seconds=0.0,
                    extinction_reached=False,
                    extinction_step=None,
                )
        assert not (run_dir / "metadata.json").exists()
        assert not (run_dir / "metrics.csv").exists()

        storage.initialize()
        assert storage.state == "open"
        assert storage.record_stats(stats) is True
        storage.flush()

        # Repeated initialization while open fails safely without truncating CSV
        with pytest.raises(RuntimeError):
            storage.initialize()

        # Repeated close calls are safe and idempotent
        storage.close()
        storage.close()
        assert storage.state == "closed"
        assert storage.is_closed is True

        # After close: all writes (including metadata) are rejected
        with pytest.raises(RuntimeError):
            storage.record_stats(stats)
        with pytest.raises(RuntimeError):
            storage.flush()
        with pytest.raises(RuntimeError):
            storage.write_summary({"status": "completed"})
        for status in ("completed", "failed"):
            with pytest.raises(RuntimeError):
                storage.write_metadata(
                    status=status,
                    steps_executed=0,
                    elapsed_wall_seconds=0.0,
                    extinction_reached=False,
                    extinction_step=None,
                )

    def test_partial_initialization_failure_allows_failed_metadata_and_cleanup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = resolve_experiment_config(ExperimentConfig(name="partial_init"), seed=15)
        run_dir = allocate_unique_run_dir(tmp_path, cfg.name, 15)
        storage = ExperimentRunStorage(run_dir, cfg, resolved_seed=15)
        stats = Simulation(cfg.simulation).snapshot()

        # Simulate failure during initialize() after config/metadata/metrics.csv open
        def failing_writerow(_row: object) -> None:
            raise OSError("Simulated CSV header write failure")

        monkeypatch.setattr(csv, "writer", lambda _handle: type(
            "_BrokenWriter",
            (),
            {"writerow": staticmethod(failing_writerow)},
        )())

        with pytest.raises(OSError, match="Simulated CSV header write failure"):
            storage.initialize()

        assert storage.state == "initializing"
        assert storage._csv_file is not None

        # Normal writes remain disallowed after partial init
        with pytest.raises(RuntimeError):
            storage.record_stats(stats)
        with pytest.raises(RuntimeError):
            storage.write_summary({"status": "failed"})
        with pytest.raises(RuntimeError):
            storage.write_metadata(
                status="completed",
                steps_executed=0,
                elapsed_wall_seconds=0.0,
                extinction_reached=False,
                extinction_step=None,
            )
        with pytest.raises(RuntimeError):
            storage.initialize()

        # Writing failure metadata is explicitly preserved during partial initialization
        meta_path = storage.write_metadata(
            status="failed",
            steps_executed=0,
            elapsed_wall_seconds=0.01,
            extinction_reached=False,
            extinction_step=None,
            error_type="OSError",
            error_message="Simulated CSV header write failure",
        )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["status"] == "failed"
        assert meta["error_type"] == "OSError"

        # Cleanup closes open handle idempotently and blocks later writes
        storage.close()
        storage.close()
        assert storage._csv_file is None
        assert storage.state == "closed"

        # Verify file handle lock is released on Windows
        renamed = run_dir / "metrics_after_close.csv"
        (run_dir / "metrics.csv").replace(renamed)
        assert renamed.is_file()

        with pytest.raises(RuntimeError):
            storage.write_metadata(
                status="failed",
                steps_executed=0,
                elapsed_wall_seconds=0.02,
                extinction_reached=False,
                extinction_step=None,
            )

    def test_close_before_initialize_is_idempotent_and_blocks_later_init(
        self, tmp_path: Path
    ) -> None:
        cfg = resolve_experiment_config(ExperimentConfig(name="close_early"), seed=18)
        run_dir = allocate_unique_run_dir(tmp_path, cfg.name, 18)
        storage = ExperimentRunStorage(run_dir, cfg, resolved_seed=18)

        storage.close()
        storage.close()
        assert storage.state == "closed"
        assert storage.is_closed is True

        with pytest.raises(RuntimeError):
            storage.initialize()
