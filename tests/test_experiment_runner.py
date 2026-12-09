"""End-to-end tests for headless ExperimentRunner execution, cancellation, and failures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

from src.agents.controllers import ActionCommand, RandomController
from src.agents.organism import Organism, OrganismConfig
from src.agents.population import Population
from src.environment.resources import ResourceSystem
from src.environment.world import World
from src.experiment.config import ExperimentConfig, load_experiment_config
from src.experiment.runner import (
    CancellationToken,
    ExperimentRunner,
    RunProgress,
)
from src.simulation.engine import Simulation, SimulationConfig


class _FailingController(RandomController):
    """Test controller that raises on a specified compute_actions call."""

    def __init__(self, fail_on_call: int) -> None:
        super().__init__()
        self._fail_on_call = fail_on_call
        self._calls = 0

    def compute_actions(
        self,
        organisms: Sequence[Organism],
        world: World,
        resources: ResourceSystem,
        dt: float,
    ) -> Mapping[int, ActionCommand]:
        self._calls += 1
        if self._calls == self._fail_on_call:
            raise RuntimeError(f"Simulated controller failure at call {self._calls}.")
        return super().compute_actions(organisms, world, resources, dt)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class TestExperimentRunner:
    """Tests for reproducibility, recording intervals, cancellation, and failure handling."""

    def test_unseeded_run_records_seed_and_replays_identically(
        self, tmp_path: Path
    ) -> None:
        cfg = ExperimentConfig(
            name="reproducible_unseeded",
            simulation=SimulationConfig(initial_population=8, num_patches=4, seed=None),
            num_steps=15,
            record_history=False,
        )
        runner = ExperimentRunner()

        result1 = runner.run(cfg, output_root=tmp_path)
        assert result1.status == "completed"
        assert result1.steps_executed == 15
        assert result1.recorded_rows == 16  # steps 0..15
        assert isinstance(result1.resolved_seed, int)
        assert result1.config.simulation.seed == result1.resolved_seed
        assert result1.output_dir.is_dir()

        # Reload saved config.json and rerun -> must match metrics.csv identically
        reloaded_cfg = load_experiment_config(result1.output_dir / "config.json")
        assert reloaded_cfg.simulation.seed == result1.resolved_seed
        result2 = runner.run(reloaded_cfg, output_root=tmp_path)

        assert result1.output_dir != result2.output_dir
        assert (result1.output_dir / "metrics.csv").read_text(
            encoding="utf-8"
        ) == (result2.output_dir / "metrics.csv").read_text(encoding="utf-8")

        # Compare directly against standalone Simulation with identical resolved seed
        direct_sim = Simulation(result1.config.simulation, record_history=False)
        direct_final = direct_sim.run(15)[-1]
        assert direct_final == result1.final_stats
        assert direct_sim.history == ()

        summary = json.loads(
            (result1.output_dir / "summary.json").read_text(encoding="utf-8")
        )
        assert summary["resolved_seed"] == result1.resolved_seed
        assert summary["steps_executed"] == 15
        assert summary["final_population"] == result1.final_stats.population.size

    def test_final_metric_always_recorded_even_when_misaligned_with_interval(
        self, tmp_path: Path
    ) -> None:
        runner = ExperimentRunner()

        misaligned_cfg = ExperimentConfig(
            name="misaligned_interval",
            simulation=SimulationConfig(initial_population=5, seed=31),
            num_steps=13,
            record_interval=5,
        )
        res = runner.run(misaligned_cfg, output_root=tmp_path)
        rows = _read_csv_rows(res.output_dir / "metrics.csv")
        steps = [int(r["step"]) for r in rows]
        assert steps == [0, 5, 10, 13]
        assert res.recorded_rows == 4

        # Aligned endpoint must not emit a duplicate row for step 10
        aligned_cfg = ExperimentConfig(
            name="aligned_interval",
            simulation=SimulationConfig(initial_population=5, seed=31),
            num_steps=10,
            record_interval=5,
        )
        res_aligned = runner.run(aligned_cfg, output_root=tmp_path)
        aligned_steps = [
            int(r["step"])
            for r in _read_csv_rows(res_aligned.output_dir / "metrics.csv")
        ]
        assert aligned_steps == [0, 5, 10]
        assert res_aligned.recorded_rows == 3

    def test_stop_on_extinction_records_exact_extinction_step(
        self, tmp_path: Path
    ) -> None:
        starve_cfg = ExperimentConfig(
            name="starvation_test",
            simulation=SimulationConfig(
                initial_population=4,
                num_patches=0,
                baseline_capacity=0.0,
                initial_energy=2.0,
                organism_config=OrganismConfig(
                    max_energy=10.0,
                    initial_energy=2.0,
                    basal_metabolism=1.0,
                    movement_cost_rate=0.0,
                    reproduction_threshold=9.0,
                ),
                seed=19,
            ),
            num_steps=50,
            stop_on_extinction=True,
            record_interval=5,
        )
        res = ExperimentRunner().run(starve_cfg, output_root=tmp_path)

        assert res.status == "completed"
        assert res.summary["extinction_reached"] is True
        assert res.summary["extinction_step"] == 2
        assert res.steps_executed == 2
        assert res.summary["survived"] is False

        steps = [
            int(r["step"]) for r in _read_csv_rows(res.output_dir / "metrics.csv")
        ]
        assert steps == [0, 2]

        # Zero-founder initial extinction stops cleanly at step 0
        zero_cfg = ExperimentConfig(
            name="empty_world",
            simulation=SimulationConfig(initial_population=0, seed=3),
            num_steps=10,
            stop_on_extinction=True,
        )
        zero_res = ExperimentRunner().run(zero_cfg, output_root=tmp_path)
        assert zero_res.steps_executed == 0
        assert zero_res.summary["extinction_step"] == 0
        assert zero_res.recorded_rows == 1

    def test_progress_callback_and_cooperative_cancellation(
        self, tmp_path: Path
    ) -> None:
        runner = ExperimentRunner()
        cfg = ExperimentConfig(
            name="cancellable_run",
            simulation=SimulationConfig(initial_population=5, seed=88),
            num_steps=20,
            record_interval=7,
        )
        token = CancellationToken()
        progress_log: list[RunProgress] = []

        def on_progress(p: RunProgress) -> None:
            progress_log.append(p)
            if p.step >= 5:
                token.cancel()

        res = runner.run(
            cfg,
            output_root=tmp_path,
            progress_callback=on_progress,
            progress_interval=3,
            cancel_token=token,
        )

        # Progress fires at step 3, step 6 (which triggers cancel before step 7).
        assert res.status == "stopped"
        assert res.steps_executed == 6
        assert [p.step for p in progress_log] == [3, 6]

        # Partial data preserved including final step 6 even with record_interval=7
        rows = _read_csv_rows(res.output_dir / "metrics.csv")
        assert [int(r["step"]) for r in rows] == [0, 6]

        meta = json.loads(
            (res.output_dir / "metadata.json").read_text(encoding="utf-8")
        )
        assert meta["status"] == "stopped"
        assert meta["steps_executed"] == 6

        # Pre-cancelled token exits cleanly at step 0
        pre_token = CancellationToken()
        pre_token.cancel()
        pre_res = runner.run(cfg, output_root=tmp_path, cancel_token=pre_token)
        assert pre_res.status == "stopped"
        assert pre_res.steps_executed == 0
        assert pre_res.recorded_rows == 1

    def test_failure_preserves_partial_csv_summary_and_records_exception(
        self, tmp_path: Path
    ) -> None:
        cfg = ExperimentConfig(
            name="failing_run",
            simulation=SimulationConfig(initial_population=4, seed=55),
            num_steps=20,
            record_interval=3,
        )
        runner = ExperimentRunner()

        with pytest.raises(RuntimeError, match="Simulated controller failure at call 5"):
            runner.run(
                cfg,
                output_root=tmp_path,
                controller_factory=lambda: _FailingController(fail_on_call=5),
            )

        run_dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
        assert len(run_dirs) == 1
        run_dir = run_dirs[0]

        meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        assert meta["status"] == "failed"
        assert meta["steps_executed"] == 4
        assert meta["error_type"] == "RuntimeError"
        assert "call 5" in meta["error_message"]

        rows = _read_csv_rows(run_dir / "metrics.csv")
        # Step 0, Step 3 (cadence), Step 4 (last valid completed step before failure at call 5)
        assert [int(r["step"]) for r in rows] == [0, 3, 4]

        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["status"] == "failed"
        assert summary["steps_executed"] == 4

    def test_runner_validation(self, tmp_path: Path) -> None:
        runner = ExperimentRunner()
        cfg = ExperimentConfig(num_steps=1)

        with pytest.raises(TypeError):
            runner.run("bad_cfg", output_root=tmp_path)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            runner.run(cfg, output_root=tmp_path, progress_interval=True)
        with pytest.raises(ValueError):
            runner.run(cfg, output_root=tmp_path, progress_interval=0)
        with pytest.raises(TypeError):
            runner.run(cfg, output_root=tmp_path, cancel_token="token")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            runner.run(cfg, output_root=tmp_path, controller_factory="fn")  # type: ignore[arg-type]

    def test_storage_init_failure_closes_handles_and_records_failed_metadata(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.experiment import runner as runner_mod

        cfg = ExperimentConfig(
            name="init_fail",
            simulation=SimulationConfig(initial_population=3, seed=17),
            num_steps=5,
        )

        # Simulate failure occurring partway through initialize(), after config.json,
        # metadata.json, and metrics.csv handle creation (e.g. header flush failure).
        created_storages: list[object] = []
        orig_storage_cls = runner_mod.ExperimentRunStorage

        class _PartialInitStorage(orig_storage_cls):  # type: ignore[misc]
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                created_storages.append(self)

            def initialize(self) -> None:
                super().initialize()
                raise OSError("Simulated disk failure right after CSV open")

        monkeypatch.setattr(runner_mod, "ExperimentRunStorage", _PartialInitStorage)

        with pytest.raises(
            OSError, match="Simulated disk failure right after CSV open"
        ):
            ExperimentRunner().run(cfg, output_root=tmp_path)

        assert len(created_storages) == 1
        storage_instance = created_storages[0]
        assert storage_instance._csv_file is None  # handle closed cleanly

        run_dir = storage_instance.run_dir
        meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        assert meta["status"] == "failed"
        assert meta["error_type"] == "OSError"
        assert "CSV open" in meta["error_message"]

        # Verify file lock is released so metrics.csv can be renamed/deleted on Windows
        metrics_file = run_dir / "metrics.csv"
        renamed = run_dir / "metrics_verified_closed.csv"
        metrics_file.replace(renamed)
        assert renamed.is_file()

    def test_cleanup_failure_does_not_mask_original_exception(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.experiment import runner as runner_mod

        cfg = ExperimentConfig(
            name="cleanup_fail",
            simulation=SimulationConfig(initial_population=3, seed=21),
            num_steps=5,
        )
        orig_storage_cls = runner_mod.ExperimentRunStorage

        class _BrokenCleanupStorage(orig_storage_cls):  # type: ignore[misc]
            def write_metadata(self, **kwargs):  # type: ignore[override]
                if kwargs.get("status") == "failed":
                    raise OSError("Simulated metadata write failure")
                return super().write_metadata(**kwargs)

            def close(self) -> None:
                super().close()
                raise OSError("Simulated close failure")

        monkeypatch.setattr(
            runner_mod, "ExperimentRunStorage", _BrokenCleanupStorage
        )

        with pytest.raises(RuntimeError, match="Simulated controller failure at call 2"):
            ExperimentRunner().run(
                cfg,
                output_root=tmp_path,
                controller_factory=lambda: _FailingController(fail_on_call=2),
            )

    def test_experiment_runs_headlessly_without_pygame_or_matplotlib(
        self, tmp_path: Path
    ) -> None:
        code = (
            "import sys; "
            "from src.experiment import ExperimentConfig, ExperimentRunner; "
            "from src.simulation.engine import SimulationConfig; "
            f"res = ExperimentRunner().run(ExperimentConfig(simulation=SimulationConfig(initial_population=4, seed=9), num_steps=5), output_root={str(tmp_path)!r}); "
            "assert res.status == 'completed'; "
            "assert 'pygame' not in sys.modules, 'pygame must not be imported'; "
            "assert 'matplotlib' not in sys.modules, 'matplotlib must not be imported'"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            check=True,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
