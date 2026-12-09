"""Headless single-experiment runner with cancellation, progress, and failure safety."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import threading
import time
from typing import Any

from src.agents.controllers import BehaviorController
from src.experiment.config import (
    ExperimentConfig,
    resolve_experiment_config,
)
from src.experiment.storage import (
    ExperimentRunStorage,
    allocate_unique_run_dir,
)
from src.simulation.engine import Simulation, SimulationStats


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__}."
        )
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}.")
    return value


class CancellationToken:
    """Thread-safe cooperative stop signal for cancelling running experiments."""

    def __init__(self) -> None:
        self._event: threading.Event = threading.Event()

    def cancel(self) -> None:
        """Signal cancellation to any experiment observing this token."""
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        """Return whether cancellation has been requested."""
        return self._event.is_set()


@dataclass(frozen=True, slots=True)
class RunProgress:
    """Progress snapshot reported during headless experiment execution."""

    step: int
    total_steps: int
    time: float
    population_size: int
    total_resources: float
    elapsed_seconds: float


type ProgressCallback = Callable[[RunProgress], None]


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    """Immutable result descriptor returned after an experiment finishes or stops."""

    run_id: str
    output_dir: Path
    config: ExperimentConfig
    resolved_seed: int
    status: str
    steps_executed: int
    recorded_rows: int
    final_stats: SimulationStats
    summary: dict[str, Any]
    elapsed_seconds: float


def _build_summary(
    *,
    run_id: str,
    status: str,
    resolved_seed: int,
    planned_steps: int,
    steps_executed: int,
    recorded_rows: int,
    elapsed_wall_seconds: float,
    initial_stats: SimulationStats,
    final_stats: SimulationStats,
    peak_population: int,
    min_population: int,
    extinction_reached: bool,
    extinction_step: int | None,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "status": status,
        "resolved_seed": resolved_seed,
        "planned_steps": planned_steps,
        "steps_executed": steps_executed,
        "recorded_rows": recorded_rows,
        "elapsed_wall_seconds": elapsed_wall_seconds,
        "final_time": final_stats.time,
        "initial_population": initial_stats.population.size,
        "final_population": final_stats.population.size,
        "peak_population": peak_population,
        "min_population": min_population,
        "survived": final_stats.population.size > 0,
        "extinction_reached": extinction_reached,
        "extinction_step": extinction_step,
        "total_births": final_stats.population.total_births,
        "total_deaths": final_stats.population.total_deaths,
        "initial_total_resources": initial_stats.total_resources,
        "final_total_resources": final_stats.total_resources,
        "total_capacity": final_stats.total_capacity,
        "final_average_energy": final_stats.population.average_energy,
        "final_average_age": final_stats.population.average_age,
    }


class ExperimentRunner:
    """Executes single headless EvoSphere experiments using ``Simulation``."""

    def run(
        self,
        config: ExperimentConfig,
        *,
        output_root: str | os.PathLike[str] = "experiments",
        controller_factory: Callable[[], BehaviorController] | None = None,
        progress_callback: ProgressCallback | None = None,
        progress_interval: int = 1,
        cancel_token: CancellationToken | None = None,
    ) -> ExperimentResult:
        """Run one validated experiment headlessly and persist results to disk.

        Raises:
            TypeError: If arguments have invalid types.
            ValueError: If numeric arguments or paths are invalid.
            BaseException: Re-raises any execution exception after preserving
                partial CSV data and updating metadata/summary status to ``"failed"``.
        """
        if not isinstance(config, ExperimentConfig):
            raise TypeError(
                "config must be an ExperimentConfig instance, "
                f"got {type(config).__name__}."
            )
        if not isinstance(output_root, (str, os.PathLike)):
            raise TypeError(
                "output_root must be a path or string, "
                f"got {type(output_root).__name__}."
            )
        if controller_factory is not None and not callable(controller_factory):
            raise TypeError("controller_factory must be callable or None.")
        if progress_callback is not None and not callable(progress_callback):
            raise TypeError("progress_callback must be callable or None.")
        interval = _validate_positive_int(progress_interval, "progress_interval")
        if cancel_token is not None and not isinstance(
            cancel_token, CancellationToken
        ):
            raise TypeError(
                "cancel_token must be a CancellationToken or None, "
                f"got {type(cancel_token).__name__}."
            )

        resolved_config = resolve_experiment_config(config)
        resolved_seed = resolved_config.simulation.seed
        assert resolved_seed is not None

        run_dir = allocate_unique_run_dir(
            output_root, resolved_config.name, resolved_seed
        )
        storage = ExperimentRunStorage(run_dir, resolved_config, resolved_seed)

        planned_steps = resolved_config.effective_num_steps
        record_interval = resolved_config.record_interval
        start_perf = time.perf_counter()

        initial_stats: SimulationStats | None = None
        last_stats: SimulationStats | None = None
        peak_population = 0
        min_population = 0
        extinction_reached = False
        extinction_step: int | None = None
        last_progress_step: int | None = None
        status = "completed"
        failed = False

        try:
            storage.initialize()
            controller = (
                None if controller_factory is None else controller_factory()
            )
            sim = Simulation(
                resolved_config.simulation,
                controller=controller,
                patches=resolved_config.patches,
                record_history=resolved_config.record_history,
            )

            initial_stats = sim.snapshot()
            last_stats = initial_stats
            peak_population = initial_stats.population.size
            min_population = initial_stats.population.size
            if initial_stats.population.size == 0:
                extinction_reached = True
                extinction_step = 0

            storage.record_stats(initial_stats)

            for _ in range(planned_steps):
                if cancel_token is not None and cancel_token.is_cancelled:
                    status = "stopped"
                    break
                if resolved_config.stop_on_extinction and extinction_reached:
                    break

                last_stats = sim.step()
                pop_size = last_stats.population.size
                if pop_size > peak_population:
                    peak_population = pop_size
                if pop_size < min_population:
                    min_population = pop_size
                if pop_size == 0 and not extinction_reached:
                    extinction_reached = True
                    extinction_step = last_stats.step_index

                if last_stats.step_index % record_interval == 0:
                    storage.record_stats(last_stats)

                if (
                    progress_callback is not None
                    and last_stats.step_index % interval == 0
                ):
                    progress_callback(
                        RunProgress(
                            step=last_stats.step_index,
                            total_steps=planned_steps,
                            time=last_stats.time,
                            population_size=pop_size,
                            total_resources=last_stats.total_resources,
                            elapsed_seconds=time.perf_counter() - start_perf,
                        )
                    )
                    last_progress_step = last_stats.step_index

            # Always record the final state even when final step != k * record_interval
            storage.record_stats(last_stats)
            storage.flush()

            elapsed_seconds = time.perf_counter() - start_perf
            if (
                progress_callback is not None
                and last_progress_step != last_stats.step_index
            ):
                progress_callback(
                    RunProgress(
                        step=last_stats.step_index,
                        total_steps=planned_steps,
                        time=last_stats.time,
                        population_size=last_stats.population.size,
                        total_resources=last_stats.total_resources,
                        elapsed_seconds=elapsed_seconds,
                    )
                )

            summary = _build_summary(
                run_id=storage.run_id,
                status=status,
                resolved_seed=resolved_seed,
                planned_steps=planned_steps,
                steps_executed=last_stats.step_index,
                recorded_rows=storage.recorded_rows,
                elapsed_wall_seconds=elapsed_seconds,
                initial_stats=initial_stats,
                final_stats=last_stats,
                peak_population=peak_population,
                min_population=min_population,
                extinction_reached=extinction_reached,
                extinction_step=extinction_step,
            )
            storage.write_summary(summary)
            storage.write_metadata(
                status=status,
                steps_executed=last_stats.step_index,
                elapsed_wall_seconds=elapsed_seconds,
                extinction_reached=extinction_reached,
                extinction_step=extinction_step,
            )
            return ExperimentResult(
                run_id=storage.run_id,
                output_dir=storage.run_dir,
                config=resolved_config,
                resolved_seed=resolved_seed,
                status=status,
                steps_executed=last_stats.step_index,
                recorded_rows=storage.recorded_rows,
                final_stats=last_stats,
                summary=summary,
                elapsed_seconds=elapsed_seconds,
            )
        except BaseException as exc:
            failed = True
            elapsed_seconds = time.perf_counter() - start_perf
            steps_done = 0 if last_stats is None else last_stats.step_index
            if last_stats is not None:
                try:
                    storage.record_stats(last_stats)
                    storage.flush()
                except Exception:
                    pass
                if initial_stats is not None:
                    try:
                        partial_summary = _build_summary(
                            run_id=storage.run_id,
                            status="failed",
                            resolved_seed=resolved_seed,
                            planned_steps=planned_steps,
                            steps_executed=steps_done,
                            recorded_rows=storage.recorded_rows,
                            elapsed_wall_seconds=elapsed_seconds,
                            initial_stats=initial_stats,
                            final_stats=last_stats,
                            peak_population=peak_population,
                            min_population=min_population,
                            extinction_reached=extinction_reached,
                            extinction_step=extinction_step,
                        )
                        storage.write_summary(partial_summary)
                    except Exception:
                        pass
            try:
                storage.write_metadata(
                    status="failed",
                    steps_executed=steps_done,
                    elapsed_wall_seconds=elapsed_seconds,
                    extinction_reached=extinction_reached,
                    extinction_step=extinction_step,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
            except Exception:
                pass
            raise
        finally:
            if failed:
                try:
                    storage.close()
                except Exception:
                    pass
            else:
                storage.close()
