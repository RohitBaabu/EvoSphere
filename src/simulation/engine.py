"""Headless simulation engine coordinating environment, population, and control."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from numbers import Real

import numpy as np
from numpy.typing import NDArray

from src.agents.controllers import BehaviorController, RandomController
from src.agents.organism import OrganismConfig
from src.agents.population import Population, PopulationStats
from src.environment.resources import FoodPatch, ResourceSystem
from src.environment.world import World


def _validate_real(value: float, name: str) -> float:
    """Validate that ``value`` is a finite real number (excluding ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(
            f"{name} must be a real number, got {type(value).__name__}."
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return numeric


def _validate_positive(value: float, name: str) -> float:
    """Validate that ``value`` is a finite real number strictly greater than 0."""
    numeric = _validate_real(value, name)
    if numeric <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}.")
    return numeric


def _validate_non_negative(value: float, name: str) -> float:
    """Validate that ``value`` is a finite real number >= 0."""
    numeric = _validate_real(value, name)
    if numeric < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}.")
    return numeric


def _validate_non_negative_int(value: int, name: str) -> int:
    """Validate that ``value`` is a non-boolean integer >= 0."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__}."
        )
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}.")
    return value


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that ``value`` is a non-boolean integer >= 1."""
    numeric = _validate_non_negative_int(value, name)
    if numeric < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}.")
    return numeric


def _validate_seed(seed: int | None) -> int | None:
    """Validate an optional RNG seed as a non-boolean integer >= 0."""
    if seed is None:
        return None
    return _validate_non_negative_int(seed, "seed")


def _validate_positive_range(
    bounds: tuple[float, float], name: str
) -> tuple[float, float]:
    """Validate a ``(low, high)`` pair with ``0 < low <= high``."""
    if not isinstance(bounds, Sequence) or isinstance(
        bounds, (str, bytes, bytearray)
    ):
        raise TypeError(
            f"{name} must be a 2-element sequence, got {type(bounds).__name__}."
        )
    if len(bounds) != 2:
        raise ValueError(
            f"{name} must contain exactly 2 values, got {len(bounds)}."
        )
    low = _validate_positive(bounds[0], f"{name}[0]")
    high = _validate_positive(bounds[1], f"{name}[1]")
    if low > high:
        raise ValueError(
            f"{name} lower bound ({low}) must not exceed upper bound ({high})."
        )
    return (low, high)


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    """Immutable configuration for a reproducible ``Simulation`` experiment."""

    world_width: float = 100.0
    world_height: float = 100.0
    dt: float = 1.0
    cell_size: float = 1.0
    max_capacity: float = 100.0
    regeneration_rate: float = 0.05
    baseline_capacity: float = 0.0
    num_patches: int = 5
    patch_spread_range: tuple[float, float] = (5.0, 15.0)
    patch_peak_range: tuple[float, float] | None = None
    initial_resource_fill_ratio: float = 1.0
    initial_population: int = 20
    max_population: int | None = None
    organism_config: OrganismConfig = field(default_factory=OrganismConfig)
    initial_energy: float | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        world_width = _validate_positive(self.world_width, "world_width")
        world_height = _validate_positive(self.world_height, "world_height")
        dt = _validate_positive(self.dt, "dt")
        cell_size = _validate_positive(self.cell_size, "cell_size")
        max_capacity = _validate_positive(self.max_capacity, "max_capacity")
        regeneration_rate = _validate_non_negative(
            self.regeneration_rate, "regeneration_rate"
        )
        baseline_capacity = _validate_non_negative(
            self.baseline_capacity, "baseline_capacity"
        )
        if baseline_capacity > max_capacity:
            raise ValueError(
                f"baseline_capacity ({baseline_capacity}) cannot exceed "
                f"max_capacity ({max_capacity})."
            )

        num_patches = _validate_non_negative_int(self.num_patches, "num_patches")
        patch_spread_range = _validate_positive_range(
            self.patch_spread_range, "patch_spread_range"
        )
        patch_peak_range = (
            None
            if self.patch_peak_range is None
            else _validate_positive_range(
                self.patch_peak_range, "patch_peak_range"
            )
        )
        fill_ratio = _validate_non_negative(
            self.initial_resource_fill_ratio, "initial_resource_fill_ratio"
        )
        if fill_ratio > 1.0:
            raise ValueError(
                "initial_resource_fill_ratio must be in [0.0, 1.0], "
                f"got {fill_ratio}."
            )

        initial_population = _validate_non_negative_int(
            self.initial_population, "initial_population"
        )
        if self.max_population is None:
            max_population: int | None = None
        else:
            max_population = _validate_positive_int(
                self.max_population, "max_population"
            )
            if initial_population > max_population:
                raise ValueError(
                    f"initial_population ({initial_population}) cannot exceed "
                    f"max_population ({max_population})."
                )

        if not isinstance(self.organism_config, OrganismConfig):
            raise TypeError(
                "organism_config must be an OrganismConfig instance, "
                f"got {type(self.organism_config).__name__}."
            )

        if self.initial_energy is None:
            initial_energy: float | None = None
        else:
            initial_energy = _validate_positive(
                self.initial_energy, "initial_energy"
            )
            if initial_energy > self.organism_config.max_energy:
                raise ValueError(
                    f"initial_energy ({initial_energy}) cannot exceed "
                    f"organism_config.max_energy ({self.organism_config.max_energy})."
                )

        seed = _validate_seed(self.seed)

        object.__setattr__(self, "world_width", world_width)
        object.__setattr__(self, "world_height", world_height)
        object.__setattr__(self, "dt", dt)
        object.__setattr__(self, "cell_size", cell_size)
        object.__setattr__(self, "max_capacity", max_capacity)
        object.__setattr__(self, "regeneration_rate", regeneration_rate)
        object.__setattr__(self, "baseline_capacity", baseline_capacity)
        object.__setattr__(self, "num_patches", num_patches)
        object.__setattr__(self, "patch_spread_range", patch_spread_range)
        object.__setattr__(self, "patch_peak_range", patch_peak_range)
        object.__setattr__(self, "initial_resource_fill_ratio", fill_ratio)
        object.__setattr__(self, "initial_population", initial_population)
        object.__setattr__(self, "max_population", max_population)
        object.__setattr__(self, "initial_energy", initial_energy)
        object.__setattr__(self, "seed", seed)


@dataclass(frozen=True, slots=True)
class SimulationStats:
    """Immutable per-step simulation metrics snapshot."""

    step_index: int
    time: float
    population: PopulationStats
    total_resources: float
    total_capacity: float


@dataclass(frozen=True, slots=True)
class OrganismRenderState:
    """Immutable read-only organism record exposed for visualization."""

    id: int
    x: float
    y: float
    heading: float
    speed: float
    energy: float
    max_energy: float
    age: float


@dataclass(frozen=True, slots=True)
class RenderSnapshot:
    """Immutable read-only snapshot of simulation state for rendering."""

    world_dimensions: tuple[float, float]
    resource_grid: NDArray[np.float64]
    capacity_grid: NDArray[np.float64]
    organisms: tuple[OrganismRenderState, ...]
    stats: SimulationStats
    paused: bool


class Simulation:
    """Headless simulation engine coordinating World, ResourceSystem, Population, and Control.

    Derives independent NumPy RNG streams via ``SeedSequence.spawn`` from the
    master seed so environment generation, population processing order, behavior
    control, and founder placement remain isolated and reproducible.
    """

    def __init__(
        self,
        config: SimulationConfig | None = None,
        *,
        controller: BehaviorController | None = None,
        patches: Sequence[FoodPatch] | None = None,
        record_history: bool = True,
    ) -> None:
        """Initialize the simulation engine and its subsystems.

        Args:
            config: Optional ``SimulationConfig``. Defaults to ``SimulationConfig()``.
            controller: Optional ``BehaviorController`` implementation. Defaults
                to a ``RandomController`` fed by a dedicated spawned RNG stream.
            patches: Optional explicit ``FoodPatch`` sequence overriding random
                patch generation across initialization and ``reset()``.
            record_history: Whether to retain per-step ``SimulationStats`` and
                ``PopulationStats`` in memory (defaults to ``True``). Set
                ``False`` for long headless runs using external CSV streaming.

        Raises:
            TypeError: If ``config``, ``controller``, ``patches``, or
                ``record_history`` has an invalid type.
            ValueError: If configuration or patch parameters are invalid.
        """
        if config is None:
            resolved_config = SimulationConfig()
        elif isinstance(config, SimulationConfig):
            resolved_config = config
        else:
            raise TypeError(
                "config must be a SimulationConfig or None, "
                f"got {type(config).__name__}."
            )

        if controller is not None and not isinstance(
            controller, BehaviorController
        ):
            raise TypeError(
                "controller must implement BehaviorController, "
                f"got {type(controller).__name__}."
            )

        if patches is not None:
            if isinstance(patches, (str, bytes, bytearray)) or not isinstance(
                patches, Sequence
            ):
                raise TypeError(
                    "patches must be a sequence of FoodPatch objects, "
                    f"got {type(patches).__name__}."
                )
            resolved_patches: tuple[FoodPatch, ...] | None = tuple(patches)
        else:
            resolved_patches = None

        if not isinstance(record_history, bool):
            raise TypeError(
                f"record_history must be a bool, got {type(record_history).__name__}."
            )

        self._config: SimulationConfig = resolved_config
        self._seed: int | None = resolved_config.seed
        self._explicit_patches: tuple[FoodPatch, ...] | None = resolved_patches
        self._record_history: bool = record_history
        self._owns_controller: bool = controller is None
        self._controller: BehaviorController = (
            RandomController() if controller is None else controller
        )
        self._paused: bool = False
        self._step_count: int = 0
        self._history: list[SimulationStats] = []

        self._world: World
        self._resources: ResourceSystem
        self._population: Population
        self._population_rng: np.random.Generator
        self._controller_rng: np.random.Generator
        self._build_simulation_state(is_reset=False)

    @property
    def config(self) -> SimulationConfig:
        """Return the immutable ``SimulationConfig``."""
        return self._config

    @property
    def seed(self) -> int | None:
        """Return the current master seed (or ``None`` if unseeded)."""
        return self._seed

    @property
    def world(self) -> World:
        """Return the owned ``World`` instance."""
        return self._world

    @property
    def resources(self) -> ResourceSystem:
        """Return the owned ``ResourceSystem`` instance."""
        return self._resources

    @property
    def population(self) -> Population:
        """Return the owned ``Population`` instance."""
        return self._population

    @property
    def controller(self) -> BehaviorController:
        """Return the active ``BehaviorController``."""
        return self._controller

    @property
    def dt(self) -> float:
        """Return the default fixed simulation timestep."""
        return self._config.dt

    @property
    def step_count(self) -> int:
        """Return the number of simulation steps executed since init/reset."""
        return self._step_count

    @property
    def time(self) -> float:
        """Return cumulative simulation time elapsed (delegated to ``population.time``)."""
        return self._population.time

    @property
    def paused(self) -> bool:
        """Return whether the simulation is currently paused."""
        return self._paused

    @property
    def record_history(self) -> bool:
        """Return whether per-step statistics are retained in ``history``."""
        return self._record_history

    @property
    def history(self) -> tuple[SimulationStats, ...]:
        """Return an immutable tuple of recorded per-step ``SimulationStats``."""
        return tuple(self._history)

    def pause(self) -> None:
        """Pause simulation stepping."""
        self._paused = True

    def resume(self) -> None:
        """Resume simulation stepping."""
        self._paused = False

    def step(self, dt: float | None = None) -> SimulationStats:
        """Advance the simulation by one tick unless paused or ``dt == 0.0``.

        When paused or given ``dt == 0.0``, returns ``snapshot()`` without
        modifying organisms, resources, RNG state, time, step count, or history.
        """
        step_dt = (
            self._config.dt
            if dt is None
            else _validate_non_negative(dt, "dt")
        )
        if self._paused or step_dt == 0.0:
            return self.snapshot()
        return self._execute_tick(step_dt)

    def step_once(self, dt: float | None = None) -> SimulationStats:
        """Advance exactly one tick (when ``dt > 0``) and leave simulation paused.

        Zero-duration updates validate inputs, set ``paused = True``, and return
        ``snapshot()`` without advancing RNG state, time, or history.
        """
        step_dt = (
            self._config.dt
            if dt is None
            else _validate_non_negative(dt, "dt")
        )
        if step_dt == 0.0:
            self._paused = True
            return self.snapshot()

        stats = self._execute_tick(step_dt)
        self._paused = True
        return stats

    def run(
        self, steps: int, dt: float | None = None
    ) -> tuple[SimulationStats, ...]:
        """Run up to ``steps`` simulation ticks while unpaused and ``dt > 0``."""
        count = _validate_non_negative_int(steps, "steps")
        step_dt = (
            self._config.dt
            if dt is None
            else _validate_non_negative(dt, "dt")
        )
        if self._paused or step_dt == 0.0 or count == 0:
            return ()

        recorded: list[SimulationStats] = []
        for _ in range(count):
            if self._paused:
                break
            recorded.append(self._execute_tick(step_dt))
        return tuple(recorded)

    def reset(
        self, *, seed: int | None = None, reset_pause: bool = True
    ) -> None:
        """Reset streams, environment, population, founders, controller, and history.

        Args:
            seed: Optional replacement master seed (>= 0). When ``None``, reuses
                the simulation's existing ``seed``.
            reset_pause: Whether to unpause the simulation (defaults to ``True``).

        Raises:
            TypeError: If ``seed`` or ``reset_pause`` has an invalid type.
            ValueError: If ``seed < 0``.
        """
        if not isinstance(reset_pause, bool):
            raise TypeError(
                f"reset_pause must be a bool, got {type(reset_pause).__name__}."
            )
        if seed is not None:
            self._seed = _validate_seed(seed)

        self._step_count = 0
        self._history.clear()
        if reset_pause:
            self._paused = False

        self._build_simulation_state(is_reset=True)

    def snapshot(self) -> SimulationStats:
        """Return current simulation statistics without modifying ``history``."""
        return SimulationStats(
            step_index=self._step_count,
            time=self.time,
            population=self._population.snapshot(),
            total_resources=self._resources.total_resources,
            total_capacity=self._resources.total_capacity,
        )

    def get_render_snapshot(self) -> RenderSnapshot:
        """Return an immutable snapshot suitable for external visualization."""
        render_organisms = tuple(
            OrganismRenderState(
                id=org.id,
                x=org.x,
                y=org.y,
                heading=org.heading,
                speed=org.speed,
                energy=org.energy,
                max_energy=org.max_energy,
                age=org.age,
            )
            for org in self._population.organisms
        )
        return RenderSnapshot(
            world_dimensions=self._world.dimensions,
            resource_grid=self._resources.resource_grid,
            capacity_grid=self._resources.capacity_grid,
            organisms=render_organisms,
            stats=self.snapshot(),
            paused=self._paused,
        )

    def __repr__(self) -> str:
        """Return an unambiguous developer representation of the simulation."""
        return (
            f"Simulation(step_count={self._step_count}, time={self.time:.2f}, "
            f"population_size={self._population.size}, paused={self._paused}, "
            f"seed={self._seed!r})"
        )

    def _build_simulation_state(self, *, is_reset: bool) -> None:
        master_ss = np.random.SeedSequence(self._seed)
        env_ss, pop_ss, ctrl_ss, init_ss = master_ss.spawn(4)

        env_seed = int(env_ss.generate_state(1, dtype=np.uint64)[0])
        self._population_rng = np.random.default_rng(pop_ss)
        self._controller_rng = np.random.default_rng(ctrl_ss)
        init_rng = np.random.default_rng(init_ss)

        cfg = self._config
        self._world = World(width=cfg.world_width, height=cfg.world_height)
        self._resources = ResourceSystem(
            self._world,
            cell_size=cfg.cell_size,
            max_capacity=cfg.max_capacity,
            regeneration_rate=cfg.regeneration_rate,
            baseline_capacity=cfg.baseline_capacity,
            patches=self._explicit_patches,
            num_patches=cfg.num_patches,
            patch_spread_range=cfg.patch_spread_range,
            patch_peak_range=cfg.patch_peak_range,
            initial_fill_ratio=cfg.initial_resource_fill_ratio,
            seed=env_seed,
        )
        self._population = Population(
            max_population=cfg.max_population,
            rng=self._population_rng,
            record_history=self._record_history,
        )

        if cfg.initial_population > 0:
            xs = init_rng.uniform(0.0, self._world.width, size=cfg.initial_population)
            ys = init_rng.uniform(
                0.0, self._world.height, size=cfg.initial_population
            )
            headings = init_rng.uniform(
                -math.pi, math.pi, size=cfg.initial_population
            )
            for idx in range(cfg.initial_population):
                self._population.create_organism(
                    float(xs[idx]),
                    float(ys[idx]),
                    heading=float(headings[idx]),
                    speed=0.0,
                    energy=cfg.initial_energy,
                    config=cfg.organism_config,
                )

        if self._owns_controller and isinstance(
            self._controller, RandomController
        ):
            self._controller.set_rng(self._controller_rng)
        if is_reset:
            self._controller.reset(self._population.organisms)
        else:
            self._controller.on_initialize(self._population.organisms)

    def _execute_tick(self, step_dt: float) -> SimulationStats:
        """Execute one positive-dt simulation tick in deterministic order.

        Failure policy for controller lifecycle hooks (``on_deaths`` and
        ``on_births``): hooks are expected not to raise during normal runs.
        Because ``Population.step()`` commits organism updates before lifecycle
        hooks run, an exception in ``on_deaths`` or ``on_births`` propagates
        immediately without rolling back ``Population`` or ``ResourceSystem``,
        skips resource regeneration, ``step_count`` increment, and ``history``
        recording for the failed tick, and keeps ``Simulation.time`` consistent
        with ``Population.time`` (single source of truth).
        """
        # 1. Validate simulation state and timestep
        if self._resources.world is not self._world:
            raise ValueError(
                "Simulation resources do not belong to simulation world."
            )

        # 2. Ask controller to compute actions from the pre-step state
        actions = self._controller.compute_actions(
            self._population.organisms,
            self._world,
            self._resources,
            step_dt,
        )

        # 3. Advance Population (newborns do not act in their birth timestep)
        pop_stats = self._population.step(
            self._world,
            self._resources,
            step_dt,
            actions=actions,
        )

        # 4. Clean up dead controller state
        self._controller.on_deaths(pop_stats.dead_ids)

        # 5. Initialize newborn controller state using birth_lineage
        self._controller.on_births(pop_stats.birth_lineage, self._population)

        # 6. Regenerate resources
        self._resources.regenerate(step_dt)

        # 7. Update simulation step counter (time delegates to population.time)
        self._step_count += 1

        # 8. Record SimulationStats
        stats = SimulationStats(
            step_index=self._step_count,
            time=self.time,
            population=pop_stats,
            total_resources=self._resources.total_resources,
            total_capacity=self._resources.total_capacity,
        )
        if self._record_history:
            self._history.append(stats)
        return stats
