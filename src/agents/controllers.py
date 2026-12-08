"""Behavior controller interfaces and baseline implementations for EvoSphere."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from numbers import Real
from typing import Protocol, runtime_checkable

import numpy as np

from src.agents.organism import Organism
from src.agents.population import Population
from src.environment.resources import ResourceSystem
from src.environment.world import World

type ActionCommand = tuple[float, float | None]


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


def _validate_unit_interval(value: float, name: str) -> float:
    """Validate that ``value`` is a finite real number in ``[0.0, 1.0]``."""
    numeric = _validate_real(value, name)
    if numeric < 0.0 or numeric > 1.0:
        raise ValueError(
            f"{name} must be in [0.0, 1.0], got {numeric!r}."
        )
    return numeric


def _validate_non_negative(value: float, name: str) -> float:
    """Validate that ``value`` is a finite real number >= 0."""
    numeric = _validate_real(value, name)
    if numeric < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}.")
    return numeric


@runtime_checkable
class BehaviorController(Protocol):
    """Protocol for pluggable organism behavior controllers.

    Controllers operate on batches of living organisms so simple stochastic
    controllers and future vectorized neural-network controllers share one
    uniform, simulation-driven interface.
    """

    def on_initialize(self, organisms: Sequence[Organism]) -> None:
        """Initialize controller state for founding organisms."""
        ...

    def compute_actions(
        self,
        organisms: Sequence[Organism],
        world: World,
        resources: ResourceSystem,
        dt: float,
    ) -> Mapping[int, ActionCommand]:
        """Compute ``(turn_radians, target_speed)`` actions keyed by organism ID."""
        ...

    def on_births(
        self,
        birth_lineage: Sequence[tuple[int, int]],
        population: Population,
    ) -> None:
        """Initialize controller state for newborn organisms from lineage pairs."""
        ...

    def on_deaths(self, dead_ids: Sequence[int]) -> None:
        """Clean up controller state for deceased organism IDs."""
        ...

    def reset(self, organisms: Sequence[Organism]) -> None:
        """Reset controller state for a fresh simulation run."""
        ...


class RandomController:
    """Baseline stochastic wander controller backed by an injected NumPy RNG.

    Maintains a per-organism preferred speed ratio keyed by organism ID to
    exercise the full controller lifecycle (initialization, birth lineage,
    death cleanup, and reset) while remaining completely decoupled from
    Pygame and neural networks.
    """

    def __init__(
        self,
        rng: np.random.Generator | None = None,
        *,
        min_speed_ratio: float = 0.2,
        max_speed_ratio: float = 1.0,
        turn_rate_fraction: float = 1.0,
        speed_change_probability: float = 0.25,
    ) -> None:
        """Initialize a ``RandomController``.

        Args:
            rng: Optional ``numpy.random.Generator``. When ``None``, creates an
                unseeded generator.
            min_speed_ratio: Minimum target speed as a fraction of each
                organism's ``max_speed`` in ``[0.0, 1.0]``.
            max_speed_ratio: Maximum target speed as a fraction of each
                organism's ``max_speed`` in ``[min_speed_ratio, 1.0]``.
            turn_rate_fraction: Fraction of ``max_turn_rate * dt`` within
                ``[0.0, 1.0]`` used as the uniform steering range.
            speed_change_probability: Per-step probability in ``[0.0, 1.0]``
                that an organism resamples its preferred speed ratio.

        Raises:
            TypeError: If arguments have invalid types.
            ValueError: If numeric ranges are invalid.
        """
        if rng is None:
            resolved_rng = np.random.default_rng()
        elif isinstance(rng, np.random.Generator):
            resolved_rng = rng
        else:
            raise TypeError(
                "rng must be a numpy.random.Generator or None, "
                f"got {type(rng).__name__}."
            )

        min_ratio = _validate_unit_interval(min_speed_ratio, "min_speed_ratio")
        max_ratio = _validate_unit_interval(max_speed_ratio, "max_speed_ratio")
        if min_ratio > max_ratio:
            raise ValueError(
                f"min_speed_ratio ({min_ratio}) cannot exceed "
                f"max_speed_ratio ({max_ratio})."
            )

        self._rng: np.random.Generator = resolved_rng
        self._min_speed_ratio: float = min_ratio
        self._max_speed_ratio: float = max_ratio
        self._turn_rate_fraction: float = _validate_unit_interval(
            turn_rate_fraction, "turn_rate_fraction"
        )
        self._speed_change_probability: float = _validate_unit_interval(
            speed_change_probability, "speed_change_probability"
        )
        self._speed_ratios: dict[int, float] = {}

    @property
    def rng(self) -> np.random.Generator:
        """Return the active ``numpy.random.Generator``."""
        return self._rng

    @property
    def tracked_ids(self) -> frozenset[int]:
        """Return an immutable snapshot of organism IDs with active state."""
        return frozenset(self._speed_ratios)

    def set_rng(self, rng: np.random.Generator) -> None:
        """Replace the RNG stream used by this controller."""
        if not isinstance(rng, np.random.Generator):
            raise TypeError(
                "rng must be a numpy.random.Generator, "
                f"got {type(rng).__name__}."
            )
        self._rng = rng

    def on_initialize(self, organisms: Sequence[Organism]) -> None:
        """Initialize preferred speed ratios for founding organisms."""
        self._speed_ratios.clear()
        if not organisms:
            return
        ratios = self._rng.uniform(
            self._min_speed_ratio, self._max_speed_ratio, size=len(organisms)
        )
        for org, ratio in zip(organisms, ratios, strict=True):
            self._speed_ratios[org.id] = float(ratio)

    def compute_actions(
        self,
        organisms: Sequence[Organism],
        world: World,
        resources: ResourceSystem,
        dt: float,
    ) -> dict[int, ActionCommand]:
        """Sample steering and speed commands for all living organisms.

        Does not advance RNG state when ``organisms`` is empty or ``dt == 0.0``.
        """
        if not isinstance(world, World):
            raise TypeError(
                f"world must be a World instance, got {type(world).__name__}."
            )
        if not isinstance(resources, ResourceSystem):
            raise TypeError(
                "resources must be a ResourceSystem instance, "
                f"got {type(resources).__name__}."
            )
        step_dt = _validate_non_negative(dt, "dt")

        if not organisms:
            return {}
        if step_dt == 0.0:
            return {org.id: (0.0, None) for org in organisms}

        count = len(organisms)
        turn_factors = self._rng.uniform(-1.0, 1.0, size=count)
        change_draws = self._rng.random(size=count)
        new_ratios = self._rng.uniform(
            self._min_speed_ratio, self._max_speed_ratio, size=count
        )

        actions: dict[int, ActionCommand] = {}
        for idx, org in enumerate(organisms):
            if (
                org.id not in self._speed_ratios
                or change_draws[idx] < self._speed_change_probability
            ):
                self._speed_ratios[org.id] = float(new_ratios[idx])

            turn_cmd = (
                float(turn_factors[idx])
                * self._turn_rate_fraction
                * org.config.max_turn_rate
                * step_dt
            )
            speed_cmd = self._speed_ratios[org.id] * org.config.max_speed
            actions[org.id] = (turn_cmd, speed_cmd)

        return actions

    def on_births(
        self,
        birth_lineage: Sequence[tuple[int, int]],
        population: Population,
    ) -> None:
        """Initialize offspring speed ratios using parent-child lineage."""
        if not isinstance(population, Population):
            raise TypeError(
                "population must be a Population instance, "
                f"got {type(population).__name__}."
            )
        for parent_id, child_id in birth_lineage:
            if parent_id in self._speed_ratios:
                self._speed_ratios[child_id] = self._speed_ratios[parent_id]
            else:
                self._speed_ratios[child_id] = float(
                    self._rng.uniform(
                        self._min_speed_ratio, self._max_speed_ratio
                    )
                )

    def on_deaths(self, dead_ids: Sequence[int]) -> None:
        """Remove controller state for deceased organisms."""
        for oid in dead_ids:
            self._speed_ratios.pop(oid, None)

    def reset(self, organisms: Sequence[Organism]) -> None:
        """Reset all stored controller state and reinitialize founders."""
        self.on_initialize(organisms)
