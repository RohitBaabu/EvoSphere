"""Population management, reproduction coordination, and statistics for EvoSphere."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

from src.agents.organism import (
    Organism,
    OrganismConfig,
    OrganismIDAllocator,
)
from src.environment.resources import ResourceSystem
from src.environment.world import World


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that ``value`` is a non-boolean integer >= 1."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__}."
        )
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}.")
    return value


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


def _validate_non_negative(value: float, name: str) -> float:
    """Validate that ``value`` is a finite real number >= 0."""
    numeric = _validate_real(value, name)
    if numeric < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}.")
    return numeric


@dataclass(frozen=True, slots=True)
class PopulationStats:
    """Immutable snapshot of population metrics at a point in simulation time.

    Attributes:
        time: Cumulative simulation time at this snapshot.
        size: Number of living organisms currently in the population.
        average_energy: Mean energy across living organisms (``0.0`` if empty).
        average_age: Mean age across living organisms (``0.0`` if empty).
        births: Number of births during the step that produced this snapshot.
        deaths: Number of dead organisms removed during the step.
        total_births: Cumulative births across the population's lifetime.
        total_deaths: Cumulative deaths removed across the population's lifetime.
        born_ids: IDs of offspring born during this step.
        dead_ids: IDs of dead organisms removed during this step.
        birth_lineage: ``(parent_id, child_id)`` pairs for births in this step.
    """

    time: float
    size: int
    average_energy: float
    average_age: float
    births: int
    deaths: int
    total_births: int
    total_deaths: int
    born_ids: tuple[int, ...] = ()
    dead_ids: tuple[int, ...] = ()
    birth_lineage: tuple[tuple[int, int], ...] = ()


class Population:
    """Manages living organisms, reproduction, mortality cleanup, and history.

    Each ``Population`` owns an independent ``OrganismIDAllocator`` by default so
    multiple populations in the same process never share global ID state, and
    permanently tracks seen IDs so an ID is never reused within a population's
    lifetime. Simulation logic stays independent of Pygame and neural networks.
    """

    def __init__(
        self,
        *,
        max_population: int | None = None,
        id_allocator: OrganismIDAllocator | None = None,
        rng: np.random.Generator | None = None,
        record_history: bool = True,
    ) -> None:
        """Initialize an empty ``Population``.

        Args:
            max_population: Optional maximum living organism capacity (>= 1),
                or ``None`` for unlimited population size.
            id_allocator: Optional ``OrganismIDAllocator``. When ``None``, a
                fresh allocator is created for this population.
            rng: Optional ``numpy.random.Generator`` used to randomize organism
                processing and reproduction order reproducibly. When ``None``,
                deterministic insertion order is preserved.
            record_history: Whether to append each positive-dt step's
                ``PopulationStats`` to in-memory ``history`` (defaults to ``True``).

        Raises:
            TypeError: If arguments have invalid types.
            ValueError: If ``max_population < 1``.
        """
        if max_population is None:
            resolved_max: int | None = None
        else:
            resolved_max = _validate_positive_int(
                max_population, "max_population"
            )

        if id_allocator is None:
            allocator = OrganismIDAllocator()
        elif isinstance(id_allocator, OrganismIDAllocator):
            allocator = id_allocator
        else:
            raise TypeError(
                "id_allocator must be an OrganismIDAllocator or None, "
                f"got {type(id_allocator).__name__}."
            )

        if rng is not None and not isinstance(rng, np.random.Generator):
            raise TypeError(
                "rng must be a numpy.random.Generator or None, "
                f"got {type(rng).__name__}."
            )
        if not isinstance(record_history, bool):
            raise TypeError(
                f"record_history must be a bool, got {type(record_history).__name__}."
            )

        self._max_population: int | None = resolved_max
        self._id_allocator: OrganismIDAllocator = allocator
        self._rng: np.random.Generator | None = rng
        self._record_history: bool = record_history
        self._organisms: dict[int, Organism] = {}
        self._seen_ids: set[int] = set()
        self._total_births: int = 0
        self._total_deaths: int = 0
        self._time: float = 0.0
        self._history: list[PopulationStats] = []

    @property
    def size(self) -> int:
        """Return the current number of living organisms."""
        return len(self._organisms)

    @property
    def max_population(self) -> int | None:
        """Return the configured maximum population cap, or ``None``."""
        return self._max_population

    @property
    def id_allocator(self) -> OrganismIDAllocator:
        """Return the ``OrganismIDAllocator`` owned/used by this population."""
        return self._id_allocator

    @property
    def rng(self) -> np.random.Generator | None:
        """Return the optional ``numpy.random.Generator`` used for ordering."""
        return self._rng

    @property
    def record_history(self) -> bool:
        """Return whether per-step statistics are retained in ``history``."""
        return self._record_history

    @property
    def organisms(self) -> tuple[Organism, ...]:
        """Return a snapshot tuple of living organisms in insertion order."""
        return tuple(self._organisms.values())

    @property
    def time(self) -> float:
        """Return cumulative simulation time elapsed across steps."""
        return self._time

    @property
    def total_births(self) -> int:
        """Return total biological births recorded by this population."""
        return self._total_births

    @property
    def total_deaths(self) -> int:
        """Return total dead organisms removed from this population."""
        return self._total_deaths

    @property
    def average_energy(self) -> float:
        """Return the mean energy of living organisms (``0.0`` if empty)."""
        count = len(self._organisms)
        if count == 0:
            return 0.0
        return sum(org.energy for org in self._organisms.values()) / count

    @property
    def average_age(self) -> float:
        """Return the mean age of living organisms (``0.0`` if empty)."""
        count = len(self._organisms)
        if count == 0:
            return 0.0
        return sum(org.age for org in self._organisms.values()) / count

    @property
    def history(self) -> tuple[PopulationStats, ...]:
        """Return an immutable tuple of recorded ``PopulationStats`` snapshots."""
        return tuple(self._history)

    def __len__(self) -> int:
        """Return the current number of living organisms."""
        return len(self._organisms)

    def __iter__(self) -> Iterator[Organism]:
        """Iterate over a snapshot of living organisms."""
        return iter(tuple(self._organisms.values()))

    def __getitem__(self, organism_id: int) -> Organism:
        """Return the living organism with ``organism_id`` or raise ``KeyError``."""
        validated_id = _validate_positive_int(organism_id, "organism_id")
        return self._organisms[validated_id]

    def __contains__(self, item: object) -> bool:
        """Return whether an organism ID or exact ``Organism`` is in the population."""
        if isinstance(item, Organism):
            return (
                item.id in self._organisms
                and self._organisms[item.id] is item
            )
        if isinstance(item, int) and not isinstance(item, bool):
            return item in self._organisms
        return False

    def add(self, organism: Organism) -> None:
        """Add an existing living ``Organism`` to the population.

        Args:
            organism: Living ``Organism`` instance with an ID never previously
                used in this population.

        Raises:
            TypeError: If ``organism`` is not an ``Organism``.
            ValueError: If ``organism`` is dead, its ID was already used in this
                population, or ``max_population`` has been reached.
        """
        if not isinstance(organism, Organism):
            raise TypeError(
                f"organism must be an Organism instance, got {type(organism).__name__}."
            )
        if not organism.alive:
            raise ValueError("Cannot add a dead organism to the population.")
        if organism.id in self._organisms or organism.id in self._seen_ids:
            raise ValueError(
                f"Organism ID {organism.id} has already been used in this population."
            )
        if (
            self._max_population is not None
            and len(self._organisms) >= self._max_population
        ):
            raise ValueError(
                f"Population has reached max_population ({self._max_population})."
            )

        if not self._id_allocator.is_used(organism.id):
            self._id_allocator.reserve(organism.id)

        self._seen_ids.add(organism.id)
        self._organisms[organism.id] = organism

    def create_organism(
        self,
        x: float,
        y: float,
        *,
        heading: float = 0.0,
        speed: float = 0.0,
        energy: float | None = None,
        config: OrganismConfig | None = None,
        organism_id: int | None = None,
    ) -> Organism:
        """Create a new ``Organism`` using this population's allocator and add it.

        Founder organisms created via this method do not increment ``total_births``.
        """
        if (
            self._max_population is not None
            and len(self._organisms) >= self._max_population
        ):
            raise ValueError(
                f"Population has reached max_population ({self._max_population})."
            )

        if organism_id is not None:
            valid_id = _validate_positive_int(organism_id, "organism_id")
            if valid_id in self._seen_ids:
                raise ValueError(
                    f"Organism ID {valid_id} has already been used in this population."
                )
        elif self._id_allocator.next_id in self._seen_ids:
            raise ValueError(
                f"Next allocated organism ID {self._id_allocator.next_id} has "
                "already been used in this population."
            )

        organism = Organism(
            x,
            y,
            heading=heading,
            speed=speed,
            energy=energy,
            config=config,
            organism_id=organism_id,
            id_allocator=self._id_allocator,
        )
        self._seen_ids.add(organism.id)
        self._organisms[organism.id] = organism
        return organism

    def get(self, organism_id: int) -> Organism | None:
        """Return the organism with ``organism_id``, or ``None`` if absent."""
        validated_id = _validate_positive_int(organism_id, "organism_id")
        return self._organisms.get(validated_id)

    def remove(self, organism_id: int) -> Organism | None:
        """Remove and return the organism with ``organism_id``, or ``None``."""
        validated_id = _validate_positive_int(organism_id, "organism_id")
        return self._organisms.pop(validated_id, None)

    def remove_dead(self) -> list[Organism]:
        """Remove all dead organisms safely and update ``total_deaths``.

        Returns:
            List of removed dead ``Organism`` instances in population order.
        """
        dead = [org for org in self._organisms.values() if not org.alive]
        for org in dead:
            del self._organisms[org.id]
        self._total_deaths += len(dead)
        return dead

    def reproduce_eligible(
        self, world: World | None = None
    ) -> list[Organism]:
        """Create and register offspring for all eligible living organisms.

        Iterates over a snapshot of existing organisms (shuffled when ``rng`` is
        configured) so newly born offspring are not evaluated for reproduction in
        the same call. Respects ``max_population`` if configured.

        Args:
            world: Optional ``World`` used to verify that offspring positions lie
                within world bounds before reproducing.

        Returns:
            List of newly added offspring ``Organism`` instances.
        """
        new_offspring, _ = self._reproduce_with_lineage(world=world)
        return new_offspring

    def step(
        self,
        world: World,
        resources: ResourceSystem,
        dt: float = 1.0,
        *,
        actions: Mapping[int, Sequence[float | None]] | None = None,
    ) -> PopulationStats:
        """Advance all living organisms by ``dt``, clean dead, and reproduce.

        Execution order:
        1. Validate ``world``, ``resources`` (including ``resources.world is world``),
           ``dt``, and ``actions`` (rejecting unknown organism IDs).
        2. If ``dt == 0.0``, return ``snapshot()`` immediately as a complete no-op
           without modifying organisms, history, counters, time, or ``rng`` state.
        3. Step a snapshot of currently living organisms (shuffled if ``rng`` is set).
        4. Remove organisms that died before or during the step.
        5. Coordinate reproduction for eligible survivors without stepping
           newborn offspring in this tick.
        6. Advance simulation clock by ``dt`` and record ``PopulationStats``.

        Args:
            world: Simulation world constraining organism movement.
            resources: Resource field for feeding (must share ``world``).
            dt: Simulation time step duration (>= 0).
            actions: Optional mapping from living ``organism_id`` to
                ``(turn, target_speed)`` control commands.

        Returns:
            The ``PopulationStats`` snapshot recorded for this step (or
            ``snapshot()`` when ``dt == 0.0``).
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
        if resources.world is not world:
            raise ValueError(
                "resources.world must be the same World instance passed to step()."
            )
        step_dt = _validate_non_negative(dt, "dt")
        validated_actions = self._validate_actions(actions)

        if step_dt == 0.0:
            return self.snapshot()

        active = self._ordered_organisms()
        for org in active:
            turn_cmd, speed_cmd = validated_actions.get(org.id, (0.0, None))
            org.step(
                world,
                resources,
                step_dt,
                turn=turn_cmd,
                target_speed=speed_cmd,
            )

        dead = self.remove_dead()
        new_offspring, lineage = self._reproduce_with_lineage(world=world)
        self._time += step_dt

        stats = self._build_stats(
            births=len(new_offspring),
            deaths=len(dead),
            born_ids=tuple(child.id for child in new_offspring),
            dead_ids=tuple(org.id for org in dead),
            birth_lineage=tuple(lineage),
        )
        if self._record_history:
            self._history.append(stats)
        return stats

    def snapshot(self) -> PopulationStats:
        """Return current population statistics without modifying ``history``."""
        return self._build_stats(
            births=0,
            deaths=0,
            born_ids=(),
            dead_ids=(),
            birth_lineage=(),
        )

    def __repr__(self) -> str:
        """Return an unambiguous developer representation of the population."""
        return (
            f"Population(size={self.size}, max_population={self._max_population}, "
            f"time={self._time:.2f}, total_births={self._total_births}, "
            f"total_deaths={self._total_deaths})"
        )

    def _ordered_organisms(self) -> list[Organism]:
        organisms = list(self._organisms.values())
        if self._rng is None or len(organisms) <= 1:
            return organisms
        indices = self._rng.permutation(len(organisms))
        return [organisms[int(idx)] for idx in indices]

    def _reproduce_with_lineage(
        self, world: World | None = None
    ) -> tuple[list[Organism], list[tuple[int, int]]]:
        if world is not None and not isinstance(world, World):
            raise TypeError(
                f"world must be a World or None, got {type(world).__name__}."
            )

        parents = self._ordered_organisms()
        new_offspring: list[Organism] = []
        lineage: list[tuple[int, int]] = []

        for parent in parents:
            if (
                self._max_population is not None
                and len(self._organisms) >= self._max_population
            ):
                break
            if not parent.can_reproduce():
                continue
            if world is not None and not world.is_inside(parent.x, parent.y):
                raise ValueError(
                    f"Offspring position ({parent.x}, {parent.y}) is outside "
                    f"world bounds [0.0, {world.width}] x [0.0, {world.height}]."
                )
            if self._id_allocator.next_id in self._seen_ids:
                raise ValueError(
                    f"Next allocated organism ID {self._id_allocator.next_id} "
                    "has already been used in this population."
                )

            child = parent.reproduce(id_allocator=self._id_allocator)
            if child is not None:
                self._seen_ids.add(child.id)
                self._organisms[child.id] = child
                self._total_births += 1
                new_offspring.append(child)
                lineage.append((parent.id, child.id))

        return (new_offspring, lineage)

    def _build_stats(
        self,
        *,
        births: int,
        deaths: int,
        born_ids: tuple[int, ...],
        dead_ids: tuple[int, ...],
        birth_lineage: tuple[tuple[int, int], ...],
    ) -> PopulationStats:
        return PopulationStats(
            time=self._time,
            size=self.size,
            average_energy=self.average_energy,
            average_age=self.average_age,
            births=births,
            deaths=deaths,
            total_births=self._total_births,
            total_deaths=self._total_deaths,
            born_ids=born_ids,
            dead_ids=dead_ids,
            birth_lineage=birth_lineage,
        )

    def _validate_actions(
        self,
        actions: Mapping[int, Sequence[float | None]] | None,
    ) -> dict[int, tuple[float, float | None]]:
        if actions is None:
            return {}
        if not isinstance(actions, Mapping):
            raise TypeError(
                "actions must be a mapping or None, "
                f"got {type(actions).__name__}."
            )
        validated: dict[int, tuple[float, float | None]] = {}
        for oid, cmd in actions.items():
            valid_id = _validate_positive_int(oid, "actions key")
            if valid_id not in self._organisms:
                raise ValueError(
                    f"actions contains unknown or dead organism_id {valid_id}."
                )
            if not isinstance(cmd, Sequence) or isinstance(
                cmd, (str, bytes, bytearray)
            ):
                raise TypeError(
                    "Each action command must be a 2-element sequence "
                    f"(turn, target_speed), got {type(cmd).__name__}."
                )
            if len(cmd) != 2:
                raise ValueError(
                    "Each action command must have length 2, "
                    f"got {len(cmd)}."
                )
            raw_turn, raw_speed = cmd[0], cmd[1]
            if raw_turn is None:
                raise TypeError("Action turn must be a real number, got None.")
            valid_turn = _validate_real(raw_turn, "action turn")
            valid_speed = (
                _validate_non_negative(raw_speed, "action target_speed")
                if raw_speed is not None
                else None
            )
            validated[valid_id] = (valid_turn, valid_speed)
        return validated
