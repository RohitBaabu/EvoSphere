"""Continuous-space Organism agent model for the EvoSphere simulation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from numbers import Real

from src.environment.resources import ResourceSystem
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


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that ``value`` is a non-boolean integer >= 1."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__}."
        )
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}.")
    return value


def _normalize_angle(angle: float) -> float:
    """Normalize an angle in radians to ``[-pi, pi]``."""
    return math.atan2(math.sin(angle), math.cos(angle))


class OrganismIDAllocator:
    """Isolated sequential allocator for unique positive integer organism IDs.

    Standalone ``Organism`` creation uses a default module-level allocator when
    no explicit ID or allocator is provided. A simulation manager can own its
    own ``OrganismIDAllocator`` instance per run to guarantee deterministic,
    reproducible IDs across independent simulation runs.
    """

    def __init__(self, start: int = 1) -> None:
        """Initialize the allocator starting at ``start`` (>= 1)."""
        self._next_id: int = _validate_positive_int(start, "start")
        self._used_ids: set[int] = set()

    @property
    def next_id(self) -> int:
        """Return the next candidate ID (skipping any already-used IDs)."""
        candidate = self._next_id
        while candidate in self._used_ids:
            candidate += 1
        return candidate

    def is_used(self, organism_id: int) -> bool:
        """Return whether ``organism_id`` has already been allocated or reserved."""
        validated = _validate_positive_int(organism_id, "organism_id")
        return validated in self._used_ids

    def allocate(self) -> int:
        """Allocate and return the next unique positive integer ID."""
        while self._next_id in self._used_ids:
            self._next_id += 1
        allocated = self._next_id
        self._used_ids.add(allocated)
        self._next_id += 1
        return allocated

    def reserve(self, organism_id: int) -> int:
        """Reserve an explicit ``organism_id`` if not already used by this allocator.

        Raises:
            TypeError: If ``organism_id`` is a boolean or non-integer.
            ValueError: If ``organism_id < 1`` or has already been allocated or
                reserved on this allocator.
        """
        validated = _validate_positive_int(organism_id, "organism_id")
        if validated in self._used_ids:
            raise ValueError(
                f"organism_id {validated} is already in use by this allocator."
            )
        self._used_ids.add(validated)
        if validated == self._next_id:
            self._next_id += 1
        return validated

    def reset(self, start: int = 1) -> None:
        """Reset the allocator counter to ``start`` (>= 1) and clear used IDs."""
        self._next_id = _validate_positive_int(start, "start")
        self._used_ids.clear()


_default_id_allocator = OrganismIDAllocator()


@dataclass(frozen=True, slots=True)
class OrganismConfig:
    """Immutable physiological and behavioral parameters for an ``Organism``.

    Attributes:
        max_energy: Maximum storable energy (> 0).
        initial_energy: Default starting energy when not specified explicitly
            (0 < initial_energy <= max_energy).
        max_speed: Maximum movement speed in world units per unit time (> 0).
        max_turn_rate: Maximum angular turning speed in radians per unit time
            (>= 0).
        basal_metabolism: Baseline energy cost per unit time (>= 0).
        movement_cost_rate: Energy cost per unit of attempted travel distance
            (>= 0).
        eat_rate: Maximum food units consumed per unit time (>= 0).
        eat_radius: Spatial feeding radius passed to ``ResourceSystem.consume``
            (>= 0).
        energy_per_resource: Energy gained per unit of consumed food (> 0).
        reproduction_threshold: Minimum energy required to reproduce
            (0 < reproduction_threshold <= max_energy).
        offspring_energy_fraction: Fraction of parent energy transferred to
            offspring during reproduction (0 < fraction < 1).
        reproduction_efficiency: Efficiency multiplier applied to transferred
            offspring energy (0 < efficiency <= 1).
    """

    max_energy: float = 100.0
    initial_energy: float = 50.0
    max_speed: float = 10.0
    max_turn_rate: float = math.pi
    basal_metabolism: float = 1.0
    movement_cost_rate: float = 0.2
    eat_rate: float = 10.0
    eat_radius: float = 0.5
    energy_per_resource: float = 1.0
    reproduction_threshold: float = 80.0
    offspring_energy_fraction: float = 0.5
    reproduction_efficiency: float = 1.0

    def __post_init__(self) -> None:
        max_energy = _validate_positive(self.max_energy, "max_energy")
        initial_energy = _validate_positive(
            self.initial_energy, "initial_energy"
        )
        if initial_energy > max_energy:
            raise ValueError(
                f"initial_energy ({initial_energy}) cannot exceed "
                f"max_energy ({max_energy})."
            )

        reproduction_threshold = _validate_positive(
            self.reproduction_threshold, "reproduction_threshold"
        )
        if reproduction_threshold > max_energy:
            raise ValueError(
                f"reproduction_threshold ({reproduction_threshold}) cannot "
                f"exceed max_energy ({max_energy})."
            )

        offspring_fraction = _validate_positive(
            self.offspring_energy_fraction, "offspring_energy_fraction"
        )
        if offspring_fraction >= 1.0:
            raise ValueError(
                "offspring_energy_fraction must be in (0.0, 1.0), "
                f"got {offspring_fraction}."
            )

        efficiency = _validate_positive(
            self.reproduction_efficiency, "reproduction_efficiency"
        )
        if efficiency > 1.0:
            raise ValueError(
                "reproduction_efficiency must be in (0.0, 1.0], "
                f"got {efficiency}."
            )

        object.__setattr__(self, "max_energy", max_energy)
        object.__setattr__(self, "initial_energy", initial_energy)
        object.__setattr__(
            self, "max_speed", _validate_positive(self.max_speed, "max_speed")
        )
        object.__setattr__(
            self,
            "max_turn_rate",
            _validate_non_negative(self.max_turn_rate, "max_turn_rate"),
        )
        object.__setattr__(
            self,
            "basal_metabolism",
            _validate_non_negative(self.basal_metabolism, "basal_metabolism"),
        )
        object.__setattr__(
            self,
            "movement_cost_rate",
            _validate_non_negative(
                self.movement_cost_rate, "movement_cost_rate"
            ),
        )
        object.__setattr__(
            self,
            "eat_rate",
            _validate_non_negative(self.eat_rate, "eat_rate"),
        )
        object.__setattr__(
            self,
            "eat_radius",
            _validate_non_negative(self.eat_radius, "eat_radius"),
        )
        object.__setattr__(
            self,
            "energy_per_resource",
            _validate_positive(
                self.energy_per_resource, "energy_per_resource"
            ),
        )
        object.__setattr__(self, "reproduction_threshold", reproduction_threshold)
        object.__setattr__(self, "offspring_energy_fraction", offspring_fraction)
        object.__setattr__(self, "reproduction_efficiency", efficiency)


class Organism:
    """Continuous-space artificial-life organism independent of rendering and NNs.

    Movement, feeding, metabolism, aging, and reproduction are exposed through
    explicit methods that accept ``World`` and ``ResourceSystem`` dependencies
    without storing references to them, keeping coupling minimal and allowing
    future neural-network controllers to drive ``step()`` directly.
    """

    def __init__(
        self,
        x: float,
        y: float,
        *,
        heading: float = 0.0,
        speed: float = 0.0,
        energy: float | None = None,
        config: OrganismConfig | None = None,
        organism_id: int | None = None,
        id_allocator: OrganismIDAllocator | None = None,
    ) -> None:
        """Initialize an ``Organism`` at continuous coordinates ``(x, y)``.

        Args:
            x: Initial horizontal coordinate.
            y: Initial vertical coordinate.
            heading: Initial orientation in radians.
            speed: Initial movement speed (>= 0, clamped to ``config.max_speed``).
            energy: Optional initial energy in ``(0.0, config.max_energy]``.
                Defaults to ``config.initial_energy``.
            config: Optional ``OrganismConfig``. Defaults to ``OrganismConfig()``.
            organism_id: Optional explicit positive integer ID. Reserved on
                ``id_allocator`` (or the default allocator when ``None``) to
                prevent collisions with automatically allocated IDs.
            id_allocator: Optional ``OrganismIDAllocator`` owning this organism's
                ID space. Defaults to the module-level allocator.

        Raises:
            TypeError: If arguments have invalid types (including ``bool``).
            ValueError: If numeric inputs are non-finite, violate bounds, or
                collide with an already-used ID on the active allocator.
        """
        if config is None:
            resolved_config = OrganismConfig()
        elif isinstance(config, OrganismConfig):
            resolved_config = config
        else:
            raise TypeError(
                "config must be an OrganismConfig or None, "
                f"got {type(config).__name__}."
            )

        if id_allocator is None:
            allocator = _default_id_allocator
        elif isinstance(id_allocator, OrganismIDAllocator):
            allocator = id_allocator
        else:
            raise TypeError(
                "id_allocator must be an OrganismIDAllocator or None, "
                f"got {type(id_allocator).__name__}."
            )

        vx = _validate_real(x, "x")
        vy = _validate_real(y, "y")
        v_heading = _normalize_angle(_validate_real(heading, "heading"))
        v_speed = min(
            _validate_non_negative(speed, "speed"), resolved_config.max_speed
        )

        if energy is None:
            v_energy = resolved_config.initial_energy
        else:
            v_energy = _validate_positive(energy, "energy")
            if v_energy > resolved_config.max_energy:
                raise ValueError(
                    f"energy ({v_energy}) cannot exceed "
                    f"max_energy ({resolved_config.max_energy})."
                )

        if organism_id is None:
            resolved_id = allocator.allocate()
        else:
            resolved_id = allocator.reserve(organism_id)

        self._id: int = resolved_id
        self._id_allocator: OrganismIDAllocator = allocator
        self._config: OrganismConfig = resolved_config
        self._x: float = vx
        self._y: float = vy
        self._heading: float = v_heading
        self._speed: float = v_speed
        self._energy: float = v_energy
        self._age: float = 0.0
        self._alive: bool = True

    @property
    def id(self) -> int:
        """Return the organism's unique integer identifier."""
        return self._id

    @property
    def config(self) -> OrganismConfig:
        """Return the immutable ``OrganismConfig`` for this organism."""
        return self._config

    @property
    def x(self) -> float:
        """Return the organism's horizontal world coordinate."""
        return self._x

    @property
    def y(self) -> float:
        """Return the organism's vertical world coordinate."""
        return self._y

    @property
    def position(self) -> tuple[float, float]:
        """Return the organism's ``(x, y)`` world coordinates."""
        return (self._x, self._y)

    @property
    def heading(self) -> float:
        """Return the organism's orientation in radians within ``[-pi, pi]``."""
        return self._heading

    @property
    def speed(self) -> float:
        """Return the organism's current movement speed."""
        return self._speed

    @property
    def energy(self) -> float:
        """Return the organism's current energy in ``[0.0, max_energy]``."""
        return self._energy

    @property
    def max_energy(self) -> float:
        """Return the organism's maximum energy capacity."""
        return self._config.max_energy

    @property
    def age(self) -> float:
        """Return the organism's accumulated age in simulation time units."""
        return self._age

    @property
    def alive(self) -> bool:
        """Return whether the organism is currently alive."""
        return self._alive

    def set_heading(self, angle: float) -> None:
        """Set orientation directly in radians (no-op if dead)."""
        validated = _validate_real(angle, "angle")
        if not self._alive:
            return
        self._heading = _normalize_angle(validated)

    def turn(self, delta_angle: float, dt: float = 1.0) -> float:
        """Steer by ``delta_angle`` radians, limited by ``max_turn_rate * dt``.

        Args:
            delta_angle: Requested angular change in radians.
            dt: Time step duration (>= 0).

        Returns:
            The actual signed angular change applied in radians (``0.0`` if dead).
        """
        requested = _validate_real(delta_angle, "delta_angle")
        step = _validate_non_negative(dt, "dt")
        if not self._alive or step == 0.0:
            return 0.0

        max_delta = self._config.max_turn_rate * step
        applied = max(-max_delta, min(requested, max_delta))
        self._heading = _normalize_angle(self._heading + applied)
        return applied

    def set_speed(self, speed: float) -> None:
        """Set movement speed (>= 0), clamped to ``config.max_speed``."""
        validated = _validate_non_negative(speed, "speed")
        if not self._alive:
            return
        self._speed = min(validated, self._config.max_speed)

    def move(self, world: World, dt: float = 1.0) -> float:
        """Move along ``heading`` at ``speed`` for ``dt`` within ``world`` bounds.

        Boundaries are enforced via ``world.constrain``. Movement energy cost is
        charged on attempted travel distance (``movement_cost_rate * speed * dt``)
        rather than clamped displacement so pushing against a boundary is not free.
        If movement exhausts energy, energy becomes ``0.0`` and death is permanent.

        Args:
            world: Simulation world constraining movement.
            dt: Time step duration (>= 0).

        Returns:
            Actual Euclidean distance traveled in world units (``0.0`` if dead).
        """
        if not isinstance(world, World):
            raise TypeError(
                f"world must be a World instance, got {type(world).__name__}."
            )
        step = _validate_non_negative(dt, "dt")
        if not self._alive or step == 0.0:
            return 0.0

        attempted_distance = self._speed * step
        cos_h = math.cos(self._heading)
        sin_h = math.sin(self._heading)
        target_x = self._project_coordinate(
            self._x, cos_h, attempted_distance, world.width
        )
        target_y = self._project_coordinate(
            self._y, sin_h, attempted_distance, world.height
        )
        new_x, new_y = world.constrain(target_x, target_y)
        actual_distance = math.hypot(new_x - self._x, new_y - self._y)

        if self._config.movement_cost_rate == 0.0 or attempted_distance == 0.0:
            movement_cost = 0.0
        else:
            movement_cost = self._config.movement_cost_rate * attempted_distance

        self._x = new_x
        self._y = new_y
        self._deduct_energy(movement_cost)
        return actual_distance

    def eat(self, resources: ResourceSystem, dt: float = 1.0) -> float:
        """Attempt to consume food at current position and gain energy.

        Consumes at most ``eat_rate * dt`` food units and never requests more
        food than needed to reach ``max_energy``.

        Args:
            resources: Resource field to consume from.
            dt: Time step duration (>= 0).

        Returns:
            Energy gained in this feeding event (``0.0`` if dead).
        """
        if not isinstance(resources, ResourceSystem):
            raise TypeError(
                "resources must be a ResourceSystem instance, "
                f"got {type(resources).__name__}."
            )
        step = _validate_non_negative(dt, "dt")
        if not self._alive or step == 0.0:
            return 0.0

        room = max(0.0, self._config.max_energy - self._energy)
        if room <= 0.0 or self._config.eat_rate == 0.0:
            return 0.0

        max_food_by_rate = self._config.eat_rate * step
        max_food_by_room = room / self._config.energy_per_resource
        food_requested = min(max_food_by_rate, max_food_by_room)
        if food_requested <= 0.0:
            return 0.0

        consumed = resources.consume(
            self._x, self._y, food_requested, radius=self._config.eat_radius
        )
        energy_before = self._energy
        self._energy = min(
            self._config.max_energy,
            self._energy + consumed * self._config.energy_per_resource,
        )
        return self._energy - energy_before

    def metabolize(self, dt: float = 1.0) -> float:
        """Deduct baseline metabolic energy for duration ``dt``.

        Does not advance ``age`` directly; ``step()`` manages age progression
        once per simulation step.

        Args:
            dt: Time step duration (>= 0).

        Returns:
            Actual energy deducted (``0.0`` if dead).
        """
        step = _validate_non_negative(dt, "dt")
        if not self._alive or step == 0.0:
            return 0.0

        return self._deduct_energy(self._config.basal_metabolism * step)

    def can_reproduce(self) -> bool:
        """Return whether the organism is alive and meets the energy threshold."""
        return (
            self._alive
            and self._energy >= self._config.reproduction_threshold
        )

    def reproduce(
        self,
        offspring_position: Sequence[float] | None = None,
        *,
        organism_id: int | None = None,
        id_allocator: OrganismIDAllocator | None = None,
    ) -> Organism | None:
        """Divide energy with a new offspring inheriting this organism's config.

        Offspring energy and ID allocation are validated before mutating parent
        energy. If a valid positive offspring energy cannot be represented
        (e.g., underflow to ``0.0``), reproduction returns ``None`` without
        modifying parent state.

        Args:
            offspring_position: Optional ``(x, y)`` finite coordinates for the
                offspring. Defaults to the parent's current position. World-bounds
                checking of offspring positions is left to the simulation layer.
            organism_id: Optional explicit positive integer ID for the offspring.
            id_allocator: Optional ``OrganismIDAllocator`` override. Defaults to
                the parent's allocator.

        Returns:
            A newly created ``Organism`` if ``can_reproduce()`` is ``True`` and
            offspring energy is strictly positive, otherwise ``None``.
        """
        if offspring_position is not None:
            ox, oy = self._validate_position_sequence(offspring_position)
        else:
            ox, oy = (self._x, self._y)

        if organism_id is not None:
            _validate_positive_int(organism_id, "organism_id")

        if id_allocator is None:
            allocator = self._id_allocator
        elif isinstance(id_allocator, OrganismIDAllocator):
            allocator = id_allocator
        else:
            raise TypeError(
                "id_allocator must be an OrganismIDAllocator or None, "
                f"got {type(id_allocator).__name__}."
            )

        if not self.can_reproduce():
            return None

        transfer = self._energy * self._config.offspring_energy_fraction
        offspring_energy = min(
            self._config.max_energy,
            transfer * self._config.reproduction_efficiency,
        )
        if not math.isfinite(offspring_energy) or offspring_energy <= 0.0:
            return None

        child = Organism(
            ox,
            oy,
            heading=self._heading,
            speed=0.0,
            energy=offspring_energy,
            config=self._config,
            organism_id=organism_id,
            id_allocator=allocator,
        )

        self._energy = max(0.0, self._energy - transfer)
        if self._energy <= 0.0:
            self._energy = 0.0
            self._alive = False

        return child

    def step(
        self,
        world: World,
        resources: ResourceSystem,
        dt: float = 1.0,
        *,
        turn: float = 0.0,
        target_speed: float | None = None,
    ) -> float:
        """Advance the organism by one simulation time step ``dt``.

        Execution order for an organism alive at the start of the step:
        1. Apply steering (clamped to ``max_turn_rate * dt``) and speed commands.
        2. Move within ``world`` boundaries and deduct movement energy.
        3. If still alive, attempt feeding from ``resources``.
        4. If still alive, deduct basal metabolism.
        5. Advance ``age`` by ``dt`` and update survival status.

        Args:
            world: Simulation world constraining movement.
            resources: Resource field for feeding.
            dt: Time step duration (>= 0).
            turn: Requested steering angle change in radians.
            target_speed: Optional new target speed (>= 0, clamped to ``max_speed``).

        Returns:
            Net energy change ``energy_after - energy_before`` (``0.0`` if already
            dead at the beginning of the step).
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
        step = _validate_non_negative(dt, "dt")
        req_turn = _validate_real(turn, "turn")
        req_speed = (
            _validate_non_negative(target_speed, "target_speed")
            if target_speed is not None
            else None
        )

        if not self._alive or step == 0.0:
            return 0.0

        energy_before = self._energy

        self.turn(req_turn, step)
        if req_speed is not None:
            self.set_speed(req_speed)

        self.move(world, step)

        if self._alive:
            self.eat(resources, step)

        if self._alive:
            self.metabolize(step)

        self._age += step
        if self._energy <= 0.0:
            self._energy = 0.0
            self._alive = False

        return self._energy - energy_before

    def __repr__(self) -> str:
        """Return an unambiguous developer representation of the organism."""
        return (
            f"Organism(id={self._id}, position=({self._x:.2f}, {self._y:.2f}), "
            f"heading={self._heading:.2f}, speed={self._speed:.2f}, "
            f"energy={self._energy:.2f}, age={self._age:.2f}, alive={self._alive})"
        )

    def _deduct_energy(self, cost: float) -> float:
        before = self._energy
        if cost >= before:
            self._energy = 0.0
            self._alive = False
            return before
        self._energy = before - cost
        return before - self._energy

    @staticmethod
    def _project_coordinate(
        current: float,
        direction: float,
        distance: float,
        upper_bound: float,
    ) -> float:
        if distance == 0.0 or direction == 0.0:
            return current
        if not math.isfinite(distance):
            return upper_bound if direction > 0.0 else 0.0
        delta = distance * direction
        if delta >= upper_bound - current:
            return upper_bound
        if delta <= -current:
            return 0.0
        return current + delta

    @staticmethod
    def _validate_position_sequence(
        position: Sequence[float],
    ) -> tuple[float, float]:
        if not isinstance(position, Sequence) or isinstance(
            position, (str, bytes, bytearray)
        ):
            raise TypeError(
                "offspring_position must be a 2-element sequence of numbers, "
                f"got {type(position).__name__}."
            )
        if len(position) != 2:
            raise ValueError(
                "offspring_position must contain exactly 2 coordinates, "
                f"got {len(position)}."
            )
        return (
            _validate_real(position[0], "offspring_position[0]"),
            _validate_real(position[1], "offspring_position[1]"),
        )
