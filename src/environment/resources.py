"""Continuous 2D resource distribution and regeneration for EvoSphere."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from numbers import Real

import numpy as np
from numpy.typing import NDArray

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


def _validate_range(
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
class FoodPatch:
    """Localized 2D Gaussian food patch in continuous world coordinates.

    Attributes:
        x: Horizontal patch center in world coordinates.
        y: Vertical patch center in world coordinates.
        spread: Gaussian standard deviation (sigma) controlling spatial width
            in world units (must be > 0).
        peak_amount: Peak resource capacity added at the patch center (must be > 0).
    """

    x: float
    y: float
    spread: float
    peak_amount: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", _validate_real(self.x, "x"))
        object.__setattr__(self, "y", _validate_real(self.y, "y"))
        object.__setattr__(
            self, "spread", _validate_positive(self.spread, "spread")
        )
        object.__setattr__(
            self,
            "peak_amount",
            _validate_positive(self.peak_amount, "peak_amount"),
        )


class ResourceSystem:
    """Spatial resource field supporting localized patches, consumption, and regrowth.

    Organism and query coordinates are continuous floating-point values in the
    associated ``World`` bounds ``[0.0, width]`` x ``[0.0, height]``, while the
    underlying resource field is discretized onto a 2D NumPy grid. This initial
    implementation uses nearest-cell lookup for point queries and local
    weighted depletion for radial consumption; the coordinate-mapping helpers
    keep the grid geometry isolated so bilinear interpolation can be introduced
    later without changing the public API.
    """

    def __init__(
        self,
        world: World,
        *,
        cell_size: float = 1.0,
        max_capacity: float = 100.0,
        regeneration_rate: float = 0.05,
        baseline_capacity: float = 0.0,
        patches: Sequence[FoodPatch] | None = None,
        num_patches: int = 5,
        patch_spread_range: tuple[float, float] = (5.0, 15.0),
        patch_peak_range: tuple[float, float] | None = None,
        initial_fill_ratio: float = 1.0,
        seed: int | None = None,
    ) -> None:
        """Initialize a continuous-space resource field over ``world``.

        Args:
            world: Simulation world defining the continuous 2D domain.
            cell_size: Target grid cell size in world units (> 0). If world
                dimensions are not exact multiples of ``cell_size``, the grid
                uses ``ceil(dimension / cell_size)`` cells per axis so cells
                tile the world exactly without extending out of bounds.
            max_capacity: Maximum carrying capacity per grid cell (> 0).
            regeneration_rate: Exponential recovery rate constant ``k >= 0``.
            baseline_capacity: Uniform minimum carrying capacity per cell in
                ``[0.0, max_capacity]``.
            patches: Optional explicit sequence of ``FoodPatch`` instances.
                When provided, random patch generation is skipped.
            num_patches: Number of random Gaussian patches to generate when
                ``patches`` is ``None`` (must be >= 0).
            patch_spread_range: Inclusive ``(min_spread, max_spread)`` range for
                random patch Gaussian standard deviation.
            patch_peak_range: Optional ``(min_peak, max_peak)`` range for random
                patch peak amounts. Defaults to ``(0.5 * max_capacity, max_capacity)``.
            initial_fill_ratio: Initial resource fraction in ``[0.0, 1.0]`` of
                carrying capacity.
            seed: Optional RNG seed passed to ``numpy.random.default_rng`` for
                reproducible patch generation.

        Raises:
            TypeError: If arguments have invalid types.
            ValueError: If numerical parameters or patch locations are invalid.
        """
        if not isinstance(world, World):
            raise TypeError(
                f"world must be a World instance, got {type(world).__name__}."
            )

        self._world: World = world
        self._cell_size: float = _validate_positive(cell_size, "cell_size")
        self._max_capacity: float = _validate_positive(
            max_capacity, "max_capacity"
        )
        self._regeneration_rate: float = _validate_non_negative(
            regeneration_rate, "regeneration_rate"
        )

        validated_baseline = _validate_non_negative(
            baseline_capacity, "baseline_capacity"
        )
        if validated_baseline > self._max_capacity:
            raise ValueError(
                f"baseline_capacity ({validated_baseline}) cannot exceed "
                f"max_capacity ({self._max_capacity})."
            )

        fill_ratio = _validate_non_negative(
            initial_fill_ratio, "initial_fill_ratio"
        )
        if fill_ratio > 1.0:
            raise ValueError(
                f"initial_fill_ratio must be in [0.0, 1.0], got {fill_ratio}."
            )

        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int)
        ):
            raise TypeError(
                f"seed must be an integer or None, got {type(seed).__name__}."
            )

        self._cols: int = max(1, math.ceil(world.width / self._cell_size))
        self._rows: int = max(1, math.ceil(world.height / self._cell_size))
        self._cell_width: float = world.width / self._cols
        self._cell_height: float = world.height / self._rows

        x_centers = (
            np.arange(self._cols, dtype=np.float64) + 0.5
        ) * self._cell_width
        y_centers = (
            np.arange(self._rows, dtype=np.float64) + 0.5
        ) * self._cell_height
        self._grid_x: NDArray[np.float64]
        self._grid_y: NDArray[np.float64]
        self._grid_x, self._grid_y = np.meshgrid(x_centers, y_centers)

        self._capacity: NDArray[np.float64] = np.full(
            (self._rows, self._cols), validated_baseline, dtype=np.float64
        )
        self._resources: NDArray[np.float64] = np.zeros(
            (self._rows, self._cols), dtype=np.float64
        )
        self._patches: list[FoodPatch] = []

        if patches is not None:
            if isinstance(patches, (str, bytes, bytearray)) or not isinstance(
                patches, Sequence
            ):
                raise TypeError(
                    "patches must be a sequence of FoodPatch objects, "
                    f"got {type(patches).__name__}."
                )
            resolved_patches = list(patches)
        else:
            if isinstance(num_patches, bool) or not isinstance(num_patches, int):
                raise TypeError(
                    "num_patches must be an integer, "
                    f"got {type(num_patches).__name__}."
                )
            if num_patches < 0:
                raise ValueError(
                    f"num_patches must be non-negative, got {num_patches}."
                )
            spread_low, spread_high = _validate_range(
                patch_spread_range, "patch_spread_range"
            )
            if patch_peak_range is None:
                peak_low = 0.5 * self._max_capacity
                peak_high = self._max_capacity
            else:
                peak_low, peak_high = _validate_range(
                    patch_peak_range, "patch_peak_range"
                )
            resolved_patches = self._generate_random_patches(
                num_patches=num_patches,
                spread_range=(spread_low, spread_high),
                peak_range=(peak_low, peak_high),
                seed=seed,
            )

        for patch in resolved_patches:
            self.add_patch(patch, fill=False)

        self.reset(fill_ratio=fill_ratio)

    @property
    def world(self) -> World:
        """Return the associated simulation ``World``."""
        return self._world

    @property
    def cell_size(self) -> float:
        """Return the requested nominal grid cell size in world units."""
        return self._cell_size

    @property
    def cell_dimensions(self) -> tuple[float, float]:
        """Return the actual ``(cell_width, cell_height)`` tiling the world."""
        return (self._cell_width, self._cell_height)

    @property
    def grid_shape(self) -> tuple[int, int]:
        """Return the discretization shape ``(rows, cols)``."""
        return (self._rows, self._cols)

    @property
    def max_capacity(self) -> float:
        """Return the maximum carrying capacity per grid cell."""
        return self._max_capacity

    @property
    def regeneration_rate(self) -> float:
        """Return the exponential regeneration rate constant ``k``."""
        return self._regeneration_rate

    @property
    def patches(self) -> tuple[FoodPatch, ...]:
        """Return an immutable snapshot of registered ``FoodPatch`` objects."""
        return tuple(self._patches)

    @property
    def total_resources(self) -> float:
        """Return the total amount of food currently present in the world."""
        return float(self._resources.sum())

    @property
    def total_capacity(self) -> float:
        """Return the total carrying capacity summed across all grid cells."""
        return float(self._capacity.sum())

    @property
    def resource_grid(self) -> NDArray[np.float64]:
        """Return a read-only copy of the ``(rows, cols)`` resource grid."""
        grid = self._resources.copy()
        grid.setflags(write=False)
        return grid

    @property
    def capacity_grid(self) -> NDArray[np.float64]:
        """Return a read-only copy of the ``(rows, cols)`` capacity grid."""
        grid = self._capacity.copy()
        grid.setflags(write=False)
        return grid

    def get_resource_at(self, x: float, y: float) -> float:
        """Return available food at continuous world position ``(x, y)``.

        Uses nearest-cell lookup over the discretized resource grid.

        Args:
            x: Horizontal world coordinate.
            y: Vertical world coordinate.

        Raises:
            TypeError: If ``x`` or ``y`` is a boolean or non-real value.
            ValueError: If ``x`` or ``y`` is non-finite or outside ``world``.
        """
        vx, vy = self._validate_world_coords(x, y)
        row, col = self._coords_to_indices(vx, vy)
        return float(self._resources[row, col])

    def get_capacity_at(self, x: float, y: float) -> float:
        """Return carrying capacity at continuous world position ``(x, y)``.

        Uses nearest-cell lookup over the discretized capacity grid.

        Args:
            x: Horizontal world coordinate.
            y: Vertical world coordinate.

        Raises:
            TypeError: If ``x`` or ``y`` is a boolean or non-real value.
            ValueError: If ``x`` or ``y`` is non-finite or outside ``world``.
        """
        vx, vy = self._validate_world_coords(x, y)
        row, col = self._coords_to_indices(vx, vy)
        return float(self._capacity[row, col])

    def consume(
        self,
        x: float,
        y: float,
        amount: float,
        radius: float = 0.0,
    ) -> float:
        """Consume up to ``amount`` of food around continuous position ``(x, y)``.

        When ``radius == 0.0``, consumption targets the single cell containing
        ``(x, y)``. When ``radius > 0.0``, removal is distributed across cells
        whose centers lie within ``radius`` of ``(x, y)``, weighted by proximity
        via iterative water-filling so total removal never exceeds available food
        in any cell.

        Args:
            x: Horizontal world coordinate.
            y: Vertical world coordinate.
            amount: Requested amount of food to consume (must be >= 0).
            radius: Optional consumption radius in world units (must be >= 0).

        Returns:
            The actual quantity of food consumed (``0.0 <= consumed <= amount``).

        Raises:
            TypeError: If any numeric argument is a boolean or non-real value.
            ValueError: If coordinates are non-finite or outside ``world``, or
                if ``amount < 0`` or ``radius < 0``.
        """
        vx, vy = self._validate_world_coords(x, y)
        req_amount = _validate_non_negative(amount, "amount")
        req_radius = _validate_non_negative(radius, "radius")

        if req_amount == 0.0:
            return 0.0

        if req_radius == 0.0:
            return self._consume_cell(vx, vy, req_amount)

        c_min = (
            0
            if vx - req_radius <= 0.0
            else max(0, math.floor((vx - req_radius) / self._cell_width))
        )
        c_max = (
            self._cols - 1
            if vx + req_radius >= self._world.width
            else min(
                self._cols - 1, math.floor((vx + req_radius) / self._cell_width)
            )
        )
        r_min = (
            0
            if vy - req_radius <= 0.0
            else max(0, math.floor((vy - req_radius) / self._cell_height))
        )
        r_max = (
            self._rows - 1
            if vy + req_radius >= self._world.height
            else min(
                self._rows - 1,
                math.floor((vy + req_radius) / self._cell_height),
            )
        )

        dx = self._grid_x[r_min : r_max + 1, c_min : c_max + 1] - vx
        dy = self._grid_y[r_min : r_max + 1, c_min : c_max + 1] - vy
        distances_sub = np.hypot(dx, dy)
        mask = distances_sub <= req_radius

        if not np.any(mask):
            return self._consume_cell(vx, vy, req_amount)

        sub_res = self._resources[r_min : r_max + 1, c_min : c_max + 1]
        vals = sub_res[mask]
        available_total = float(vals.sum())
        if available_total <= 0.0:
            return 0.0

        if available_total <= req_amount:
            sub_res[mask] = 0.0
            return available_total

        distances = distances_sub[mask]
        weights = np.maximum(0.0, 1.0 - (distances / req_radius))

        remaining = req_amount
        tolerance = req_amount * 1e-12
        total_taken = 0.0
        max_iterations = vals.size + 4

        for _ in range(max_iterations):
            if remaining <= tolerance:
                break
            active = vals > 0.0
            if not np.any(active):
                break
            w_active = weights * active
            w_sum = float(w_active.sum())
            if w_sum <= 0.0:
                w_active = active.astype(np.float64)
                w_sum = float(w_active.sum())

            share = remaining * (w_active / w_sum)
            take = np.minimum(vals, share)
            new_vals = np.maximum(0.0, vals - take)
            actual_step = float((vals - new_vals).sum())
            if actual_step <= 0.0:
                break
            vals = new_vals
            total_taken += actual_step
            remaining = max(0.0, req_amount - total_taken)

        sub_res[mask] = vals
        return total_taken

    def regenerate(self, dt: float = 1.0) -> None:
        """Advance gradual resource regeneration over time step ``dt``.

        Applies first-order exponential asymptotic relaxation toward the local
        patch carrying capacity ``K``:
        ``R(t + dt) = K - (K - R(t)) * exp(-k * dt)``.

        Args:
            dt: Elapsed simulation time step (must be finite and >= 0).

        Raises:
            TypeError: If ``dt`` is a boolean or non-real value.
            ValueError: If ``dt`` is non-finite or < 0.
        """
        step = _validate_non_negative(dt, "dt")
        if step == 0.0 or self._regeneration_rate == 0.0:
            return

        growth_fraction = -float(np.expm1(-self._regeneration_rate * step))
        self._resources = (
            self._resources + (self._capacity - self._resources) * growth_fraction
        )
        np.clip(self._resources, 0.0, self._capacity, out=self._resources)

    def add_patch(self, patch: FoodPatch, *, fill: bool = True) -> None:
        """Add a Gaussian ``FoodPatch`` to the carrying-capacity field.

        Existing resources are guaranteed never to exceed the updated capacity.
        When ``fill=True``, newly added capacity is filled immediately; when
        ``fill=False``, existing resource quantities are preserved wherever
        possible.

        Args:
            patch: ``FoodPatch`` centered inside ``world``.
            fill: Whether to populate newly added capacity with food.

        Raises:
            TypeError: If ``patch`` is not a ``FoodPatch`` or ``fill`` is not
                a ``bool``.
            ValueError: If ``(patch.x, patch.y)`` lies outside ``world``.
        """
        if not isinstance(patch, FoodPatch):
            raise TypeError(
                f"patch must be a FoodPatch instance, got {type(patch).__name__}."
            )
        if not isinstance(fill, bool):
            raise TypeError(f"fill must be a bool, got {type(fill).__name__}.")
        if not self._world.is_inside(patch.x, patch.y):
            raise ValueError(
                f"Patch center ({patch.x}, {patch.y}) is outside world bounds "
                f"[0.0, {self._world.width}] x [0.0, {self._world.height}]."
            )

        dx = self._grid_x - patch.x
        dy = self._grid_y - patch.y
        with np.errstate(over="ignore", under="ignore"):
            nx = dx / patch.spread
            ny = dy / patch.spread
            contribution = patch.peak_amount * np.exp(
                -0.5 * (nx * nx + ny * ny)
            )

        new_capacity = np.minimum(
            self._max_capacity, self._capacity + contribution
        )
        if fill:
            added_capacity = np.maximum(0.0, new_capacity - self._capacity)
            self._resources = np.minimum(
                new_capacity, self._resources + added_capacity
            )
        else:
            self._resources = np.minimum(self._resources, new_capacity)

        self._capacity = new_capacity
        self._patches.append(patch)

    def reset(self, fill_ratio: float = 1.0) -> None:
        """Reset all resources to ``fill_ratio`` of current carrying capacity.

        Args:
            fill_ratio: Fraction in ``[0.0, 1.0]`` of ``capacity_grid``.

        Raises:
            TypeError: If ``fill_ratio`` is a boolean or non-real value.
            ValueError: If ``fill_ratio`` is outside ``[0.0, 1.0]``.
        """
        ratio = _validate_non_negative(fill_ratio, "fill_ratio")
        if ratio > 1.0:
            raise ValueError(
                f"fill_ratio must be in [0.0, 1.0], got {fill_ratio}."
            )
        self._resources[:] = self._capacity * ratio

    def __repr__(self) -> str:
        """Return an unambiguous developer representation of the resource system."""
        return (
            f"ResourceSystem(world={self._world!r}, "
            f"grid_shape={self.grid_shape}, "
            f"max_capacity={self._max_capacity}, "
            f"regeneration_rate={self._regeneration_rate})"
        )

    def _validate_world_coords(self, x: float, y: float) -> tuple[float, float]:
        vx = _validate_real(x, "x")
        vy = _validate_real(y, "y")
        if not self._world.is_inside(vx, vy):
            raise ValueError(
                f"Position ({vx}, {vy}) is outside world bounds "
                f"[0.0, {self._world.width}] x [0.0, {self._world.height}]."
            )
        return (vx, vy)

    def _coords_to_indices(self, x: float, y: float) -> tuple[int, int]:
        col = min(int(x / self._cell_width), self._cols - 1)
        row = min(int(y / self._cell_height), self._rows - 1)
        return (row, col)

    def _consume_cell(self, x: float, y: float, amount: float) -> float:
        row, col = self._coords_to_indices(x, y)
        available = float(self._resources[row, col])
        taken = min(amount, available)
        self._resources[row, col] = max(0.0, available - taken)
        return taken

    def _generate_random_patches(
        self,
        num_patches: int,
        spread_range: tuple[float, float],
        peak_range: tuple[float, float],
        seed: int | None,
    ) -> list[FoodPatch]:
        rng = np.random.default_rng(seed)
        patches: list[FoodPatch] = []
        for _ in range(num_patches):
            px = float(rng.uniform(0.0, self._world.width))
            py = float(rng.uniform(0.0, self._world.height))
            spread = float(rng.uniform(spread_range[0], spread_range[1]))
            peak = float(rng.uniform(peak_range[0], peak_range[1]))
            patches.append(
                FoodPatch(x=px, y=py, spread=spread, peak_amount=peak)
            )
        return patches
