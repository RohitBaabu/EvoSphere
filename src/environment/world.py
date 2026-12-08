"""Continuous 2D spatial environment for the EvoSphere simulation."""

from __future__ import annotations

from collections.abc import Sequence
import math
from numbers import Real

type Position = tuple[float, float]


class World:
    """Bounded continuous 2D simulation world.

    Coordinates are continuous floating-point values using inclusive bounds
    ``[0.0, width]`` along the x-axis and ``[0.0, height]`` along the y-axis.
    Screen-coordinate conversion is intentionally excluded and handled
    separately by the renderer.
    """

    DEFAULT_WIDTH: float = 100.0
    DEFAULT_HEIGHT: float = 100.0

    def __init__(
        self,
        width: float = DEFAULT_WIDTH,
        height: float = DEFAULT_HEIGHT,
    ) -> None:
        """Initialize a bounded 2D world.

        Args:
            width: Horizontal extent of the world (must be finite and > 0).
            height: Vertical extent of the world (must be finite and > 0).

        Raises:
            TypeError: If ``width`` or ``height`` is a boolean or non-real value.
            ValueError: If ``width`` or ``height`` is non-finite or <= 0.
        """
        self._width: float = self._validate_dimension(width, "width")
        self._height: float = self._validate_dimension(height, "height")

    @property
    def width(self) -> float:
        """Return the world width in simulation units."""
        return self._width

    @property
    def height(self) -> float:
        """Return the world height in simulation units."""
        return self._height

    @property
    def dimensions(self) -> tuple[float, float]:
        """Return ``(width, height)`` of the world in simulation units."""
        return (self._width, self._height)

    def is_inside(self, x: float, y: float) -> bool:
        """Return whether ``(x, y)`` lies within the inclusive world bounds.

        World coordinates use inclusive bounds ``[0.0, width]`` and
        ``[0.0, height]``.

        Args:
            x: Horizontal coordinate.
            y: Vertical coordinate.

        Raises:
            TypeError: If ``x`` or ``y`` is a boolean or non-real value.
            ValueError: If ``x`` or ``y`` is non-finite.
        """
        validated_x = self._validate_coordinate(x, "x")
        validated_y = self._validate_coordinate(y, "y")
        return (
            0.0 <= validated_x <= self._width
            and 0.0 <= validated_y <= self._height
        )

    def is_position_inside(self, position: Sequence[float]) -> bool:
        """Return whether a 2D ``position`` lies within the inclusive world bounds.

        Args:
            position: A 2-element sequence ``(x, y)`` in world coordinates.

        Raises:
            TypeError: If ``position`` is not a valid 2D numeric sequence or
                contains booleans/non-real values.
            ValueError: If ``position`` does not have length 2 or contains
                non-finite coordinates.
        """
        x, y = self._unpack_position(position)
        return 0.0 <= x <= self._width and 0.0 <= y <= self._height

    def __contains__(self, position: object) -> bool:
        """Support ``(x, y) in world`` membership checks."""
        if not isinstance(position, Sequence) or isinstance(
            position, (str, bytes, bytearray)
        ):
            raise TypeError(
                "position must be a 2-element sequence of numbers, "
                f"got {type(position).__name__}."
            )
        return self.is_position_inside(position)

    def constrain(self, x: float, y: float) -> Position:
        """Clamp ``(x, y)`` to the inclusive world bounds ``[0.0, width]`` x ``[0.0, height]``.

        Args:
            x: Horizontal coordinate.
            y: Vertical coordinate.

        Returns:
            A ``(clamped_x, clamped_y)`` float tuple guaranteed to lie inside
            the world.

        Raises:
            TypeError: If ``x`` or ``y`` is a boolean or non-real value.
            ValueError: If ``x`` or ``y`` is non-finite.
        """
        validated_x = self._validate_coordinate(x, "x")
        validated_y = self._validate_coordinate(y, "y")
        return self._clamp_coords(validated_x, validated_y)

    def constrain_position(self, position: Sequence[float]) -> Position:
        """Clamp a 2D ``position`` to the inclusive world bounds.

        Args:
            position: A 2-element sequence ``(x, y)`` in world coordinates.

        Returns:
            A ``(clamped_x, clamped_y)`` float tuple guaranteed to lie inside
            the world.

        Raises:
            TypeError: If ``position`` is not a valid 2D numeric sequence or
                contains booleans/non-real values.
            ValueError: If ``position`` does not have length 2 or contains
                non-finite coordinates.
        """
        x, y = self._unpack_position(position)
        return self._clamp_coords(x, y)

    def __repr__(self) -> str:
        """Return an unambiguous developer representation of the world."""
        return f"World(width={self._width}, height={self._height})"

    def _clamp_coords(self, x: float, y: float) -> Position:
        return (
            max(0.0, min(x, self._width)),
            max(0.0, min(y, self._height)),
        )

    @classmethod
    def _validate_dimension(cls, value: float, name: str) -> float:
        numeric = cls._validate_coordinate(value, name)
        if numeric <= 0.0:
            raise ValueError(f"{name} must be positive, got {value!r}.")
        return numeric

    @staticmethod
    def _validate_coordinate(value: float, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(
                f"{name} must be a real number, got {type(value).__name__}."
            )
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{name} must be finite, got {value!r}.")
        return numeric

    @classmethod
    def _unpack_position(cls, position: Sequence[float]) -> Position:
        if not isinstance(position, Sequence) or isinstance(
            position, (str, bytes, bytearray)
        ):
            raise TypeError(
                "position must be a 2-element sequence of numbers, "
                f"got {type(position).__name__}."
            )
        if len(position) != 2:
            raise ValueError(
                f"position must contain exactly 2 coordinates, got {len(position)}."
            )
        return (
            cls._validate_coordinate(position[0], "x"),
            cls._validate_coordinate(position[1], "y"),
        )
