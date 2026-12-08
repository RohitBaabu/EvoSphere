"""2D camera transformations between Y-up world coordinates and Y-down screen pixels."""

from __future__ import annotations

import math
from numbers import Real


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


class Camera:
    """2D orthographic camera mapping Y-up world units to Y-down screen pixels.

    World coordinates place ``+y`` upward (Cartesian convention matching
    ``World`` and ``Organism``), whereas Pygame screen coordinates place
    ``+y`` downward from the top-left corner of the viewport.
    """

    def __init__(
        self,
        viewport_width: int = 1280,
        viewport_height: int = 800,
        *,
        center_x: float = 50.0,
        center_y: float = 50.0,
        zoom: float = 8.0,
        min_zoom: float = 0.5,
        max_zoom: float = 200.0,
    ) -> None:
        """Initialize a 2D camera.

        Args:
            viewport_width: Viewport width in pixels (>= 1).
            viewport_height: Viewport height in pixels (>= 1).
            center_x: Initial world x coordinate centered in the viewport.
            center_y: Initial world y coordinate centered in the viewport.
            zoom: Initial scale in pixels per world unit (> 0, clamped to
                ``[min_zoom, max_zoom]``).
            min_zoom: Minimum allowed zoom in pixels per world unit (> 0).
            max_zoom: Maximum allowed zoom (>= ``min_zoom``).
        """
        vw = _validate_positive_int(viewport_width, "viewport_width")
        vh = _validate_positive_int(viewport_height, "viewport_height")
        cx = _validate_real(center_x, "center_x")
        cy = _validate_real(center_y, "center_y")
        z_min = _validate_positive(min_zoom, "min_zoom")
        z_max = _validate_positive(max_zoom, "max_zoom")
        if z_min > z_max:
            raise ValueError(
                f"min_zoom ({z_min}) cannot exceed max_zoom ({z_max})."
            )
        raw_zoom = _validate_positive(zoom, "zoom")

        self._viewport_width: int = vw
        self._viewport_height: int = vh
        self._center_x: float = cx
        self._center_y: float = cy
        self._min_zoom: float = z_min
        self._max_zoom: float = z_max
        self._zoom: float = max(z_min, min(raw_zoom, z_max))

    @property
    def viewport_width(self) -> int:
        """Return viewport width in pixels."""
        return self._viewport_width

    @property
    def viewport_height(self) -> int:
        """Return viewport height in pixels."""
        return self._viewport_height

    @property
    def viewport_size(self) -> tuple[int, int]:
        """Return ``(viewport_width, viewport_height)`` in pixels."""
        return (self._viewport_width, self._viewport_height)

    @property
    def center_x(self) -> float:
        """Return the world x coordinate at the center of the viewport."""
        return self._center_x

    @property
    def center_y(self) -> float:
        """Return the world y coordinate at the center of the viewport."""
        return self._center_y

    @property
    def center(self) -> tuple[float, float]:
        """Return ``(center_x, center_y)`` in world coordinates."""
        return (self._center_x, self._center_y)

    @property
    def zoom(self) -> float:
        """Return current scale factor in pixels per world unit."""
        return self._zoom

    @property
    def min_zoom(self) -> float:
        """Return minimum allowed zoom in pixels per world unit."""
        return self._min_zoom

    @property
    def max_zoom(self) -> float:
        """Return maximum allowed zoom in pixels per world unit."""
        return self._max_zoom

    def world_to_screen(self, x: float, y: float) -> tuple[float, float]:
        """Convert Y-up world coordinates ``(x, y)`` to Y-down screen pixels."""
        wx = _validate_real(x, "x")
        wy = _validate_real(y, "y")
        sx = self._viewport_width * 0.5 + (wx - self._center_x) * self._zoom
        sy = self._viewport_height * 0.5 - (wy - self._center_y) * self._zoom
        return (sx, sy)

    def screen_to_world(self, sx: float, sy: float) -> tuple[float, float]:
        """Convert Y-down screen pixels ``(sx, sy)`` to Y-up world coordinates."""
        px = _validate_real(sx, "sx")
        py = _validate_real(sy, "sy")
        wx = self._center_x + (px - self._viewport_width * 0.5) / self._zoom
        wy = self._center_y - (py - self._viewport_height * 0.5) / self._zoom
        return (wx, wy)

    def scale_length(self, world_length: float) -> float:
        """Convert a non-negative world length into screen pixels."""
        length = _validate_non_negative(world_length, "world_length")
        return length * self._zoom

    def pan(self, dx_world: float, dy_world: float) -> None:
        """Translate the camera center by ``(dx_world, dy_world)`` in world units."""
        dx = _validate_real(dx_world, "dx_world")
        dy = _validate_real(dy_world, "dy_world")
        self._center_x += dx
        self._center_y += dy

    def pan_by_pixels(self, dx_pixels: float, dy_pixels: float) -> None:
        """Pan so world content moves with a mouse drag of ``(dx_pixels, dy_pixels)``."""
        dx = _validate_real(dx_pixels, "dx_pixels")
        dy = _validate_real(dy_pixels, "dy_pixels")
        self._center_x -= dx / self._zoom
        self._center_y += dy / self._zoom

    def zoom_at(self, screen_x: float, screen_y: float, factor: float) -> None:
        """Scale zoom by ``factor`` while keeping ``(screen_x, screen_y)`` anchored.

        The world point under ``(screen_x, screen_y)`` before zooming remains at
        the exact same screen position afterward.
        """
        px = _validate_real(screen_x, "screen_x")
        py = _validate_real(screen_y, "screen_y")
        scale = _validate_positive(factor, "factor")

        anchor_x, anchor_y = self.screen_to_world(px, py)
        new_zoom = max(
            self._min_zoom, min(self._zoom * scale, self._max_zoom)
        )
        self._zoom = new_zoom
        self._center_x = (
            anchor_x - (px - self._viewport_width * 0.5) / new_zoom
        )
        self._center_y = (
            anchor_y + (py - self._viewport_height * 0.5) / new_zoom
        )

    def resize(self, viewport_width: int, viewport_height: int) -> None:
        """Update viewport dimensions while preserving world center and zoom."""
        self._viewport_width = _validate_positive_int(
            viewport_width, "viewport_width"
        )
        self._viewport_height = _validate_positive_int(
            viewport_height, "viewport_height"
        )

    def fit_world(
        self,
        world_width: float,
        world_height: float,
        *,
        padding: float = 24.0,
    ) -> None:
        """Center the world in the viewport and choose zoom to fit within padding."""
        width = _validate_positive(world_width, "world_width")
        height = _validate_positive(world_height, "world_height")
        pad = _validate_non_negative(padding, "padding")

        avail_w = max(1.0, self._viewport_width - 2.0 * pad)
        avail_h = max(1.0, self._viewport_height - 2.0 * pad)
        target_zoom = min(avail_w / width, avail_h / height)

        self._zoom = max(self._min_zoom, min(target_zoom, self._max_zoom))
        self._center_x = width * 0.5
        self._center_y = height * 0.5
