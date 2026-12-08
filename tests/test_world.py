"""Unit tests for the World environment class."""

from __future__ import annotations

import math

import pytest

from src.environment.world import World


class TestWorldDimensions:
    """Tests for default, custom, invalid, and read-only dimensions."""

    def test_default_dimensions(self) -> None:
        world = World()

        assert world.width == 100.0
        assert world.height == 100.0
        assert isinstance(world.width, float)
        assert isinstance(world.height, float)
        assert world.dimensions == (100.0, 100.0)
        assert repr(world) == "World(width=100.0, height=100.0)"

    @pytest.mark.parametrize(
        ("width", "height", "expected"),
        [
            (50, 25, (50.0, 25.0)),
            (12.5, 80.75, (12.5, 80.75)),
            (0.001, 1000.0, (0.001, 1000.0)),
        ],
    )
    def test_custom_dimensions(
        self,
        width: float,
        height: float,
        expected: tuple[float, float],
    ) -> None:
        world = World(width=width, height=height)

        assert world.width == expected[0]
        assert world.height == expected[1]
        assert isinstance(world.width, float)
        assert isinstance(world.height, float)
        assert world.dimensions == expected

    @pytest.mark.parametrize(
        "bad_value",
        [0, 0.0, -0.0, -1, -5.5, float("nan"), float("inf"), float("-inf")],
    )
    def test_invalid_numeric_dimensions_raise_value_error(
        self, bad_value: float
    ) -> None:
        with pytest.raises(ValueError):
            World(width=bad_value)
        with pytest.raises(ValueError):
            World(height=bad_value)

    @pytest.mark.parametrize(
        "bad_value",
        [True, False, "100", None, 1 + 2j, [100.0]],
    )
    def test_invalid_type_dimensions_raise_type_error(
        self, bad_value: object
    ) -> None:
        with pytest.raises(TypeError):
            World(width=bad_value)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            World(height=bad_value)  # type: ignore[arg-type]

    def test_dimensions_are_read_only(self) -> None:
        world = World(width=80.0, height=60.0)

        with pytest.raises(AttributeError):
            world.width = 50.0  # type: ignore[misc]
        with pytest.raises(AttributeError):
            world.height = 50.0  # type: ignore[misc]
        with pytest.raises(AttributeError):
            world.dimensions = (50.0, 50.0)  # type: ignore[misc]


class TestWorldContainment:
    """Tests for interior, boundary, and exterior position checks."""

    @pytest.mark.parametrize(
        ("x", "y"),
        [
            (0.001, 0.001),
            (50, 20),
            (25.75, 19.25),
            (79.999, 39.999),
        ],
    )
    def test_valid_interior_positions(self, x: float, y: float) -> None:
        world = World(width=80.0, height=40.0)

        assert world.is_inside(x, y) is True
        assert world.is_position_inside((x, y)) is True
        assert world.is_position_inside([x, y]) is True
        assert (x, y) in world

    @pytest.mark.parametrize(
        ("x", "y"),
        [
            # Left, right, bottom, and top edges
            (0.0, 20.0),
            (80.0, 20.0),
            (40.0, 0.0),
            (40.0, 40.0),
            # All four corners
            (0.0, 0.0),
            (80.0, 0.0),
            (0.0, 40.0),
            (80.0, 40.0),
        ],
    )
    def test_positions_on_all_four_boundaries_are_inside(
        self, x: float, y: float
    ) -> None:
        world = World(width=80.0, height=40.0)

        assert world.is_inside(x, y) is True
        assert world.is_position_inside((x, y)) is True
        assert (x, y) in world
        assert world.constrain(x, y) == (x, y)
        assert world.constrain_position((x, y)) == (x, y)

    @pytest.mark.parametrize(
        ("x", "y"),
        [
            (-0.0001, 20.0),   # Outside left boundary
            (80.0001, 20.0),   # Outside right boundary
            (40.0, -0.0001),   # Outside bottom boundary
            (40.0, 40.0001),   # Outside top boundary
            (-5.0, -5.0),      # Outside bottom-left
            (85.0, 45.0),      # Outside top-right
        ],
    )
    def test_positions_outside_each_boundary(self, x: float, y: float) -> None:
        world = World(width=80.0, height=40.0)

        assert world.is_inside(x, y) is False
        assert world.is_position_inside((x, y)) is False
        assert world.is_position_inside([x, y]) is False
        assert (x, y) not in world


class TestWorldConstrain:
    """Tests for clamping positions to the world boundaries."""

    @pytest.mark.parametrize(
        ("x", "y", "expected"),
        [
            (25.0, 15.0, (25.0, 15.0)),
            (-10.0, 15.0, (0.0, 15.0)),
            (120.0, 15.0, (80.0, 15.0)),
            (25.0, -3.5, (25.0, 0.0)),
            (25.0, 99.9, (25.0, 40.0)),
            (-1.0, -2.0, (0.0, 0.0)),
            (100.0, 50.0, (80.0, 40.0)),
            (-5.0, 60.0, (0.0, 40.0)),
            (90.0, -5.0, (80.0, 0.0)),
        ],
    )
    def test_constrain_positions(
        self,
        x: float,
        y: float,
        expected: tuple[float, float],
    ) -> None:
        world = World(width=80.0, height=40.0)

        constrained = world.constrain(x, y)
        constrained_pos = world.constrain_position((x, y))

        assert constrained == expected
        assert constrained_pos == expected
        assert isinstance(constrained[0], float)
        assert isinstance(constrained[1], float)
        assert constrained in world

    def test_constrain_normalizes_negative_zero(self) -> None:
        world = World()

        cx, cy = world.constrain(-0.0, -0.0)
        assert cx == 0.0
        assert cy == 0.0
        assert math.copysign(1.0, cx) == 1.0
        assert math.copysign(1.0, cy) == 1.0


class TestWorldInputValidation:
    """Tests for invalid coordinates and malformed position sequences."""

    @pytest.mark.parametrize("bad_coord", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_coordinates_raise_value_error(
        self, bad_coord: float
    ) -> None:
        world = World()

        with pytest.raises(ValueError):
            world.is_inside(bad_coord, 10.0)
        with pytest.raises(ValueError):
            world.is_inside(10.0, bad_coord)
        with pytest.raises(ValueError):
            world.constrain(bad_coord, 10.0)
        with pytest.raises(ValueError):
            world.constrain(10.0, bad_coord)
        with pytest.raises(ValueError):
            world.is_position_inside((bad_coord, 10.0))
        with pytest.raises(ValueError):
            world.constrain_position((10.0, bad_coord))
        with pytest.raises(ValueError):
            _ = (bad_coord, 10.0) in world

    @pytest.mark.parametrize("bad_coord", [True, False, "10", None, 1 + 2j])
    def test_invalid_type_coordinates_raise_type_error(
        self, bad_coord: object
    ) -> None:
        world = World()

        with pytest.raises(TypeError):
            world.is_inside(bad_coord, 10.0)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            world.is_inside(10.0, bad_coord)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            world.constrain(bad_coord, 10.0)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            world.constrain(10.0, bad_coord)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            world.is_position_inside((bad_coord, 10.0))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            world.constrain_position((10.0, bad_coord))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            _ = (bad_coord, 10.0) in world

    @pytest.mark.parametrize(
        "bad_seq",
        [(), (1.0,), (1.0, 2.0, 3.0), [1.0, 2.0, 3.0, 4.0]],
    )
    def test_wrong_length_position_sequences_raise_value_error(
        self, bad_seq: object
    ) -> None:
        world = World()

        with pytest.raises(ValueError):
            world.is_position_inside(bad_seq)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            world.constrain_position(bad_seq)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            _ = bad_seq in world

    @pytest.mark.parametrize(
        "bad_pos",
        [
            None,
            42,
            12.5,
            "12",
            b"12",
            bytearray(b"12"),
            {1.0, 2.0},
            {"x": 1.0, "y": 2.0},
        ],
    )
    def test_non_sequence_or_string_positions_raise_type_error(
        self, bad_pos: object
    ) -> None:
        world = World()

        with pytest.raises(TypeError):
            world.is_position_inside(bad_pos)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            world.constrain_position(bad_pos)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            _ = bad_pos in world
