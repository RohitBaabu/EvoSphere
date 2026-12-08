"""Unit tests for FoodPatch and ResourceSystem."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.environment.resources import FoodPatch, ResourceSystem
from src.environment.world import World


class TestFoodPatch:
    """Tests for FoodPatch validation and immutability."""

    def test_valid_food_patch(self) -> None:
        patch = FoodPatch(x=10, y=20.5, spread=5, peak_amount=80)

        assert patch.x == 10.0
        assert patch.y == 20.5
        assert patch.spread == 5.0
        assert patch.peak_amount == 80.0
        assert isinstance(patch.x, float)
        assert isinstance(patch.spread, float)

    def test_food_patch_is_frozen(self) -> None:
        patch = FoodPatch(x=10.0, y=20.0, spread=5.0, peak_amount=50.0)

        with pytest.raises(AttributeError):
            patch.spread = 8.0  # type: ignore[misc]

    @pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
    def test_invalid_spread_or_peak_raises_value_error(
        self, bad: float
    ) -> None:
        with pytest.raises(ValueError):
            FoodPatch(x=10.0, y=10.0, spread=bad, peak_amount=10.0)
        with pytest.raises(ValueError):
            FoodPatch(x=10.0, y=10.0, spread=5.0, peak_amount=bad)

    @pytest.mark.parametrize("bad", [True, False, "5", None, 1 + 2j])
    def test_invalid_types_raise_type_error(self, bad: object) -> None:
        with pytest.raises(TypeError):
            FoodPatch(x=bad, y=10.0, spread=5.0, peak_amount=10.0)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            FoodPatch(x=10.0, y=10.0, spread=bad, peak_amount=10.0)  # type: ignore[arg-type]


class TestResourceSystemInitialization:
    """Tests for grid geometry, reproducibility, and initialization validation."""

    def test_exact_multiple_grid_dimensions(self) -> None:
        world = World(width=100.0, height=50.0)
        rs = ResourceSystem(world, cell_size=2.0, patches=[])

        assert rs.grid_shape == (25, 50)
        assert rs.cell_dimensions == (2.0, 2.0)
        assert rs.resource_grid.shape == (25, 50)
        assert rs.capacity_grid.shape == (25, 50)

    def test_non_multiple_cell_size_tiles_world_exactly(self) -> None:
        world = World(width=10.0, height=7.0)
        rs = ResourceSystem(world, cell_size=3.0, patches=[])

        rows, cols = rs.grid_shape
        cell_w, cell_h = rs.cell_dimensions

        assert (rows, cols) == (3, 4)
        assert cell_w <= 3.0
        assert cell_h <= 3.0
        assert cols * cell_w == pytest.approx(world.width)
        assert rows * cell_h == pytest.approx(world.height)

    def test_reproducibility_with_seed(self) -> None:
        world = World(width=100.0, height=100.0)
        rs1 = ResourceSystem(world, num_patches=6, seed=42)
        rs2 = ResourceSystem(world, num_patches=6, seed=42)
        rs3 = ResourceSystem(world, num_patches=6, seed=99)

        assert rs1.patches == rs2.patches
        assert np.array_equal(rs1.capacity_grid, rs2.capacity_grid)
        assert np.array_equal(rs1.resource_grid, rs2.resource_grid)
        assert not np.array_equal(rs1.capacity_grid, rs3.capacity_grid)

    def test_grid_views_are_read_only(self) -> None:
        world = World(width=20.0, height=20.0)
        rs = ResourceSystem(world, baseline_capacity=10.0, patches=[])

        res_copy = rs.resource_grid
        cap_copy = rs.capacity_grid

        with pytest.raises(ValueError):
            res_copy[0, 0] = 999.0
        with pytest.raises(ValueError):
            cap_copy[0, 0] = 999.0

        # Enabling write on the returned copy must not mutate internal state
        res_copy.setflags(write=True)
        cap_copy.setflags(write=True)
        res_copy[0, 0] = 999.0
        cap_copy[0, 0] = 999.0

        assert rs.get_resource_at(0.5, 0.5) == pytest.approx(10.0)
        assert rs.get_capacity_at(0.5, 0.5) == pytest.approx(10.0)

    def test_initial_fill_ratio_and_baseline(self) -> None:
        world = World(width=10.0, height=10.0)
        rs = ResourceSystem(
            world,
            cell_size=1.0,
            max_capacity=100.0,
            baseline_capacity=20.0,
            patches=[],
            initial_fill_ratio=0.5,
        )

        assert np.allclose(rs.capacity_grid, 20.0)
        assert np.allclose(rs.resource_grid, 10.0)
        assert rs.total_capacity == pytest.approx(2000.0)
        assert rs.total_resources == pytest.approx(1000.0)

    def test_invalid_init_arguments(self) -> None:
        world = World()

        with pytest.raises(TypeError):
            ResourceSystem("not a world")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ResourceSystem(world, cell_size=0.0)
        with pytest.raises(ValueError):
            ResourceSystem(world, max_capacity=-10.0)
        with pytest.raises(ValueError):
            ResourceSystem(world, regeneration_rate=-0.1)
        with pytest.raises(ValueError):
            ResourceSystem(world, max_capacity=50.0, baseline_capacity=60.0)
        with pytest.raises(ValueError):
            ResourceSystem(world, initial_fill_ratio=1.2)
        with pytest.raises(ValueError):
            ResourceSystem(world, num_patches=-1)
        with pytest.raises(TypeError):
            ResourceSystem(world, num_patches=True)
        with pytest.raises(ValueError):
            ResourceSystem(world, patch_spread_range=(10.0, 5.0))
        with pytest.raises(ValueError):
            ResourceSystem(world, patch_peak_range=(10.0, 5.0))
        with pytest.raises(TypeError):
            ResourceSystem(world, seed=True)
        with pytest.raises(TypeError):
            ResourceSystem(world, seed=False)
        with pytest.raises(TypeError):
            ResourceSystem(world, seed=1.5)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ResourceSystem(world, seed="42")  # type: ignore[arg-type]

        # Valid integer seeds including 0 and None are accepted
        assert ResourceSystem(world, num_patches=1, seed=0).patches is not None
        assert ResourceSystem(world, num_patches=1, seed=None).patches is not None

    @pytest.mark.parametrize("bad_num", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_init_arguments_raise_value_error(
        self, bad_num: float
    ) -> None:
        world = World()

        with pytest.raises(ValueError):
            ResourceSystem(world, cell_size=bad_num)
        with pytest.raises(ValueError):
            ResourceSystem(world, max_capacity=bad_num)
        with pytest.raises(ValueError):
            ResourceSystem(world, regeneration_rate=bad_num)
        with pytest.raises(ValueError):
            ResourceSystem(world, baseline_capacity=bad_num)
        with pytest.raises(ValueError):
            ResourceSystem(world, initial_fill_ratio=bad_num)
        with pytest.raises(ValueError):
            ResourceSystem(world, patch_spread_range=(1.0, bad_num))
        with pytest.raises(ValueError):
            ResourceSystem(world, patch_peak_range=(1.0, bad_num))

    @pytest.mark.parametrize("bad_type", [True, False, "1", None, 1 + 2j])
    def test_invalid_type_init_arguments_raise_type_error(
        self, bad_type: object
    ) -> None:
        world = World()

        with pytest.raises(TypeError):
            ResourceSystem(world, cell_size=bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ResourceSystem(world, max_capacity=bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ResourceSystem(world, regeneration_rate=bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ResourceSystem(world, baseline_capacity=bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ResourceSystem(world, initial_fill_ratio=bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ResourceSystem(world, patch_spread_range=(1.0, bad_type))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ResourceSystem(world, patch_peak_range=(1.0, bad_type))  # type: ignore[arg-type]


class TestPatchesAndQueries:
    """Tests for localized Gaussian patches, add_patch, and boundary queries."""

    def test_localized_patch_distribution(self) -> None:
        world = World(width=50.0, height=50.0)
        patch = FoodPatch(x=25.0, y=25.0, spread=3.0, peak_amount=80.0)
        rs = ResourceSystem(world, cell_size=1.0, max_capacity=100.0, patches=[patch])

        center_val = rs.get_resource_at(25.0, 25.0)
        near_val = rs.get_resource_at(27.0, 25.0)
        far_val = rs.get_resource_at(2.0, 2.0)

        assert center_val > near_val > far_val
        assert far_val < 1e-6

    def test_overlapping_patches_respect_per_cell_max_capacity(self) -> None:
        world = World(width=20.0, height=20.0)
        p1 = FoodPatch(x=10.0, y=10.0, spread=4.0, peak_amount=90.0)
        p2 = FoodPatch(x=10.0, y=10.0, spread=4.0, peak_amount=90.0)
        rs = ResourceSystem(
            world, cell_size=1.0, max_capacity=100.0, patches=[p1, p2]
        )

        assert np.all(rs.capacity_grid <= 100.0)
        assert np.all(rs.resource_grid <= 100.0)
        assert rs.get_capacity_at(10.5, 10.5) == pytest.approx(100.0)

    def test_add_patch_fill_true_and_false(self) -> None:
        world = World(width=20.0, height=20.0)
        p1 = FoodPatch(x=5.0, y=5.0, spread=2.0, peak_amount=40.0)
        rs_fill = ResourceSystem(
            world, cell_size=1.0, max_capacity=60.0, patches=[p1]
        )
        rs_nofill = ResourceSystem(
            world, cell_size=1.0, max_capacity=60.0, patches=[p1]
        )

        # Partially deplete existing food at (5.5, 5.5)
        rs_fill.consume(5.5, 5.5, 15.0)
        rs_nofill.consume(5.5, 5.5, 15.0)
        before_nofill = rs_nofill.resource_grid.copy()

        p2 = FoodPatch(x=15.0, y=15.0, spread=2.0, peak_amount=50.0)
        rs_fill.add_patch(p2, fill=True)
        rs_nofill.add_patch(p2, fill=False)

        assert np.array_equal(rs_fill.capacity_grid, rs_nofill.capacity_grid)
        assert np.all(rs_fill.resource_grid <= rs_fill.capacity_grid)
        assert np.all(rs_nofill.resource_grid <= rs_nofill.capacity_grid)

        # fill=True populates the new patch
        assert rs_fill.get_resource_at(15.5, 15.5) > 40.0
        # fill=False preserves existing resource quantities
        assert np.array_equal(rs_nofill.resource_grid, before_nofill)
        assert rs_nofill.get_resource_at(15.5, 15.5) < 1e-3

    def test_add_patch_validation(self) -> None:
        world = World(width=20.0, height=20.0)
        rs = ResourceSystem(world, patches=[])

        with pytest.raises(TypeError):
            rs.add_patch("invalid")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            rs.add_patch(FoodPatch(10.0, 10.0, 2.0, 10.0), fill="yes")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            rs.add_patch(FoodPatch(25.0, 10.0, 2.0, 10.0))

    @pytest.mark.parametrize("tiny_spread", [1e-170, 1e-308])
    def test_tiny_spread_does_not_produce_nan_or_inf(
        self, tiny_spread: float
    ) -> None:
        world = World(width=10.0, height=10.0)
        patch = FoodPatch(
            x=0.5, y=0.5, spread=tiny_spread, peak_amount=50.0
        )
        rs = ResourceSystem(
            world, cell_size=1.0, max_capacity=100.0, patches=[patch]
        )

        assert np.all(np.isfinite(rs.capacity_grid))
        assert np.all(np.isfinite(rs.resource_grid))
        assert rs.get_capacity_at(0.5, 0.5) == pytest.approx(50.0)
        assert rs.get_capacity_at(1.5, 1.5) == 0.0

    def test_boundary_and_out_of_bounds_queries(self) -> None:
        world = World(width=20.0, height=10.0)
        rs = ResourceSystem(
            world, cell_size=1.0, baseline_capacity=15.0, patches=[]
        )

        # Inclusive bounds [0, width] x [0, height] succeed
        assert rs.get_resource_at(0.0, 0.0) == pytest.approx(15.0)
        assert rs.get_resource_at(20.0, 10.0) == pytest.approx(15.0)
        assert rs.get_capacity_at(20.0, 0.0) == pytest.approx(15.0)

        for bad_x, bad_y in [(-0.01, 5.0), (20.01, 5.0), (5.0, -0.01), (5.0, 10.01)]:
            with pytest.raises(ValueError):
                rs.get_resource_at(bad_x, bad_y)
            with pytest.raises(ValueError):
                rs.get_capacity_at(bad_x, bad_y)
            with pytest.raises(ValueError):
                rs.consume(bad_x, bad_y, 1.0)


class TestConsumptionAndRegeneration:
    """Tests for point/radial consumption, regeneration, and reset."""

    def test_point_consumption(self) -> None:
        world = World(width=10.0, height=10.0)
        rs = ResourceSystem(
            world, cell_size=1.0, baseline_capacity=10.0, patches=[]
        )

        taken_1 = rs.consume(3.2, 4.7, 4.0)
        assert taken_1 == pytest.approx(4.0)
        assert rs.get_resource_at(3.2, 4.7) == pytest.approx(6.0)

        taken_2 = rs.consume(3.2, 4.7, 10.0)
        assert taken_2 == pytest.approx(6.0)
        assert rs.get_resource_at(3.2, 4.7) == pytest.approx(0.0)

        taken_3 = rs.consume(3.2, 4.7, 5.0)
        assert taken_3 == 0.0

        assert rs.consume(1.0, 1.0, 0.0) == 0.0

    def test_radial_consumption_distributes_and_respects_availability(self) -> None:
        world = World(width=10.0, height=10.0)
        rs = ResourceSystem(
            world, cell_size=1.0, baseline_capacity=10.0, patches=[]
        )

        before_total = rs.total_resources
        # Consume partial amount within radius
        taken = rs.consume(5.0, 5.0, 25.0, radius=2.0)

        assert taken == pytest.approx(25.0)
        assert rs.total_resources == pytest.approx(before_total - 25.0)
        assert np.all(rs.resource_grid >= 0.0)

        # Deplete center cell first, then consume enough to spill over into neighbors
        rs.consume(5.5, 5.5, 10.0, radius=0.0)
        before_spill = rs.total_resources
        taken_spill = rs.consume(5.5, 5.5, 30.0, radius=1.5)

        assert taken_spill == pytest.approx(30.0)
        assert rs.total_resources == pytest.approx(before_spill - 30.0)
        assert np.all(rs.resource_grid >= 0.0)

    def test_radial_consumption_caps_at_total_available_in_disc(self) -> None:
        world = World(width=10.0, height=10.0)
        rs = ResourceSystem(
            world, cell_size=1.0, baseline_capacity=5.0, patches=[]
        )

        before = rs.total_resources
        taken = rs.consume(5.0, 5.0, 10_000.0, radius=1.5)

        assert taken < 10_000.0
        assert taken > 0.0
        assert rs.total_resources == pytest.approx(before - taken)
        assert np.all(rs.resource_grid >= 0.0)

    def test_tiny_radius_falls_back_to_containing_cell(self) -> None:
        world = World(width=10.0, height=10.0)
        rs = ResourceSystem(
            world, cell_size=1.0, baseline_capacity=10.0, patches=[]
        )

        # Near cell corner where cell center (0.5, 0.5) is ~0.64 units away
        taken = rs.consume(0.05, 0.05, 3.0, radius=0.1)
        assert taken == pytest.approx(3.0)
        assert rs.get_resource_at(0.05, 0.05) == pytest.approx(7.0)

    def test_radial_consumption_extremely_large_radius(self) -> None:
        world = World(width=100.0, height=100.0)
        rs = ResourceSystem(
            world, cell_size=0.5, baseline_capacity=10.0, patches=[]
        )

        before = rs.total_resources
        taken = rs.consume(50.0, 50.0, 250.0, radius=1e308)

        assert taken == pytest.approx(250.0)
        assert rs.total_resources == pytest.approx(before - taken)

    def test_radial_consumption_sub_1e12_amount_and_conservation(self) -> None:
        world = World(width=10.0, height=10.0)
        rs = ResourceSystem(
            world, cell_size=1.0, baseline_capacity=1.0, patches=[]
        )

        before = rs.total_resources
        taken = rs.consume(5.0, 5.0, 1e-13, radius=2.0)

        assert taken == pytest.approx(1e-13, rel=1e-3)
        assert before - rs.total_resources == pytest.approx(taken, rel=1e-3)
        assert np.all(rs.resource_grid >= 0.0)

    def test_exponential_regeneration_formula_and_step_invariance(self) -> None:
        world = World(width=10.0, height=10.0)
        rate = 0.2
        rs1 = ResourceSystem(
            world,
            cell_size=1.0,
            max_capacity=100.0,
            baseline_capacity=50.0,
            regeneration_rate=rate,
            patches=[],
            initial_fill_ratio=0.0,
        )
        rs2 = ResourceSystem(
            world,
            cell_size=1.0,
            max_capacity=100.0,
            baseline_capacity=50.0,
            regeneration_rate=rate,
            patches=[],
            initial_fill_ratio=0.0,
        )

        # Exact closed-form check after dt=1.0 from R=0, K=50
        rs1.regenerate(dt=1.0)
        expected = 50.0 * (1.0 - math.exp(-rate * 1.0))
        assert rs1.get_resource_at(5.0, 5.0) == pytest.approx(expected)

        # Time-step invariance: two dt=0.5 steps equal one dt=1.0 step
        rs2.regenerate(dt=0.5)
        rs2.regenerate(dt=0.5)
        assert np.allclose(rs1.resource_grid, rs2.resource_grid)

        # Zero dt is a no-op
        snapshot = rs1.resource_grid.copy()
        rs1.regenerate(dt=0.0)
        assert np.array_equal(rs1.resource_grid, snapshot)

    def test_regeneration_preserves_patch_localization_and_bounds(self) -> None:
        world = World(width=30.0, height=30.0)
        patch = FoodPatch(x=15.0, y=15.0, spread=2.0, peak_amount=80.0)
        rs = ResourceSystem(
            world,
            cell_size=1.0,
            max_capacity=80.0,
            regeneration_rate=0.5,
            patches=[patch],
            initial_fill_ratio=0.0,
        )

        rs.regenerate(dt=5.0)
        assert rs.get_resource_at(15.5, 15.5) > 50.0
        assert rs.get_resource_at(0.5, 0.5) < 1e-6
        assert np.all(rs.resource_grid <= rs.capacity_grid)

    def test_regeneration_tiny_large_dt_and_zero_rate(self) -> None:
        world = World(width=4.0, height=4.0)
        rs_tiny = ResourceSystem(
            world,
            cell_size=1.0,
            baseline_capacity=100.0,
            regeneration_rate=1.0,
            patches=[],
            initial_fill_ratio=0.0,
        )
        rs_tiny.regenerate(dt=1e-18)
        assert rs_tiny.get_resource_at(0.5, 0.5) == pytest.approx(100.0 * 1e-18)

        rs_large = ResourceSystem(
            world,
            cell_size=1.0,
            baseline_capacity=100.0,
            regeneration_rate=1.0,
            patches=[],
            initial_fill_ratio=0.0,
        )
        rs_large.regenerate(dt=1e308)
        assert np.all(np.isfinite(rs_large.resource_grid))
        assert np.allclose(rs_large.resource_grid, 100.0)

        rs_zero_rate = ResourceSystem(
            world,
            cell_size=1.0,
            baseline_capacity=100.0,
            regeneration_rate=0.0,
            patches=[],
            initial_fill_ratio=0.0,
        )
        rs_zero_rate.regenerate(dt=100.0)
        assert np.all(rs_zero_rate.resource_grid == 0.0)

    def test_reset_and_method_validation(self) -> None:
        world = World(width=10.0, height=10.0)
        rs = ResourceSystem(
            world, cell_size=1.0, baseline_capacity=40.0, patches=[]
        )
        rs.consume(5.0, 5.0, 20.0)
        rs.reset(fill_ratio=0.25)
        assert np.allclose(rs.resource_grid, 10.0)

        with pytest.raises(ValueError):
            rs.consume(5.0, 5.0, -1.0)
        with pytest.raises(ValueError):
            rs.consume(5.0, 5.0, 1.0, radius=-0.5)
        with pytest.raises(ValueError):
            rs.regenerate(dt=-1.0)
        with pytest.raises(ValueError):
            rs.reset(fill_ratio=1.5)
        with pytest.raises(TypeError):
            rs.regenerate(dt=True)

        for bad_num in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                rs.get_resource_at(bad_num, 5.0)
            with pytest.raises(ValueError):
                rs.get_capacity_at(5.0, bad_num)
            with pytest.raises(ValueError):
                rs.consume(bad_num, 5.0, 1.0)
            with pytest.raises(ValueError):
                rs.consume(5.0, 5.0, bad_num)
            with pytest.raises(ValueError):
                rs.consume(5.0, 5.0, 1.0, radius=bad_num)
            with pytest.raises(ValueError):
                rs.regenerate(dt=bad_num)
            with pytest.raises(ValueError):
                rs.reset(fill_ratio=bad_num)

        for bad_type in (True, False, "5", None, 1 + 2j):
            with pytest.raises(TypeError):
                rs.get_resource_at(bad_type, 5.0)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                rs.get_capacity_at(5.0, bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                rs.consume(bad_type, 5.0, 1.0)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                rs.consume(5.0, 5.0, bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                rs.consume(5.0, 5.0, 1.0, radius=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                rs.regenerate(dt=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                rs.reset(fill_ratio=bad_type)  # type: ignore[arg-type]
