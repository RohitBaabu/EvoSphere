"""Unit tests for Organism, OrganismConfig, and OrganismIDAllocator."""

from __future__ import annotations

import math

import pytest

from src.agents.organism import Organism, OrganismConfig, OrganismIDAllocator
from src.environment.resources import FoodPatch, ResourceSystem
from src.environment.world import World


class TestOrganismIDAllocator:
    """Tests for isolated organism ID allocation."""

    def test_sequential_allocation_and_reset(self) -> None:
        alloc = OrganismIDAllocator()
        assert alloc.next_id == 1
        assert alloc.is_used(1) is False
        assert [alloc.allocate(), alloc.allocate(), alloc.allocate()] == [1, 2, 3]
        assert alloc.is_used(2) is True
        assert alloc.is_used(4) is False
        assert alloc.next_id == 4

        alloc.reset(start=10)
        assert alloc.is_used(1) is False
        assert alloc.next_id == 10
        assert alloc.allocate() == 10
        assert alloc.is_used(10) is True

        with pytest.raises(TypeError):
            alloc.is_used(True)
        with pytest.raises(ValueError):
            alloc.is_used(0)

    def test_independent_allocators_are_reproducible(self) -> None:
        alloc_a = OrganismIDAllocator()
        alloc_b = OrganismIDAllocator()

        ids_a = [alloc_a.allocate() for _ in range(5)]
        ids_b = [alloc_b.allocate() for _ in range(5)]
        assert ids_a == ids_b == [1, 2, 3, 4, 5]

    def test_explicit_then_automatic_id_no_collision_on_allocator(self) -> None:
        alloc = OrganismIDAllocator()
        o1 = Organism(1.0, 1.0, organism_id=1, id_allocator=alloc)
        o2 = Organism(2.0, 2.0, id_allocator=alloc)
        o3 = Organism(3.0, 3.0, organism_id=5, id_allocator=alloc)
        o4 = Organism(4.0, 4.0, id_allocator=alloc)

        assert [o1.id, o2.id, o3.id, o4.id] == [1, 2, 5, 3]

    def test_automatic_then_explicit_id_collision_rejected_on_allocator(
        self,
    ) -> None:
        alloc = OrganismIDAllocator()
        auto_org = Organism(1.0, 1.0, id_allocator=alloc)

        with pytest.raises(ValueError):
            Organism(2.0, 2.0, organism_id=auto_org.id, id_allocator=alloc)

    def test_default_allocator_prevents_collisions_in_both_orders(self) -> None:
        # Order 1: explicit ID first, automatic ID second
        probe = Organism(0.0, 0.0)
        explicit_next = probe.id + 1
        explicit_org = Organism(1.0, 1.0, organism_id=explicit_next)
        auto_after = Organism(2.0, 2.0)

        assert explicit_org.id == explicit_next
        assert auto_after.id != explicit_next
        assert auto_after.id == explicit_next + 1

        # Order 2: automatic ID first, explicit ID second
        auto_first = Organism(3.0, 3.0, energy=90.0)
        with pytest.raises(ValueError):
            Organism(4.0, 4.0, organism_id=auto_first.id)
        with pytest.raises(ValueError):
            auto_first.reproduce(organism_id=auto_first.id)
        # Failed reproduce leaves parent energy untouched
        assert auto_first.energy == 90.0

    def test_simulation_owned_allocators_stay_independent(self) -> None:
        sim_a = OrganismIDAllocator()
        sim_b = OrganismIDAllocator()

        parent_a = Organism(10.0, 10.0, energy=90.0, id_allocator=sim_a)
        parent_b = Organism(10.0, 10.0, energy=90.0, id_allocator=sim_b)
        child_a = parent_a.reproduce()
        child_b = parent_b.reproduce()

        assert child_a is not None and child_b is not None
        assert (parent_a.id, child_a.id) == (1, 2)
        assert (parent_b.id, child_b.id) == (1, 2)

    @pytest.mark.parametrize("bad_start", [0, -1, -10])
    def test_invalid_start_value_raises_value_error(
        self, bad_start: int
    ) -> None:
        with pytest.raises(ValueError):
            OrganismIDAllocator(start=bad_start)

        alloc = OrganismIDAllocator()
        with pytest.raises(ValueError):
            alloc.reset(start=bad_start)

    @pytest.mark.parametrize("bad_start", [True, False, 1.5, "1", None])
    def test_invalid_start_type_raises_type_error(
        self, bad_start: object
    ) -> None:
        with pytest.raises(TypeError):
            OrganismIDAllocator(start=bad_start)  # type: ignore[arg-type]


class TestOrganismConfigAndInitialization:
    """Tests for OrganismConfig validation and Organism construction."""

    def test_default_config_and_organism_state(self) -> None:
        org = Organism(10.0, 20.0, organism_id=101)

        assert org.id == 101
        assert org.x == 10.0
        assert org.y == 20.0
        assert org.position == (10.0, 20.0)
        assert org.heading == 0.0
        assert org.speed == 0.0
        assert org.energy == 50.0
        assert org.max_energy == 100.0
        assert org.age == 0.0
        assert org.alive is True
        assert org.config == OrganismConfig()
        assert "Organism(id=101" in repr(org)

    def test_automatic_id_assignment_is_unique(self) -> None:
        org1 = Organism(1.0, 1.0)
        org2 = Organism(2.0, 2.0)

        assert isinstance(org1.id, int)
        assert isinstance(org2.id, int)
        assert org2.id == org1.id + 1

    def test_read_only_properties_cannot_be_assigned(self) -> None:
        org = Organism(1.0, 2.0, organism_id=1, id_allocator=OrganismIDAllocator())

        for attr, val in [
            ("id", 2),
            ("x", 5.0),
            ("y", 5.0),
            ("position", (5.0, 5.0)),
            ("heading", 1.0),
            ("speed", 1.0),
            ("energy", 10.0),
            ("max_energy", 200.0),
            ("age", 5.0),
            ("alive", False),
            ("config", OrganismConfig()),
        ]:
            with pytest.raises(AttributeError):
                setattr(org, attr, val)

    def test_config_validation(self) -> None:
        with pytest.raises(ValueError):
            OrganismConfig(max_energy=0.0)
        with pytest.raises(ValueError):
            OrganismConfig(max_energy=50.0, initial_energy=60.0)
        with pytest.raises(ValueError):
            OrganismConfig(initial_energy=0.0)
        with pytest.raises(ValueError):
            OrganismConfig(max_speed=0.0)
        with pytest.raises(ValueError):
            OrganismConfig(max_turn_rate=-0.1)
        with pytest.raises(ValueError):
            OrganismConfig(basal_metabolism=-1.0)
        with pytest.raises(ValueError):
            OrganismConfig(movement_cost_rate=-0.1)
        with pytest.raises(ValueError):
            OrganismConfig(eat_rate=-1.0)
        with pytest.raises(ValueError):
            OrganismConfig(eat_radius=-0.1)
        with pytest.raises(ValueError):
            OrganismConfig(energy_per_resource=0.0)
        with pytest.raises(ValueError):
            OrganismConfig(max_energy=50.0, reproduction_threshold=60.0)
        with pytest.raises(ValueError):
            OrganismConfig(offspring_energy_fraction=1.0)
        with pytest.raises(ValueError):
            OrganismConfig(offspring_energy_fraction=0.0)
        with pytest.raises(ValueError):
            OrganismConfig(reproduction_efficiency=0.0)
        with pytest.raises(ValueError):
            OrganismConfig(reproduction_efficiency=1.1)

        for bad_num in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                OrganismConfig(max_energy=bad_num)
            with pytest.raises(ValueError):
                OrganismConfig(initial_energy=bad_num)
            with pytest.raises(ValueError):
                OrganismConfig(max_speed=bad_num)
            with pytest.raises(ValueError):
                OrganismConfig(max_turn_rate=bad_num)
            with pytest.raises(ValueError):
                OrganismConfig(basal_metabolism=bad_num)
            with pytest.raises(ValueError):
                OrganismConfig(movement_cost_rate=bad_num)
            with pytest.raises(ValueError):
                OrganismConfig(eat_rate=bad_num)
            with pytest.raises(ValueError):
                OrganismConfig(eat_radius=bad_num)
            with pytest.raises(ValueError):
                OrganismConfig(energy_per_resource=bad_num)
            with pytest.raises(ValueError):
                OrganismConfig(reproduction_threshold=bad_num)
            with pytest.raises(ValueError):
                OrganismConfig(offspring_energy_fraction=bad_num)
            with pytest.raises(ValueError):
                OrganismConfig(reproduction_efficiency=bad_num)

        for bad_type in (True, False, "1", None, 1 + 2j):
            with pytest.raises(TypeError):
                OrganismConfig(max_energy=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                OrganismConfig(initial_energy=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                OrganismConfig(max_speed=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                OrganismConfig(max_turn_rate=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                OrganismConfig(basal_metabolism=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                OrganismConfig(movement_cost_rate=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                OrganismConfig(eat_rate=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                OrganismConfig(eat_radius=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                OrganismConfig(energy_per_resource=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                OrganismConfig(reproduction_threshold=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                OrganismConfig(offspring_energy_fraction=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                OrganismConfig(reproduction_efficiency=bad_type)  # type: ignore[arg-type]

    def test_organism_init_validation(self) -> None:
        with pytest.raises(TypeError):
            Organism(1.0, 1.0, config="bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            Organism(1.0, 1.0, id_allocator="bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            Organism(1.0, 1.0, organism_id=True)
        with pytest.raises(ValueError):
            Organism(1.0, 1.0, organism_id=0)
        with pytest.raises(ValueError):
            Organism(1.0, 1.0, energy=0.0)
        with pytest.raises(ValueError):
            Organism(1.0, 1.0, energy=150.0)
        with pytest.raises(ValueError):
            Organism(1.0, 1.0, speed=-1.0)

        for bad_num in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                Organism(bad_num, 1.0)
            with pytest.raises(ValueError):
                Organism(1.0, bad_num)
            with pytest.raises(ValueError):
                Organism(1.0, 1.0, heading=bad_num)
            with pytest.raises(ValueError):
                Organism(1.0, 1.0, speed=bad_num)
            with pytest.raises(ValueError):
                Organism(1.0, 1.0, energy=bad_num)

        for bad_type in (True, False, "1", None, 1 + 2j):
            with pytest.raises(TypeError):
                Organism(bad_type, 1.0)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                Organism(1.0, bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                Organism(1.0, 1.0, heading=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                Organism(1.0, 1.0, speed=bad_type)  # type: ignore[arg-type]
            if bad_type is not None:
                with pytest.raises(TypeError):
                    Organism(1.0, 1.0, energy=bad_type)  # type: ignore[arg-type]


class TestMovementAndBoundaries:
    """Tests for steering, speed clamping, kinematics, and world boundaries."""

    def test_heading_normalization_and_turn_rate_limit(self) -> None:
        cfg = OrganismConfig(max_turn_rate=math.pi / 2)
        org = Organism(
            10.0,
            10.0,
            heading=0.0,
            config=cfg,
            organism_id=1,
            id_allocator=OrganismIDAllocator(),
        )

        applied = org.turn(math.pi, dt=1.0)
        assert applied == pytest.approx(math.pi / 2)
        assert org.heading == pytest.approx(math.pi / 2)

        applied_neg = org.turn(-math.pi, dt=0.5)
        assert applied_neg == pytest.approx(-math.pi / 4)
        assert org.heading == pytest.approx(math.pi / 4)

        # Zero dt applies no turn
        assert org.turn(1.0, dt=0.0) == 0.0

        # Direct heading wraps into [-pi, pi]
        org.set_heading(2.5 * math.pi)
        assert org.heading == pytest.approx(math.pi / 2)

    def test_speed_clamping_and_continuous_movement(self) -> None:
        world = World(width=100.0, height=100.0)
        cfg = OrganismConfig(max_speed=5.0, movement_cost_rate=0.4)
        org = Organism(
            10.0,
            20.0,
            heading=math.pi / 3,
            speed=12.0,  # Clamped to max_speed=5.0
            energy=50.0,
            config=cfg,
            organism_id=1,
            id_allocator=OrganismIDAllocator(),
        )

        assert org.speed == 5.0
        dist = org.move(world, dt=2.0)

        assert dist == pytest.approx(10.0)
        assert org.x == pytest.approx(10.0 + 10.0 * math.cos(math.pi / 3))
        assert org.y == pytest.approx(20.0 + 10.0 * math.sin(math.pi / 3))
        assert org.energy == pytest.approx(50.0 - 0.4 * 10.0)

    def test_boundary_clamping_charges_attempted_distance(self) -> None:
        world = World(width=20.0, height=20.0)
        cfg = OrganismConfig(max_speed=10.0, movement_cost_rate=0.5)
        # Diagonal movement hitting right wall at x=20 while sliding along +y
        org = Organism(
            18.0,
            10.0,
            heading=math.pi / 4,
            speed=10.0,
            energy=50.0,
            config=cfg,
            organism_id=1,
            id_allocator=OrganismIDAllocator(),
        )

        actual_dist = org.move(world, dt=1.0)
        expected_y = 10.0 + 10.0 * math.sin(math.pi / 4)
        expected_actual = math.hypot(20.0 - 18.0, expected_y - 10.0)

        assert org.x == 20.0
        assert org.y == pytest.approx(expected_y)
        assert org.heading == pytest.approx(math.pi / 4)
        assert actual_dist == pytest.approx(expected_actual)
        # Energy cost uses attempted travel distance (10.0), not clamped distance
        assert org.energy == pytest.approx(50.0 - 0.5 * 10.0)

    def test_large_finite_dt_movement_clamps_without_inf_or_nan(self) -> None:
        world = World(width=100.0, height=80.0)

        # Zero movement cost: arrives cleanly at boundary with finite energy
        cfg_free = OrganismConfig(max_speed=10.0, movement_cost_rate=0.0)
        org_free = Organism(
            25.0,
            30.0,
            heading=0.0,
            speed=10.0,
            energy=50.0,
            config=cfg_free,
            id_allocator=OrganismIDAllocator(),
        )
        dist = org_free.move(world, dt=1e308)
        assert org_free.position == (100.0, 30.0)
        assert dist == pytest.approx(75.0)
        assert math.isfinite(org_free.energy) and org_free.energy == 50.0
        assert org_free.alive is True

        # Positive movement cost: clamps to corner and exhausts energy cleanly
        cfg_cost = OrganismConfig(max_speed=10.0, movement_cost_rate=0.2)
        org_cost = Organism(
            25.0,
            30.0,
            heading=math.pi / 4,
            speed=10.0,
            energy=50.0,
            config=cfg_cost,
            id_allocator=OrganismIDAllocator(),
        )
        dist_cost = org_cost.move(world, dt=1e308)
        assert org_cost.position == (100.0, 80.0)
        assert math.isfinite(dist_cost)
        assert org_cost.energy == 0.0
        assert org_cost.alive is False


class TestFeedingMetabolismAndDeath:
    """Tests for feeding, energy capping, starvation, and permanent death."""

    def test_feeding_converts_food_and_caps_at_max_energy(self) -> None:
        world = World(width=20.0, height=20.0)
        resources = ResourceSystem(
            world,
            cell_size=1.0,
            max_capacity=100.0,
            baseline_capacity=50.0,
            patches=[],
        )
        cfg = OrganismConfig(
            max_energy=100.0,
            initial_energy=95.0,
            eat_rate=20.0,
            eat_radius=0.0,
            energy_per_resource=2.0,
        )
        org = Organism(
            5.5, 5.5, config=cfg, organism_id=1, id_allocator=OrganismIDAllocator()
        )

        before_food = resources.total_resources
        gained = org.eat(resources, dt=1.0)

        # Only 2.5 food units needed to gain 5.0 energy and reach max_energy=100.0
        assert gained == pytest.approx(5.0)
        assert org.energy == pytest.approx(100.0)
        assert before_food - resources.total_resources == pytest.approx(2.5)

        # Already full: does not consume any food
        assert org.eat(resources, dt=1.0) == 0.0
        assert before_food - resources.total_resources == pytest.approx(2.5)

    def test_starvation_and_permanent_death(self) -> None:
        world = World(width=20.0, height=20.0)
        resources = ResourceSystem(
            world, cell_size=1.0, baseline_capacity=50.0, patches=[]
        )
        cfg = OrganismConfig(basal_metabolism=5.0, movement_cost_rate=1.0)
        org = Organism(
            5.5,
            5.5,
            speed=2.0,
            energy=3.0,
            config=cfg,
            organism_id=1,
            id_allocator=OrganismIDAllocator(),
        )

        spent = org.metabolize(dt=1.0)
        assert spent == pytest.approx(3.0)
        assert org.energy == 0.0
        assert org.alive is False

        # Dead organism cannot act, consume food, revive, or age
        before_food = resources.total_resources
        pos_before = org.position
        heading_before = org.heading
        speed_before = org.speed

        org.set_heading(1.2)
        org.set_speed(4.0)
        assert org.turn(0.5, dt=1.0) == 0.0
        assert org.move(world, dt=1.0) == 0.0
        assert org.eat(resources, dt=1.0) == 0.0
        assert org.metabolize(dt=1.0) == 0.0
        assert org.reproduce() is None
        assert org.step(world, resources, dt=1.0, turn=0.5, target_speed=4.0) == 0.0

        assert org.alive is False
        assert org.energy == 0.0
        assert org.age == 0.0
        assert org.position == pos_before
        assert org.heading == heading_before
        assert org.speed == speed_before
        assert resources.total_resources == before_food

    def test_sub_ulp_energy_deduction_returns_zero(self) -> None:
        world = World(width=20.0, height=20.0)
        cfg = OrganismConfig(
            max_energy=100.0,
            initial_energy=100.0,
            basal_metabolism=1e-18,
            movement_cost_rate=1e-18,
            max_speed=1.0,
        )
        org = Organism(
            5.0, 5.0, speed=1.0, config=cfg, id_allocator=OrganismIDAllocator()
        )

        # At energy=100.0, cost=1e-18 is below 0.5 * ulp(100.0), so energy is unchanged
        spent_basal = org.metabolize(dt=1.0)
        spent_move_before = org.energy
        org.move(world, dt=1.0)
        assert spent_basal == 0.0
        assert org.energy == 100.0
        assert spent_move_before - org.energy == 0.0


class TestReproduction:
    """Tests for energy threshold, division, inheritance, and offspring placement."""

    def test_reproduction_threshold_and_energy_division(self) -> None:
        cfg = OrganismConfig(
            max_energy=100.0,
            initial_energy=79.9,
            reproduction_threshold=80.0,
            offspring_energy_fraction=0.4,
            reproduction_efficiency=0.9,
            max_speed=7.5,
        )
        alloc = OrganismIDAllocator()
        parent = Organism(
            12.0,
            18.0,
            heading=1.0,
            speed=3.0,
            config=cfg,
            organism_id=10,
            id_allocator=alloc,
        )

        assert parent.can_reproduce() is False
        assert parent.reproduce() is None

        parent_ready = Organism(
            12.0,
            18.0,
            heading=1.0,
            speed=3.0,
            energy=80.0,
            config=cfg,
            organism_id=11,
            id_allocator=alloc,
        )
        assert parent_ready.can_reproduce() is True

        child = parent_ready.reproduce(organism_id=12)
        assert child is not None
        assert child.id == 12
        assert child.position == (12.0, 18.0)
        assert child.heading == parent_ready.heading
        assert child.speed == 0.0
        assert child.age == 0.0
        assert child.alive is True
        assert child.config == cfg
        assert parent_ready.energy == pytest.approx(48.0)
        assert child.energy == pytest.approx(80.0 * 0.4 * 0.9)
        assert parent_ready.alive is True

    def test_reproduce_accepts_explicit_offspring_position(self) -> None:
        parent = Organism(
            10.0,
            10.0,
            energy=90.0,
            organism_id=1,
            id_allocator=OrganismIDAllocator(),
        )

        # Organism validates finite numeric coords without checking World bounds
        child = parent.reproduce(offspring_position=(-2.5, 150.0), organism_id=2)
        assert child is not None
        assert child.position == (-2.5, 150.0)

        with pytest.raises(TypeError):
            parent.reproduce(offspring_position="12")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            parent.reproduce(offspring_position=(1.0,))
        with pytest.raises(ValueError):
            parent.reproduce(offspring_position=(float("nan"), 1.0))
        with pytest.raises(TypeError):
            parent.reproduce(offspring_position=(True, 1.0))

    def test_reproduce_underflow_fails_safely_without_mutating_parent(
        self,
    ) -> None:
        cfg = OrganismConfig(
            max_energy=1e-307,
            initial_energy=1e-308,
            reproduction_threshold=1e-308,
            offspring_energy_fraction=1e-10,
            reproduction_efficiency=1e-10,
        )
        parent = Organism(
            10.0,
            10.0,
            energy=1e-308,
            config=cfg,
            id_allocator=OrganismIDAllocator(),
        )
        assert parent.can_reproduce() is True

        child = parent.reproduce()
        assert child is None
        assert parent.energy == 1e-308
        assert parent.alive is True


class TestStepOrderAndReturnValue:
    """Tests for exact step() execution order, aging, and net energy return."""

    def test_step_order_death_during_movement_skips_feeding_and_advances_age(
        self,
    ) -> None:
        world = World(width=50.0, height=50.0)
        patch = FoodPatch(x=15.0, y=10.0, spread=5.0, peak_amount=100.0)
        resources = ResourceSystem(world, cell_size=1.0, patches=[patch])
        cfg = OrganismConfig(
            max_speed=10.0,
            movement_cost_rate=2.0,
            basal_metabolism=1.0,
            eat_rate=50.0,
        )
        # Moving at speed=5 for dt=1 costs 10.0 energy, exhausting energy=8.0
        org = Organism(
            10.0,
            10.0,
            energy=8.0,
            config=cfg,
            organism_id=1,
            id_allocator=OrganismIDAllocator(),
        )
        food_before = resources.total_resources

        net_energy = org.step(
            world, resources, dt=1.0, turn=0.0, target_speed=5.0
        )

        assert org.x == pytest.approx(15.0)
        assert org.alive is False
        assert org.energy == 0.0
        # Alive at start of step -> age advances by dt even though it died mid-step
        assert org.age == pytest.approx(1.0)
        assert net_energy == pytest.approx(-8.0)
        # Feeding was skipped after movement death, so food is untouched
        assert resources.total_resources == food_before

        # Subsequent step on dead organism does NOT advance age
        assert org.step(world, resources, dt=2.0) == 0.0
        assert org.age == pytest.approx(1.0)

    def test_step_feeding_can_prevent_basal_starvation(self) -> None:
        world = World(width=50.0, height=50.0)
        resources = ResourceSystem(
            world, cell_size=1.0, baseline_capacity=50.0, patches=[]
        )
        cfg = OrganismConfig(
            max_speed=10.0,
            movement_cost_rate=1.0,
            basal_metabolism=5.0,
            eat_rate=10.0,
            eat_radius=0.0,
            energy_per_resource=1.0,
        )
        # Survives movement (5.0 - 2.0 = 3.0), feeds (+10.0 -> 13.0),
        # then pays basal metabolism (13.0 - 5.0 = 8.0) instead of starving.
        org = Organism(
            10.5,
            10.5,
            energy=5.0,
            config=cfg,
            organism_id=1,
            id_allocator=OrganismIDAllocator(),
        )

        net_energy = org.step(world, resources, dt=1.0, target_speed=2.0)

        assert org.alive is True
        assert org.energy == pytest.approx(8.0)
        assert org.age == pytest.approx(1.0)
        assert net_energy == pytest.approx(3.0)

    def test_step_death_during_basal_metabolism_advances_age(self) -> None:
        world = World(width=50.0, height=50.0)
        resources = ResourceSystem(world, cell_size=1.0, patches=[])
        cfg = OrganismConfig(
            movement_cost_rate=0.5,
            basal_metabolism=5.0,
            eat_rate=10.0,
        )
        # Survives movement (4.0 - 1.0 = 3.0), no food available, dies on basal (3.0 - 5.0)
        org = Organism(
            10.5,
            10.5,
            energy=4.0,
            config=cfg,
            organism_id=1,
            id_allocator=OrganismIDAllocator(),
        )

        net_energy = org.step(world, resources, dt=1.0, target_speed=2.0)

        assert org.alive is False
        assert org.energy == 0.0
        assert org.age == pytest.approx(1.0)
        assert net_energy == pytest.approx(-4.0)

    def test_step_zero_dt_is_complete_noop(self) -> None:
        world = World(width=50.0, height=50.0)
        resources = ResourceSystem(
            world, cell_size=1.0, baseline_capacity=50.0, patches=[]
        )
        org = Organism(
            10.5,
            10.5,
            heading=0.5,
            speed=2.0,
            energy=40.0,
            id_allocator=OrganismIDAllocator(),
        )
        food_before = resources.total_resources

        net = org.step(world, resources, dt=0.0, turn=1.0, target_speed=8.0)

        assert net == 0.0
        assert org.position == (10.5, 10.5)
        assert org.heading == pytest.approx(0.5)
        assert org.speed == 2.0
        assert org.energy == 40.0
        assert org.age == 0.0
        assert org.alive is True
        assert resources.total_resources == food_before

    def test_method_input_validation(self) -> None:
        world = World()
        resources = ResourceSystem(world, patches=[])
        org = Organism(
            50.0, 50.0, organism_id=1, id_allocator=OrganismIDAllocator()
        )

        with pytest.raises(TypeError):
            org.move("world")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            org.eat("resources")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            org.step("world", resources)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            org.step(world, "resources")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            org.reproduce(id_allocator="bad")  # type: ignore[arg-type]

        for bad_num in (-0.1, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                org.set_speed(bad_num)
            with pytest.raises(ValueError):
                org.move(world, dt=bad_num)
            with pytest.raises(ValueError):
                org.eat(resources, dt=bad_num)
            with pytest.raises(ValueError):
                org.metabolize(dt=bad_num)
            with pytest.raises(ValueError):
                org.step(world, resources, dt=bad_num)
            if bad_num >= 0.0 or not math.isfinite(bad_num):
                with pytest.raises(ValueError):
                    org.step(world, resources, target_speed=bad_num)

        for bad_angle in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                org.set_heading(bad_angle)
            with pytest.raises(ValueError):
                org.turn(bad_angle)
            with pytest.raises(ValueError):
                org.step(world, resources, turn=bad_angle)

        for bad_type in (True, False, "1", None, 1 + 2j):
            with pytest.raises(TypeError):
                org.set_heading(bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                org.turn(bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                org.turn(0.5, dt=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                org.set_speed(bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                org.move(world, dt=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                org.eat(resources, dt=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                org.metabolize(dt=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                org.step(world, resources, dt=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                org.step(world, resources, turn=bad_type)  # type: ignore[arg-type]
            if bad_type is not None:
                with pytest.raises(TypeError):
                    org.step(world, resources, target_speed=bad_type)  # type: ignore[arg-type]

        # Failed validation inside step() leaves organism state completely untouched
        org.set_heading(0.25)
        org.set_speed(3.0)
        with pytest.raises(ValueError):
            org.step(world, resources, dt=1.0, turn=0.5, target_speed=-1.0)
        assert org.heading == pytest.approx(0.25)
        assert org.speed == 3.0
        assert org.position == (50.0, 50.0)
        assert org.age == 0.0
