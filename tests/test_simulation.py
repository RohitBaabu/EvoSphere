"""Unit tests for Simulation, SimulationConfig, and RenderSnapshot."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import subprocess
import sys

import numpy as np
import pytest

from src.agents.controllers import ActionCommand, RandomController
from src.agents.organism import Organism, OrganismConfig
from src.agents.population import Population
from src.environment.resources import FoodPatch, ResourceSystem
from src.environment.world import World
from src.simulation.engine import (
    OrganismRenderState,
    RenderSnapshot,
    Simulation,
    SimulationConfig,
)


class _SpyController:
    """Test controller recording lifecycle calls and exact step ordering."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.tracked: set[int] = set()
        self.computed_for_ids: list[tuple[int, ...]] = []
        self.resources_before_step: list[float] = []

    def on_initialize(self, organisms: Sequence[Organism]) -> None:
        self.events.append("on_initialize")
        self.tracked = {org.id for org in organisms}

    def compute_actions(
        self,
        organisms: Sequence[Organism],
        world: World,
        resources: ResourceSystem,
        dt: float,
    ) -> Mapping[int, ActionCommand]:
        self.events.append("compute_actions")
        self.computed_for_ids.append(tuple(org.id for org in organisms))
        self.resources_before_step.append(resources.total_resources)
        return {org.id: (0.0, 1.0) for org in organisms}

    def on_births(
        self,
        birth_lineage: Sequence[tuple[int, int]],
        population: Population,
    ) -> None:
        self.events.append("on_births")
        for _, child_id in birth_lineage:
            self.tracked.add(child_id)

    def on_deaths(self, dead_ids: Sequence[int]) -> None:
        self.events.append("on_deaths")
        for oid in dead_ids:
            self.tracked.discard(oid)

    def reset(self, organisms: Sequence[Organism]) -> None:
        self.events.append("reset")
        self.tracked = {org.id for org in organisms}


class TestSimulationConfigAndInit:
    """Tests for SimulationConfig validation and Simulation initialization."""

    def test_default_initialization_and_validation(self) -> None:
        sim = Simulation(SimulationConfig(seed=10, initial_population=5))

        assert sim.step_count == 0
        assert sim.time == 0.0
        assert sim.paused is False
        assert sim.population.size == 5
        assert sim.history == ()
        assert "Simulation(step_count=0" in repr(sim)

        with pytest.raises(ValueError):
            SimulationConfig(world_width=0.0)
        with pytest.raises(ValueError):
            SimulationConfig(dt=0.0)
        with pytest.raises(ValueError):
            SimulationConfig(initial_population=10, max_population=5)
        with pytest.raises(ValueError):
            SimulationConfig(baseline_capacity=60.0, max_capacity=50.0)
        with pytest.raises(ValueError):
            SimulationConfig(initial_resource_fill_ratio=1.5)
        with pytest.raises(ValueError):
            SimulationConfig(initial_energy=200.0)
        with pytest.raises(ValueError):
            SimulationConfig(seed=-1)
        with pytest.raises(TypeError):
            SimulationConfig(seed=True)
        with pytest.raises(TypeError):
            SimulationConfig(organism_config="bad")  # type: ignore[arg-type]

        with pytest.raises(TypeError):
            Simulation(config="bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            Simulation(controller="bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            Simulation(patches="bad")  # type: ignore[arg-type]

    def test_explicit_patches_are_preserved(self) -> None:
        patch = FoodPatch(x=20.0, y=30.0, spread=4.0, peak_amount=75.0)
        cfg = SimulationConfig(
            world_width=50.0, world_height=50.0, initial_population=2, seed=5
        )
        sim = Simulation(cfg, patches=[patch])

        assert sim.resources.patches == (patch,)
        sim.step()
        sim.reset()
        assert sim.resources.patches == (patch,)

    @pytest.mark.parametrize(
        "bad_range",
        [
            (10.0, 5.0),
            (0.0, 5.0),
            (-1.0, 5.0),
            (float("nan"), 5.0),
            (1.0, float("inf")),
            (float("-inf"), 5.0),
            (1.0,),
            (1.0, 2.0, 3.0),
        ],
    )
    def test_invalid_patch_range_values_raise_value_error(
        self, bad_range: object
    ) -> None:
        with pytest.raises(ValueError):
            SimulationConfig(patch_spread_range=bad_range)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            SimulationConfig(patch_peak_range=bad_range)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "bad_range",
        [
            (True, 10.0),
            (5.0, False),
            ("1", 5.0),
            (1.0, None),
            "12",
            123,
        ],
    )
    def test_invalid_patch_range_types_raise_type_error(
        self, bad_range: object
    ) -> None:
        with pytest.raises(TypeError):
            SimulationConfig(patch_spread_range=bad_range)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            SimulationConfig(patch_peak_range=bad_range)  # type: ignore[arg-type]

    def test_range_validation_applies_even_with_explicit_patches(self) -> None:
        patch = FoodPatch(x=10.0, y=10.0, spread=2.0, peak_amount=50.0)
        with pytest.raises(ValueError):
            Simulation(
                SimulationConfig(patch_spread_range=(10.0, 5.0)),
                patches=[patch],
            )
        with pytest.raises(ValueError):
            Simulation(
                SimulationConfig(patch_peak_range=(0.0, 10.0)),
                patches=[patch],
            )


class TestSimulationReproducibilityAndReset:
    """Tests for SeedSequence stream isolation, reproducibility, and reset."""

    def test_identical_seeds_produce_identical_multi_step_results(self) -> None:
        cfg = SimulationConfig(
            world_width=60.0,
            world_height=60.0,
            num_patches=4,
            initial_population=8,
            max_population=20,
            organism_config=OrganismConfig(
                max_energy=100.0,
                initial_energy=70.0,
                basal_metabolism=1.0,
                movement_cost_rate=0.1,
                eat_rate=15.0,
                reproduction_threshold=85.0,
            ),
            seed=12345,
        )
        sim_a = Simulation(cfg)
        sim_b = Simulation(cfg)
        sim_diff = Simulation(SimulationConfig(
            world_width=60.0,
            world_height=60.0,
            num_patches=4,
            initial_population=8,
            max_population=20,
            organism_config=cfg.organism_config,
            seed=99999,
        ))

        assert np.array_equal(
            sim_a.resources.capacity_grid, sim_b.resources.capacity_grid
        )
        assert [o.position for o in sim_a.population.organisms] == [
            o.position for o in sim_b.population.organisms
        ]
        assert [o.position for o in sim_a.population.organisms] != [
            o.position for o in sim_diff.population.organisms
        ]

        hist_a = sim_a.run(20)
        hist_b = sim_b.run(20)

        assert hist_a == hist_b
        assert len(hist_a) == 20
        assert np.array_equal(
            sim_a.resources.resource_grid, sim_b.resources.resource_grid
        )
        assert [
            (o.id, o.position, o.heading, o.energy, o.age)
            for o in sim_a.population.organisms
        ] == [
            (o.id, o.position, o.heading, o.energy, o.age)
            for o in sim_b.population.organisms
        ]

    def test_repeated_resets_with_same_seed_reproduce_identically(self) -> None:
        cfg = SimulationConfig(initial_population=6, seed=77)
        sim = Simulation(cfg)
        initial_positions = [o.position for o in sim.population.organisms]
        initial_resources = sim.resources.resource_grid.copy()

        run_1 = sim.run(10)
        assert sim.step_count == 10
        assert sim.time == pytest.approx(10.0)

        sim.pause()
        sim.reset()
        assert sim.step_count == 0
        assert sim.time == 0.0
        assert sim.paused is False
        assert sim.history == ()
        assert [o.position for o in sim.population.organisms] == initial_positions
        assert np.array_equal(sim.resources.resource_grid, initial_resources)

        run_2 = sim.run(10)
        assert run_1 == run_2

        # Replacement seed changes the simulation trajectory and preserves pause if asked
        sim.pause()
        sim.reset(seed=88, reset_pause=False)
        assert sim.seed == 88
        assert sim.paused is True
        assert [o.position for o in sim.population.organisms] != initial_positions

        with pytest.raises(TypeError):
            sim.reset(seed=True)
        with pytest.raises(TypeError):
            sim.reset(reset_pause="yes")  # type: ignore[arg-type]

    def test_seed_sequence_streams_are_isolated_across_components(self) -> None:
        base = SimulationConfig(
            world_width=50.0,
            world_height=50.0,
            num_patches=3,
            initial_population=4,
            seed=42,
        )
        more_patches = SimulationConfig(
            world_width=50.0,
            world_height=50.0,
            num_patches=10,
            initial_population=4,
            seed=42,
        )
        more_pop = SimulationConfig(
            world_width=50.0,
            world_height=50.0,
            num_patches=3,
            initial_population=12,
            seed=42,
        )

        sim_base = Simulation(base)
        sim_patches = Simulation(more_patches)
        sim_pop = Simulation(more_pop)

        # Changing num_patches does not perturb founder positions (init_ss isolation)
        assert [o.position for o in sim_base.population.organisms] == [
            o.position for o in sim_patches.population.organisms
        ]
        # Changing initial_population does not perturb resource patches (env_ss isolation)
        assert np.array_equal(
            sim_base.resources.capacity_grid, sim_pop.resources.capacity_grid
        )

        # Changing num_patches or initial_population does not alter controller stream
        assert isinstance(sim_base.controller, RandomController)
        assert isinstance(sim_patches.controller, RandomController)
        assert isinstance(sim_pop.controller, RandomController)
        assert (
            sim_base.controller.rng.bit_generator.state
            != sim_base._population_rng.bit_generator.state
        )

    def test_controller_lifecycle_on_initialize_vs_reset(self) -> None:
        spy = _SpyController()
        sim = Simulation(
            SimulationConfig(initial_population=3, seed=15), controller=spy
        )

        assert spy.events == ["on_initialize"]
        assert spy.events.count("on_initialize") == 1
        assert spy.events.count("reset") == 0

        sim.reset()
        assert spy.events == ["on_initialize", "reset"]
        assert spy.events.count("on_initialize") == 1
        assert spy.events.count("reset") == 1


class TestTimestepOrderAndLifecycle:
    """Tests for exact step order, newborn isolation, death cleanup, and regrowth."""

    def test_timestep_order_births_deaths_and_resource_regeneration(self) -> None:
        spy = _SpyController()
        patch = FoodPatch(x=10.5, y=10.5, spread=3.0, peak_amount=50.0)
        cfg = SimulationConfig(
            world_width=30.0,
            world_height=30.0,
            cell_size=1.0,
            max_capacity=50.0,
            regeneration_rate=0.5,
            initial_population=0,
            seed=11,
        )
        sim = Simulation(cfg, controller=spy, patches=[patch])

        parent_cfg = OrganismConfig(
            max_energy=100.0,
            basal_metabolism=1.0,
            movement_cost_rate=0.5,
            eat_rate=10.0,
            eat_radius=0.0,
            reproduction_threshold=80.0,
            offspring_energy_fraction=0.5,
        )
        parent = sim.population.create_organism(
            10.5, 10.5, heading=0.0, energy=90.0, config=parent_cfg
        )
        doomed = sim.population.create_organism(
            25.5,
            25.5,
            energy=0.5,
            config=OrganismConfig(basal_metabolism=2.0, eat_rate=0.0),
        )
        spy.on_initialize(sim.population.organisms)
        spy.events.clear()

        stats = sim.step(dt=1.0)

        # Exact controller hook sequence: compute -> on_deaths -> on_births
        assert spy.events == ["compute_actions", "on_deaths", "on_births"]
        # Doomed died, parent reproduced, newborn was NOT in pre-step compute_actions
        assert stats.population.dead_ids == (doomed.id,)
        assert len(stats.population.born_ids) == 1
        child_id = stats.population.born_ids[0]
        assert spy.computed_for_ids[0] == (parent.id, doomed.id)
        assert stats.population.birth_lineage == ((parent.id, child_id),)
        assert spy.tracked == {parent.id, child_id}

        child = sim.population.get(child_id)
        assert child is not None
        assert child.age == 0.0
        assert child.speed == 0.0

        # Parent moved +1.0 along +x to (11.5, 10.5), ate 10.0 there, and then
        # resources.regenerate(1.0) partially restored that cell.
        assert parent.position == pytest.approx((11.5, 10.5))
        cell_cap = sim.resources.get_capacity_at(parent.x, parent.y)
        cell_after = sim.resources.get_resource_at(parent.x, parent.y)
        expected_after = cell_cap - 10.0 * np.exp(-0.5)
        assert cell_after == pytest.approx(expected_after)
        assert cell_cap - 10.0 < cell_after < cell_cap

        # On tick 2, newborn now acts!
        sim.step(dt=1.0)
        assert spy.computed_for_ids[1] == (parent.id, child_id)
        assert child.age == pytest.approx(1.0)

    def test_zero_organism_stepping_regenerates_resources(self) -> None:
        patch = FoodPatch(x=10.0, y=10.0, spread=3.0, peak_amount=50.0)
        cfg = SimulationConfig(
            world_width=20.0,
            world_height=20.0,
            initial_population=0,
            initial_resource_fill_ratio=0.0,
            regeneration_rate=0.5,
            seed=21,
        )
        sim = Simulation(cfg, patches=[patch])
        assert sim.population.size == 0

        stats = sim.step(dt=2.0)
        assert stats.step_index == 1
        assert stats.time == pytest.approx(2.0)
        assert stats.population.size == 0
        assert stats.population.average_energy == 0.0
        assert stats.total_resources > 0.0

    def test_lifecycle_hook_exceptions_keep_clocks_consistent(self) -> None:
        class _FailingDeathController(_SpyController):
            def on_deaths(self, dead_ids: Sequence[int]) -> None:
                raise RuntimeError("on_deaths failure")

        class _FailingBirthController(_SpyController):
            def on_births(
                self,
                birth_lineage: Sequence[tuple[int, int]],
                population: Population,
            ) -> None:
                raise RuntimeError("on_births failure")

        cfg = SimulationConfig(initial_population=0, seed=5)

        sim_death = Simulation(
            cfg, controller=_FailingDeathController(), patches=[]
        )
        sim_death.population.create_organism(
            10.0, 10.0, energy=1.0, config=OrganismConfig(basal_metabolism=5.0)
        )
        with pytest.raises(RuntimeError, match="on_deaths failure"):
            sim_death.step(dt=1.0)
        assert sim_death.time == sim_death.population.time == pytest.approx(1.0)
        assert sim_death.step_count == 0
        assert sim_death.history == ()

        sim_birth = Simulation(
            cfg, controller=_FailingBirthController(), patches=[]
        )
        sim_birth.population.create_organism(
            10.0,
            10.0,
            energy=90.0,
            config=OrganismConfig(
                basal_metabolism=0.0, reproduction_threshold=80.0
            ),
        )
        with pytest.raises(RuntimeError, match="on_births failure"):
            sim_birth.step(dt=1.0)
        assert sim_birth.time == sim_birth.population.time == pytest.approx(1.0)
        assert sim_birth.step_count == 0
        assert sim_birth.history == ()


class TestPauseStepOnceZeroDtAndSnapshot:
    """Tests for pause/resume, step_once, zero-duration updates, and RenderSnapshot."""

    def test_pause_resume_step_once_and_zero_dt(self) -> None:
        cfg = SimulationConfig(initial_population=4, seed=321)
        sim = Simulation(cfg)
        assert isinstance(sim.controller, RandomController)

        # Capture RNG states before paused/zero-dt operations
        pop_rng_state = sim._population_rng.bit_generator.state
        ctrl_rng_state = sim.controller.rng.bit_generator.state

        # dt=0.0 is a complete no-op even when unpaused
        zero_stats = sim.step(dt=0.0)
        assert zero_stats.step_index == 0
        assert zero_stats.time == 0.0
        assert sim.step_count == 0
        assert sim.history == ()
        assert sim._population_rng.bit_generator.state == pop_rng_state
        assert sim.controller.rng.bit_generator.state == ctrl_rng_state

        # When paused, step() and run() are no-ops
        sim.pause()
        assert sim.paused is True
        paused_stats = sim.step()
        assert paused_stats.step_index == 0
        assert sim.run(5) == ()
        assert sim.step_count == 0
        assert sim.history == ()
        assert sim._population_rng.bit_generator.state == pop_rng_state
        assert sim.controller.rng.bit_generator.state == ctrl_rng_state

        # step_once(dt=0.0) keeps paused and does not advance RNG/time/history
        sim.resume()
        assert sim.step_once(dt=0.0).step_index == 0
        assert sim.paused is True
        assert sim.step_count == 0
        assert sim._population_rng.bit_generator.state == pop_rng_state
        assert sim.controller.rng.bit_generator.state == ctrl_rng_state

        # step_once() advances exactly 1 tick and leaves simulation paused
        one_stats = sim.step_once()
        assert one_stats.step_index == 1
        assert sim.step_count == 1
        assert sim.time == pytest.approx(1.0)
        assert sim.paused is True
        assert len(sim.history) == 1

        # resume() restores normal stepping
        sim.resume()
        assert sim.paused is False
        sim.step()
        assert sim.step_count == 2

    def test_custom_dt_and_invalid_step_run_inputs(self) -> None:
        sim = Simulation(SimulationConfig(initial_population=2, seed=99))

        s1 = sim.step(dt=0.25)
        assert s1.time == pytest.approx(0.25)
        ran = sim.run(3, dt=0.5)
        assert len(ran) == 3
        assert sim.time == pytest.approx(1.75)
        assert sim.step_count == 4

        sim.pause()
        for bad_dt in (-0.1, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                sim.step(dt=bad_dt)
            with pytest.raises(ValueError):
                sim.step_once(dt=bad_dt)
            with pytest.raises(ValueError):
                sim.run(1, dt=bad_dt)

        with pytest.raises(TypeError):
            sim.step(dt=True)
        with pytest.raises(TypeError):
            sim.step_once(dt=False)
        with pytest.raises(ValueError):
            sim.run(-1)
        with pytest.raises(TypeError):
            sim.run(True)

    def test_simulation_runs_headlessly_without_pygame(self) -> None:
        code = (
            "import sys; "
            "import src.simulation.engine; "
            "from src.simulation.engine import Simulation, SimulationConfig; "
            "sim = Simulation(SimulationConfig(initial_population=3, seed=3)); "
            "sim.run(2); "
            "assert 'pygame' not in sys.modules, 'pygame must not be imported'"
        )
        try:
            result = subprocess.run(
                [sys.executable, "-c", code],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            pytest.fail(
                "Headless simulation subprocess failed.\n"
                f"stdout: {exc.stdout}\nstderr: {exc.stderr}"
            )
        assert result.returncode == 0

    def test_render_snapshot_is_immutable_and_isolated(self) -> None:
        sim = Simulation(SimulationConfig(initial_population=3, seed=9))
        sim.step()
        snap = sim.get_render_snapshot()

        assert isinstance(snap, RenderSnapshot)
        assert snap.world_dimensions == sim.world.dimensions
        assert snap.stats.step_index == 1
        assert snap.paused is False
        assert len(snap.organisms) == sim.population.size
        assert all(isinstance(o, OrganismRenderState) for o in snap.organisms)

        # Read-only grids cannot be mutated directly
        with pytest.raises(ValueError):
            snap.resource_grid[0, 0] = -1.0
        with pytest.raises(ValueError):
            snap.capacity_grid[0, 0] = -1.0

        # Forcing writeability on snapshot copy does not mutate Simulation state
        before_res = sim.resources.total_resources
        snap.resource_grid.setflags(write=True)
        snap.resource_grid[0, 0] = 9999.0
        assert sim.resources.total_resources == before_res

        # Frozen dataclasses cannot be mutated
        with pytest.raises(AttributeError):
            snap.paused = True  # type: ignore[misc]
        with pytest.raises(AttributeError):
            snap.organisms[0].x = 0.0  # type: ignore[misc]

    def test_record_history_disabled_matches_metrics_and_survives_reset(self) -> None:
        with pytest.raises(TypeError):
            Simulation(SimulationConfig(seed=1), record_history="yes")  # type: ignore[arg-type]

        cfg = SimulationConfig(initial_population=8, seed=123)
        sim_recorded = Simulation(cfg, record_history=True)
        sim_unrecorded = Simulation(cfg, record_history=False)

        assert sim_recorded.record_history is True
        assert sim_unrecorded.record_history is False

        stats_rec = sim_recorded.run(10)
        stats_unrec = sim_unrecorded.run(10)

        assert stats_unrec == stats_rec
        assert len(sim_recorded.history) == 10
        assert len(sim_recorded.population.history) == 10
        assert sim_unrecorded.history == ()
        assert sim_unrecorded.population.history == ()
        assert sim_unrecorded.snapshot() == sim_recorded.snapshot()

        sim_unrecorded.reset()
        assert sim_unrecorded.record_history is False
        assert sim_unrecorded.population.record_history is False
        sim_unrecorded.run(5)
        assert sim_unrecorded.history == ()
        assert sim_unrecorded.population.history == ()
        assert sim_unrecorded.step_count == 5
