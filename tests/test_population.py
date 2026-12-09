"""Unit tests for Population and PopulationStats."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.agents.organism import Organism, OrganismConfig, OrganismIDAllocator
from src.agents.population import Population, PopulationStats
from src.environment.resources import ResourceSystem
from src.environment.world import World


class TestPopulationManagement:
    """Tests for adding, creating, retrieving, removing, and ID isolation."""

    def test_independent_populations_have_isolated_allocators(self) -> None:
        pop_a = Population()
        pop_b = Population()

        a1 = pop_a.create_organism(10.0, 10.0)
        a2 = pop_a.create_organism(20.0, 20.0)
        b1 = pop_b.create_organism(15.0, 15.0)
        b2 = pop_b.create_organism(25.0, 25.0)

        assert (a1.id, a2.id) == (1, 2)
        assert (b1.id, b2.id) == (1, 2)
        assert pop_a.id_allocator is not pop_b.id_allocator
        assert pop_a.size == 2
        assert len(pop_b) == 2

    def test_add_get_contains_iterate_and_remove(self) -> None:
        pop = Population(max_population=3)
        ext_alloc = OrganismIDAllocator()
        org1 = Organism(10.0, 10.0, organism_id=5, id_allocator=ext_alloc)

        pop.add(org1)
        org2 = pop.create_organism(20.0, 20.0)

        assert pop.size == 2
        assert pop.get(5) is org1
        assert pop[5] is org1
        assert pop.get(999) is None
        assert 5 in pop
        assert org1 in pop
        assert 999 not in pop
        assert True not in pop
        assert "5" not in pop
        assert list(pop) == [org1, org2]
        assert pop.organisms == (org1, org2)

        # Adding external organism reserved ID 5 so auto IDs never collide with 5
        org3 = pop.create_organism(30.0, 30.0)
        assert len({org1.id, org2.id, org3.id}) == 3

        removed = pop.remove(5)
        assert removed is org1
        assert 5 not in pop
        assert pop.remove(5) is None
        with pytest.raises(KeyError):
            _ = pop[5]

    def test_retired_ids_cannot_be_reused_after_removal_or_death(self) -> None:
        pop = Population()
        cfg = OrganismConfig(basal_metabolism=10.0)
        o1 = pop.create_organism(10.0, 10.0, energy=5.0, config=cfg)
        o2 = pop.create_organism(20.0, 20.0, energy=50.0, config=cfg)

        # Remove living o2 manually -> ID 2 cannot be reused
        pop.remove(o2.id)
        with pytest.raises(ValueError):
            pop.add(
                Organism(
                    30.0, 30.0, organism_id=o2.id, id_allocator=OrganismIDAllocator()
                )
            )
        with pytest.raises(ValueError):
            pop.create_organism(30.0, 30.0, organism_id=o2.id)

        # o1 dies and is removed -> ID 1 cannot be reused
        o1.metabolize(dt=1.0)
        pop.remove_dead()
        with pytest.raises(ValueError):
            pop.add(
                Organism(
                    30.0, 30.0, organism_id=o1.id, id_allocator=OrganismIDAllocator()
                )
            )

        # Even if an external allocator is reset, Population prevents reuse
        ext_alloc = OrganismIDAllocator()
        pop_ext = Population(id_allocator=ext_alloc)
        first = pop_ext.create_organism(10.0, 10.0, energy=90.0)
        ext_alloc.reset(1)
        with pytest.raises(ValueError):
            pop_ext.create_organism(15.0, 15.0)
        with pytest.raises(ValueError):
            pop_ext.reproduce_eligible()
        # Failed reproduce_eligible did not mutate parent energy
        assert first.energy == 90.0

    def test_add_and_create_validation_and_capacity(self) -> None:
        pop = Population(max_population=1)
        org1 = pop.create_organism(10.0, 10.0)

        with pytest.raises(ValueError):
            pop.create_organism(20.0, 20.0)
        with pytest.raises(ValueError):
            pop.add(Organism(20.0, 20.0, id_allocator=OrganismIDAllocator()))

        pop2 = Population()
        pop2.add(org1)
        with pytest.raises(ValueError):
            pop2.add(org1)  # Duplicate ID

        # Dead organism cannot be added
        world = World(10.0, 10.0)
        dead_org = Organism(
            5.0,
            5.0,
            energy=1.0,
            config=OrganismConfig(basal_metabolism=5.0),
            id_allocator=OrganismIDAllocator(),
        )
        dead_org.metabolize(dt=1.0)
        assert dead_org.alive is False
        with pytest.raises(ValueError):
            pop2.add(dead_org)

        with pytest.raises(TypeError):
            pop2.add("not an organism")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            pop2.get(True)
        with pytest.raises(ValueError):
            pop2.get(0)

        # Ensure world variable stays used cleanly
        assert world.is_inside(org1.x, org1.y)


class TestPopulationInitializationValidation:
    """Tests for constructor argument validation."""

    @pytest.mark.parametrize("bad_max", [0, -1, -10])
    def test_invalid_max_population_value(self, bad_max: int) -> None:
        with pytest.raises(ValueError):
            Population(max_population=bad_max)

    @pytest.mark.parametrize("bad_max", [True, False, 1.5, "10"])
    def test_invalid_max_population_type(self, bad_max: object) -> None:
        with pytest.raises(TypeError):
            Population(max_population=bad_max)  # type: ignore[arg-type]

    def test_invalid_allocator_type(self) -> None:
        with pytest.raises(TypeError):
            Population(id_allocator="bad")  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_rng", [42, True, "seed", object()])
    def test_invalid_rng_type(self, bad_rng: object) -> None:
        with pytest.raises(TypeError):
            Population(rng=bad_rng)  # type: ignore[arg-type]


class TestMortalityAndReproduction:
    """Tests for dead cleanup and coordinated reproduction."""

    def test_remove_dead_updates_total_deaths(self) -> None:
        pop = Population()
        cfg = OrganismConfig(basal_metabolism=10.0)
        o1 = pop.create_organism(5.0, 5.0, energy=5.0, config=cfg)
        o2 = pop.create_organism(6.0, 6.0, energy=20.0, config=cfg)

        o1.metabolize(dt=1.0)
        assert o1.alive is False
        assert o2.alive is True

        removed = pop.remove_dead()
        assert removed == [o1]
        assert pop.size == 1
        assert o1.id not in pop
        assert o2.id in pop
        assert pop.total_deaths == 1

    def test_reproduce_eligible_respects_limit_and_does_not_double_reproduce(
        self,
    ) -> None:
        # Even if offspring could exceed threshold if evaluated immediately,
        # snapshot prevents newborns from reproducing in the same pass.
        cfg = OrganismConfig(
            max_energy=100.0,
            initial_energy=90.0,
            reproduction_threshold=40.0,
            offspring_energy_fraction=0.5,
        )
        pop = Population(max_population=3)
        p1 = pop.create_organism(10.0, 10.0, energy=90.0, config=cfg)
        p2 = pop.create_organism(20.0, 20.0, energy=90.0, config=cfg)

        offspring = pop.reproduce_eligible()
        assert len(offspring) == 1
        assert pop.size == 3
        assert pop.total_births == 1
        assert offspring[0].position == p1.position
        assert offspring[0].age == 0.0
        # p2 did not reproduce because max_population=3 was reached
        assert p2.energy == 90.0

    def test_reproduce_eligible_validates_world_bounds(self) -> None:
        world = World(width=20.0, height=20.0)
        pop = Population()
        pop.create_organism(50.0, 50.0, energy=90.0)

        with pytest.raises(ValueError):
            pop.reproduce_eligible(world=world)
        # Failed validation leaves parent untouched
        assert pop.total_births == 0
        assert pop.organisms[0].energy == 90.0


class TestPopulationStepAndStatistics:
    """Tests for step(), stats, history, and no double-processing of offspring."""

    def test_empty_population_statistics(self) -> None:
        world = World()
        resources = ResourceSystem(world, patches=[])
        pop = Population()

        assert pop.average_energy == 0.0
        assert pop.average_age == 0.0
        snap = pop.snapshot()
        assert snap == PopulationStats(
            time=0.0,
            size=0,
            average_energy=0.0,
            average_age=0.0,
            births=0,
            deaths=0,
            total_births=0,
            total_deaths=0,
        )
        assert pop.history == ()

        stats = pop.step(world, resources, dt=1.0)
        assert stats.time == 1.0
        assert stats.size == 0
        assert len(pop.history) == 1

    def test_step_executes_actions_cleans_dead_and_skips_newborns(self) -> None:
        world = World(width=50.0, height=50.0)
        resources = ResourceSystem(world, cell_size=1.0, patches=[])
        cfg = OrganismConfig(
            max_energy=100.0,
            initial_energy=90.0,
            max_speed=10.0,
            basal_metabolism=1.0,
            movement_cost_rate=0.5,
            reproduction_threshold=80.0,
            offspring_energy_fraction=0.5,
        )
        pop = Population()
        parent = pop.create_organism(10.0, 10.0, energy=90.0, config=cfg)
        doomed = pop.create_organism(20.0, 20.0, energy=0.5, config=cfg)

        stats = pop.step(
            world,
            resources,
            dt=1.0,
            actions={parent.id: (0.0, 4.0)},
        )

        # Parent moved +4 in x, paid movement (2.0) + basal (1.0) -> 87.0,
        # then reproduced -> 43.5 parent, 43.5 child; doomed died on basal.
        assert stats.births == 1
        assert stats.deaths == 1
        assert stats.total_births == 1
        assert stats.total_deaths == 1
        assert stats.size == 2
        assert stats.time == pytest.approx(1.0)
        assert doomed.id not in pop
        assert parent.age == pytest.approx(1.0)
        assert parent.x == pytest.approx(14.0)

        # Newborn must NOT have been stepped during the birth tick
        children = [org for org in pop if org.id != parent.id]
        assert len(children) == 1
        child = children[0]
        assert stats.born_ids == (child.id,)
        assert stats.dead_ids == (doomed.id,)
        assert stats.birth_lineage == ((parent.id, child.id),)
        assert child.age == 0.0
        assert child.speed == 0.0
        assert child.position == parent.position
        assert child.energy == pytest.approx(43.5)

        expected_avg_energy = (parent.energy + child.energy) / 2.0
        expected_avg_age = (parent.age + child.age) / 2.0
        assert stats.average_energy == pytest.approx(expected_avg_energy)
        assert stats.average_age == pytest.approx(expected_avg_age)
        assert pop.history == (stats,)

    def test_randomized_processing_reproducibility_with_rng(self) -> None:
        def run_sim(seed: int) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
            world = World(width=50.0, height=50.0)
            resources = ResourceSystem(
                world, cell_size=1.0, baseline_capacity=5.0, patches=[]
            )
            cfg = OrganismConfig(
                max_energy=100.0,
                initial_energy=90.0,
                basal_metabolism=0.0,
                movement_cost_rate=0.0,
                eat_rate=10.0,
                eat_radius=0.0,
                reproduction_threshold=80.0,
                offspring_energy_fraction=0.5,
            )
            pop = Population(max_population=7, rng=np.random.default_rng(seed))
            for idx in range(5):
                pop.create_organism(10.5 + idx, 10.5, energy=90.0, config=cfg)
            stats = pop.step(world, resources, dt=1.0)
            return (stats.born_ids, stats.birth_lineage)

        born_a, lineage_a = run_sim(123)
        born_b, lineage_b = run_sim(123)
        assert born_a == born_b
        assert lineage_a == lineage_b
        assert len(born_a) == 2

        # Different seeds can yield different reproduction parent selection
        parent_orders = {tuple(p for p, _ in run_sim(s)[1]) for s in range(20)}
        assert len(parent_orders) > 1

    def test_step_zero_dt_is_complete_noop_including_rng_and_history(
        self,
    ) -> None:
        world = World()
        resources = ResourceSystem(world, patches=[])
        rng = np.random.default_rng(7)
        pop = Population(rng=rng)
        org = pop.create_organism(10.0, 10.0, energy=90.0, speed=2.0)
        doomed = pop.create_organism(
            15.0,
            15.0,
            energy=1.0,
            config=OrganismConfig(basal_metabolism=5.0),
        )
        doomed.metabolize(dt=1.0)
        assert doomed.alive is False

        rng_state_before = rng.bit_generator.state
        stats = pop.step(
            world, resources, dt=0.0, actions={org.id: (1.0, 5.0)}
        )

        assert stats.time == 0.0
        assert stats.births == 0
        assert stats.deaths == 0
        assert stats.born_ids == ()
        assert stats.dead_ids == ()
        assert stats.birth_lineage == ()
        assert stats.size == 2
        assert org.position == (10.0, 10.0)
        assert org.speed == 2.0
        assert org.age == 0.0
        assert doomed.id in pop
        assert pop.total_deaths == 0
        assert pop.history == ()
        assert rng.bit_generator.state == rng_state_before

        # Invalid arguments fail even on dt=0.0 before returning snapshot
        other_world = World()
        other_resources = ResourceSystem(other_world, patches=[])
        with pytest.raises(ValueError):
            pop.step(world, other_resources, dt=0.0)
        with pytest.raises(ValueError):
            pop.step(world, resources, dt=0.0, actions={999: (0.0, None)})

        # Invalid arguments fail before mutating anything
        with pytest.raises(TypeError):
            pop.step("world", resources)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            pop.step(world, "resources")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            pop.step(world, other_resources, dt=1.0)
        with pytest.raises(ValueError):
            pop.step(world, resources, dt=-1.0)
        with pytest.raises(TypeError):
            pop.step(world, resources, dt=True)
        with pytest.raises(TypeError):
            pop.step(world, resources, actions="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            pop.step(world, resources, actions={999: (0.0, None)})
        with pytest.raises(ValueError):
            pop.step(world, resources, actions={org.id: (0.0,)})  # type: ignore[dict-item]
        with pytest.raises(ValueError):
            pop.step(world, resources, actions={org.id: (math.nan, None)})
        with pytest.raises(ValueError):
            pop.step(world, resources, actions={org.id: (0.0, -1.0)})
        assert pop.time == 0.0
        assert len(pop.history) == 0

    def test_record_history_disabled_avoids_memory_accumulation(self) -> None:
        with pytest.raises(TypeError):
            Population(record_history=1)  # type: ignore[arg-type]

        world = World()
        res_with = ResourceSystem(world, patches=[], baseline_capacity=10.0)
        res_without = ResourceSystem(world, patches=[], baseline_capacity=10.0)

        pop_with = Population(record_history=True)
        pop_without = Population(record_history=False)
        assert pop_with.record_history is True
        assert pop_without.record_history is False

        cfg = OrganismConfig(reproduction_threshold=45.0, basal_metabolism=1.0)
        pop_with.create_organism(50.0, 50.0, energy=50.0, config=cfg)
        pop_without.create_organism(50.0, 50.0, energy=50.0, config=cfg)

        stats_with = [pop_with.step(world, res_with, dt=1.0) for _ in range(5)]
        stats_without = [pop_without.step(world, res_without, dt=1.0) for _ in range(5)]

        assert stats_without == stats_with
        assert len(pop_with.history) == 5
        assert pop_without.history == ()
        assert pop_without.time == pop_with.time
        assert pop_without.total_births == pop_with.total_births
        assert pop_without.total_deaths == pop_with.total_deaths
