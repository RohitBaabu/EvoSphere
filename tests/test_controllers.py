"""Unit tests for BehaviorController and RandomController."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.agents.controllers import BehaviorController, RandomController
from src.agents.organism import OrganismConfig
from src.agents.population import Population
from src.environment.resources import ResourceSystem
from src.environment.world import World


class TestRandomController:
    """Tests for RandomController validation, actions, RNG, and lifecycle."""

    def test_implements_behavior_controller_protocol(self) -> None:
        ctrl = RandomController()
        assert isinstance(ctrl, BehaviorController)

    def test_validation_rejects_invalid_arguments(self) -> None:
        with pytest.raises(TypeError):
            RandomController(rng=123)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            RandomController(min_speed_ratio=0.8, max_speed_ratio=0.2)
        with pytest.raises(ValueError):
            RandomController(min_speed_ratio=-0.1)
        with pytest.raises(ValueError):
            RandomController(max_speed_ratio=1.1)
        with pytest.raises(ValueError):
            RandomController(turn_rate_fraction=1.5)
        with pytest.raises(ValueError):
            RandomController(speed_change_probability=-0.1)
        with pytest.raises(TypeError):
            RandomController(min_speed_ratio=True)

        ctrl = RandomController()
        with pytest.raises(TypeError):
            ctrl.set_rng("bad")  # type: ignore[arg-type]

        for bad_num in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                RandomController(min_speed_ratio=bad_num)
            with pytest.raises(ValueError):
                RandomController(max_speed_ratio=bad_num)
            with pytest.raises(ValueError):
                RandomController(turn_rate_fraction=bad_num)
            with pytest.raises(ValueError):
                RandomController(speed_change_probability=bad_num)

        for bad_type in (True, False, "0.5", None, 1 + 2j):
            with pytest.raises(TypeError):
                RandomController(min_speed_ratio=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                RandomController(max_speed_ratio=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                RandomController(turn_rate_fraction=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                RandomController(speed_change_probability=bad_type)  # type: ignore[arg-type]

    def test_lifecycle_initialize_compute_births_deaths_and_reset(self) -> None:
        world = World()
        resources = ResourceSystem(world, patches=[])
        cfg = OrganismConfig(max_speed=10.0, max_turn_rate=math.pi)
        pop = Population()
        o1 = pop.create_organism(10.0, 10.0, energy=90.0, config=cfg)
        o2 = pop.create_organism(20.0, 20.0, energy=50.0, config=cfg)

        ctrl = RandomController(
            rng=np.random.default_rng(7),
            min_speed_ratio=0.2,
            max_speed_ratio=0.8,
            turn_rate_fraction=0.5,
            speed_change_probability=1.0,
        )
        ctrl.on_initialize(pop.organisms)
        assert ctrl.tracked_ids == frozenset({o1.id, o2.id})

        actions = ctrl.compute_actions(pop.organisms, world, resources, dt=0.5)
        assert set(actions) == {o1.id, o2.id}
        max_turn = 0.5 * cfg.max_turn_rate * 0.5
        for turn_cmd, speed_cmd in actions.values():
            assert -max_turn <= turn_cmd <= max_turn
            assert speed_cmd is not None
            assert 2.0 <= speed_cmd <= 8.0

        # Births initialize child state; deaths clean up state
        children = pop.reproduce_eligible(world=world)
        assert len(children) == 1
        child = children[0]
        ctrl.on_births([(o1.id, child.id)], pop)
        assert child.id in ctrl.tracked_ids

        ctrl.on_deaths([o2.id])
        assert o2.id not in ctrl.tracked_ids
        assert ctrl.tracked_ids == frozenset({o1.id, child.id})

        # Reset replaces tracked IDs cleanly
        pop2 = Population()
        f1 = pop2.create_organism(5.0, 5.0)
        ctrl.reset(pop2.organisms)
        assert ctrl.tracked_ids == frozenset({f1.id})

    def test_reproducibility_and_zero_dt_rng_preservation(self) -> None:
        world = World()
        resources = ResourceSystem(world, patches=[])
        pop_a = Population()
        pop_b = Population()
        for idx in range(5):
            pop_a.create_organism(10.0 + idx, 10.0)
            pop_b.create_organism(10.0 + idx, 10.0)

        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(42)
        ctrl_a = RandomController(rng=rng_a)
        ctrl_b = RandomController(rng=rng_b)

        ctrl_a.on_initialize(pop_a.organisms)
        ctrl_b.on_initialize(pop_b.organisms)

        # dt=0.0 and empty organisms must not advance RNG state
        state_before = rng_a.bit_generator.state
        assert ctrl_a.compute_actions((), world, resources, dt=1.0) == {}
        assert rng_a.bit_generator.state == state_before
        zero_actions = ctrl_a.compute_actions(
            pop_a.organisms, world, resources, dt=0.0
        )
        assert all(cmd == (0.0, None) for cmd in zero_actions.values())
        assert rng_a.bit_generator.state == state_before

        # Positive steps remain identical across identical seeds
        for _ in range(5):
            a1 = ctrl_a.compute_actions(pop_a.organisms, world, resources, dt=1.0)
            a2 = ctrl_b.compute_actions(pop_b.organisms, world, resources, dt=1.0)
            assert a1 == a2

    def test_compute_actions_and_births_input_validation(self) -> None:
        world = World()
        resources = ResourceSystem(world, patches=[])
        ctrl = RandomController()

        with pytest.raises(TypeError):
            ctrl.compute_actions((), "world", resources, 1.0)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ctrl.compute_actions((), world, "resources", 1.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ctrl.compute_actions((), world, resources, -1.0)
        with pytest.raises(TypeError):
            ctrl.compute_actions((), world, resources, True)
        with pytest.raises(TypeError):
            ctrl.on_births([], "not a population")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ctrl.compute_actions((), world, resources, float("nan"))
        with pytest.raises(ValueError):
            ctrl.compute_actions((), world, resources, float("inf"))

    def test_missing_tracked_ids_fallback_in_compute_and_births(self) -> None:
        world = World()
        resources = ResourceSystem(world, patches=[])
        cfg = OrganismConfig(max_speed=10.0)
        pop = Population()
        o1 = pop.create_organism(10.0, 10.0, energy=90.0, config=cfg)

        ctrl = RandomController(
            rng=np.random.default_rng(19),
            min_speed_ratio=0.3,
            max_speed_ratio=0.7,
        )
        # Do not call on_initialize: compute_actions must initialize lazily
        actions = ctrl.compute_actions([o1], world, resources, dt=1.0)
        assert o1.id in ctrl.tracked_ids
        _, speed_cmd = actions[o1.id]
        assert speed_cmd is not None
        assert 3.0 <= speed_cmd <= 7.0

        # Parent missing from tracked_ids: on_births samples a valid speed ratio
        children = pop.reproduce_eligible(world=world)
        assert len(children) == 1
        child = children[0]
        ctrl2 = RandomController(
            rng=np.random.default_rng(23),
            min_speed_ratio=0.4,
            max_speed_ratio=0.6,
        )
        ctrl2.on_births([(o1.id, child.id)], pop)
        assert child.id in ctrl2.tracked_ids
        child_actions = ctrl2.compute_actions([child], world, resources, dt=1.0)
        _, child_speed = child_actions[child.id]
        assert child_speed is not None
        assert 4.0 <= child_speed <= 6.0
