"""Unit tests for ExperimentConfig validation, seed resolution, and JSON I/O."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.agents.organism import OrganismConfig
from src.environment.resources import FoodPatch
from src.experiment.config import (
    EXPERIMENT_SCHEMA_VERSION,
    MAX_EXPERIMENT_SEED,
    ExperimentConfig,
    experiment_config_from_dict,
    experiment_config_to_dict,
    load_experiment_config,
    resolve_experiment_config,
    resolve_seed,
    save_experiment_config,
)
from src.simulation.engine import SimulationConfig


class TestExperimentConfigValidation:
    """Validation and step-calculation tests for ExperimentConfig."""

    def test_defaults_and_duration_conversion(self) -> None:
        default_cfg = ExperimentConfig()
        assert default_cfg.name == "experiment"
        assert default_cfg.num_steps == 1000
        assert default_cfg.duration is None
        assert default_cfg.effective_num_steps == 1000
        assert default_cfg.record_interval == 1
        assert default_cfg.record_history is False
        assert default_cfg.stop_on_extinction is False

        # Exact float division handles 0.3 / 0.1 == 2.9999999999999996 cleanly
        dur_cfg = ExperimentConfig(
            name="  duration_run  ",
            simulation=SimulationConfig(dt=0.1, seed=7),
            duration=0.3,
            tags=("alpha", "beta"),
        )
        assert dur_cfg.name == "duration_run"
        assert dur_cfg.num_steps is None
        assert dur_cfg.effective_num_steps == 3
        assert dur_cfg.effective_duration == pytest.approx(0.3)

        zero_dur_cfg = ExperimentConfig(duration=0.0)
        assert zero_dur_cfg.effective_num_steps == 0
        assert zero_dur_cfg.effective_duration == 0.0

    def test_duration_to_steps_edge_cases(self) -> None:
        # Exact binary-decimal multiples (both slightly < and > integer in float64)
        assert (
            ExperimentConfig(
                simulation=SimulationConfig(dt=0.1), duration=0.3
            ).effective_num_steps
            == 3
        )
        assert (
            ExperimentConfig(
                simulation=SimulationConfig(dt=0.02), duration=0.14
            ).effective_num_steps
            == 7
        )
        assert (
            ExperimentConfig(
                simulation=SimulationConfig(dt=0.5), duration=10.0
            ).effective_num_steps
            == 20
        )

        # Values genuinely slightly below and slightly above a multiple round up via ceil
        assert (
            ExperimentConfig(
                simulation=SimulationConfig(dt=1.0), duration=2.999999
            ).effective_num_steps
            == 3
        )
        assert (
            ExperimentConfig(
                simulation=SimulationConfig(dt=0.1), duration=0.29999
            ).effective_num_steps
            == 3
        )
        assert (
            ExperimentConfig(
                simulation=SimulationConfig(dt=1.0), duration=3.000000001
            ).effective_num_steps
            == 4
        )
        assert (
            ExperimentConfig(
                simulation=SimulationConfig(dt=0.1), duration=0.300001
            ).effective_num_steps
            == 4
        )

        # Very small positive durations must require at least 1 step
        assert (
            ExperimentConfig(
                simulation=SimulationConfig(dt=1.0), duration=1e-15
            ).effective_num_steps
            == 1
        )
        assert (
            ExperimentConfig(
                simulation=SimulationConfig(dt=1.0), duration=1e-12
            ).effective_num_steps
            == 1
        )

    def test_invalid_experiment_config_inputs_raise(self) -> None:
        with pytest.raises(ValueError):
            ExperimentConfig(name="   ")
        with pytest.raises(TypeError):
            ExperimentConfig(name=123)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ExperimentConfig(description=None)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ExperimentConfig(simulation="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ExperimentConfig(num_steps=10, duration=5.0)
        with pytest.raises(ValueError):
            ExperimentConfig(num_steps=-1)
        with pytest.raises(TypeError):
            ExperimentConfig(num_steps=True)
        with pytest.raises(ValueError):
            ExperimentConfig(duration=-0.5)
        with pytest.raises(ValueError):
            ExperimentConfig(duration=math.nan)
        with pytest.raises(TypeError):
            ExperimentConfig(stop_on_extinction="yes")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ExperimentConfig(record_interval=0)
        with pytest.raises(TypeError):
            ExperimentConfig(record_interval=True)
        with pytest.raises(TypeError):
            ExperimentConfig(record_history=1)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ExperimentConfig(tags="tag1")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ExperimentConfig(tags=(" ",))
        with pytest.raises(TypeError):
            ExperimentConfig(patches=["not_a_patch"])  # type: ignore[list-item]
        with pytest.raises(ValueError):
            ExperimentConfig(
                simulation=SimulationConfig(world_width=50.0, world_height=50.0),
                patches=(FoodPatch(x=60.0, y=10.0, spread=5.0, peak_amount=10.0),),
            )


class TestSeedResolutionAndSerialization:
    """Tests for seed resolution and strict JSON round-tripping."""

    def test_resolve_seed_and_config(self) -> None:
        explicit = resolve_seed(42)
        assert explicit == 42 and not isinstance(explicit, bool)

        generated = resolve_seed(None)
        assert isinstance(generated, int) and not isinstance(generated, bool)
        assert generated >= 0

        with pytest.raises(TypeError):
            resolve_seed(True)
        with pytest.raises(ValueError):
            resolve_seed(-1)
        with pytest.raises(ValueError):
            resolve_seed(MAX_EXPERIMENT_SEED + 1)

        # Consistent 63-bit boundary policy: [0, 2**63 - 1]
        assert resolve_seed(0) == 0
        assert resolve_seed(MAX_EXPERIMENT_SEED) == MAX_EXPERIMENT_SEED
        assert 0 <= generated <= MAX_EXPERIMENT_SEED

        boundary_min = ExperimentConfig(simulation=SimulationConfig(seed=0))
        boundary_max = ExperimentConfig(
            simulation=SimulationConfig(seed=MAX_EXPERIMENT_SEED)
        )
        assert boundary_min.simulation.seed == 0
        assert boundary_max.simulation.seed == MAX_EXPERIMENT_SEED

        with pytest.raises(ValueError, match="2\\*\\*63 - 1"):
            ExperimentConfig(
                simulation=SimulationConfig(seed=MAX_EXPERIMENT_SEED + 1)
            )

        unseeded = ExperimentConfig(simulation=SimulationConfig(seed=None))
        resolved = resolve_experiment_config(unseeded)
        assert resolved.simulation.seed is not None
        assert unseeded.simulation.seed is None

        overridden = resolve_experiment_config(resolved, seed=99)
        assert overridden.simulation.seed == 99

    def test_json_round_trip_preserves_all_fields(self, tmp_path: Path) -> None:
        org_cfg = OrganismConfig(
            max_energy=120.0,
            initial_energy=70.0,
            max_speed=12.0,
            max_turn_rate=2.5,
            basal_metabolism=0.75,
            movement_cost_rate=0.15,
            eat_rate=9.0,
            eat_radius=1.5,
            energy_per_resource=1.2,
            reproduction_threshold=95.0,
            offspring_energy_fraction=0.45,
            reproduction_efficiency=0.9,
        )
        sim_cfg = SimulationConfig(
            world_width=140.0,
            world_height=80.0,
            dt=0.25,
            cell_size=2.0,
            max_capacity=50.0,
            regeneration_rate=0.04,
            baseline_capacity=1.25,
            num_patches=3,
            patch_spread_range=(4.0, 9.0),
            patch_peak_range=(20.0, 40.0),
            initial_resource_fill_ratio=0.85,
            initial_population=15,
            max_population=80,
            organism_config=org_cfg,
            initial_energy=60.0,
            seed=777,
        )
        patches = (
            FoodPatch(x=25.0, y=30.0, spread=6.0, peak_amount=35.0),
            FoodPatch(x=100.0, y=50.0, spread=8.0, peak_amount=40.0),
        )
        exp_cfg = ExperimentConfig(
            name="full_round_trip",
            description="Complete parameter serialization test.",
            simulation=sim_cfg,
            num_steps=250,
            stop_on_extinction=True,
            record_interval=5,
            record_history=True,
            patches=patches,
            tags=("baseline", "patch-test"),
        )

        json_path = tmp_path / "nested" / "config.json"
        save_experiment_config(exp_cfg, json_path)
        loaded = load_experiment_config(json_path)

        assert loaded == exp_cfg
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        assert raw["schema_version"] == EXPERIMENT_SCHEMA_VERSION

    def test_json_deserialization_rejects_malformed_and_non_finite_values(
        self, tmp_path: Path
    ) -> None:
        base_dict = experiment_config_to_dict(ExperimentConfig())

        bad_unknown = dict(base_dict, unexpected_field=123)
        with pytest.raises(ValueError, match="Unknown keys"):
            experiment_config_from_dict(bad_unknown)

        bad_schema = dict(base_dict, schema_version=99)
        with pytest.raises(ValueError, match="Unsupported experiment config"):
            experiment_config_from_dict(bad_schema)

        bad_sim = dict(base_dict)
        bad_sim["simulation"] = dict(base_dict["simulation"], initial_population=True)
        with pytest.raises(TypeError):
            experiment_config_from_dict(bad_sim)

        bad_reversed = dict(base_dict)
        bad_reversed["simulation"] = dict(
            base_dict["simulation"], patch_spread_range=[20.0, 5.0]
        )
        with pytest.raises(ValueError):
            experiment_config_from_dict(bad_reversed)

        nan_file = tmp_path / "nan.json"
        nan_file.write_text(
            '{"name": "bad", "simulation": {"dt": NaN}}',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Non-finite JSON constant"):
            load_experiment_config(nan_file)
