"""Experiment configuration, strict validation, seed resolution, and JSON I/O."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import json
import math
from numbers import Real
from pathlib import Path
import secrets
from typing import Any

from src.agents.organism import OrganismConfig
from src.environment.resources import FoodPatch
from src.simulation.engine import SimulationConfig

EXPERIMENT_SCHEMA_VERSION: int = 1
MAX_EXPERIMENT_SEED: int = (1 << 63) - 1

_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "name",
        "description",
        "simulation",
        "num_steps",
        "duration",
        "stop_on_extinction",
        "record_interval",
        "record_history",
        "patches",
        "tags",
    }
)

_SIMULATION_KEYS: frozenset[str] = frozenset(
    {
        "world_width",
        "world_height",
        "dt",
        "cell_size",
        "max_capacity",
        "regeneration_rate",
        "baseline_capacity",
        "num_patches",
        "patch_spread_range",
        "patch_peak_range",
        "initial_resource_fill_ratio",
        "initial_population",
        "max_population",
        "organism_config",
        "initial_energy",
        "seed",
    }
)

_ORGANISM_KEYS: frozenset[str] = frozenset(
    {
        "max_energy",
        "initial_energy",
        "max_speed",
        "max_turn_rate",
        "basal_metabolism",
        "movement_cost_rate",
        "eat_rate",
        "eat_radius",
        "energy_per_resource",
        "reproduction_threshold",
        "offspring_energy_fraction",
        "reproduction_efficiency",
    }
)

_PATCH_KEYS: frozenset[str] = frozenset({"x", "y", "spread", "peak_amount"})


def _validate_real(value: Any, name: str) -> float:
    """Validate that ``value`` is a finite real number (excluding ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(
            f"{name} must be a real number, got {type(value).__name__}."
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return numeric


def _validate_non_negative(value: Any, name: str) -> float:
    """Validate that ``value`` is a finite real number >= 0."""
    numeric = _validate_real(value, name)
    if numeric < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}.")
    return numeric


def _validate_non_negative_int(value: Any, name: str) -> int:
    """Validate that ``value`` is a non-boolean integer >= 0."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__}."
        )
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}.")
    return value


def _validate_seed_value(seed: int) -> int:
    """Validate an explicit experiment seed in the 63-bit range ``[0, 2**63 - 1]``."""
    numeric = _validate_non_negative_int(seed, "seed")
    if numeric > MAX_EXPERIMENT_SEED:
        raise ValueError(
            f"seed must be <= {MAX_EXPERIMENT_SEED} (2**63 - 1), got {numeric!r}."
        )
    return numeric


def _validate_positive_int(value: Any, name: str) -> int:
    """Validate that ``value`` is a non-boolean integer >= 1."""
    numeric = _validate_non_negative_int(value, name)
    if numeric < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}.")
    return numeric


def _validate_bool(value: Any, name: str) -> bool:
    """Validate that ``value`` is strictly a boolean."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}.")
    return value


def _validate_non_empty_str(value: Any, name: str) -> str:
    """Validate that ``value`` is a non-empty string after stripping."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} must not be empty.")
    return cleaned


def _reject_non_finite_json(constant: str) -> Any:
    """Reject non-standard JSON constants such as NaN and Infinity."""
    raise ValueError(
        f"Non-finite JSON constant {constant!r} is not permitted in experiment configs."
    )


def _check_mapping_keys(
    mapping: Mapping[str, Any],
    allowed_keys: frozenset[str],
    context: str,
) -> None:
    """Ensure all keys in ``mapping`` are strings belonging to ``allowed_keys``."""
    for key in mapping:
        if not isinstance(key, str):
            raise TypeError(
                f"{context} keys must be strings, got {type(key).__name__}."
            )
    unknown = set(mapping.keys()) - allowed_keys
    if unknown:
        sorted_unknown = ", ".join(sorted(unknown))
        raise ValueError(f"Unknown keys in {context}: {sorted_unknown}.")


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Immutable specification for executing and reproducing a single experiment.

    Wraps ``SimulationConfig`` with experiment-level run controls (step count or
    target duration, extinction early-stopping, CSV recording cadence, in-memory
    history policy, optional explicit food patches, and descriptive metadata).
    """

    name: str = "experiment"
    description: str = ""
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    num_steps: int | None = None
    duration: float | None = None
    stop_on_extinction: bool = False
    record_interval: int = 1
    record_history: bool = False
    patches: tuple[FoodPatch, ...] | None = None
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        name = _validate_non_empty_str(self.name, "name")
        if not isinstance(self.description, str):
            raise TypeError(
                f"description must be a str, got {type(self.description).__name__}."
            )
        if not isinstance(self.simulation, SimulationConfig):
            raise TypeError(
                "simulation must be a SimulationConfig instance, "
                f"got {type(self.simulation).__name__}."
            )
        if self.simulation.seed is not None:
            _validate_seed_value(self.simulation.seed)

        if self.num_steps is not None and self.duration is not None:
            raise ValueError(
                "Specify either num_steps or duration, not both."
            )

        if self.num_steps is None and self.duration is None:
            resolved_steps: int | None = 1000
            resolved_duration: float | None = None
        elif self.num_steps is not None:
            resolved_steps = _validate_non_negative_int(
                self.num_steps, "num_steps"
            )
            resolved_duration = None
        else:
            resolved_steps = None
            resolved_duration = _validate_non_negative(
                self.duration, "duration"
            )

        stop_on_extinction = _validate_bool(
            self.stop_on_extinction, "stop_on_extinction"
        )
        record_interval = _validate_positive_int(
            self.record_interval, "record_interval"
        )
        record_history = _validate_bool(self.record_history, "record_history")

        if self.patches is None:
            resolved_patches: tuple[FoodPatch, ...] | None = None
        else:
            if isinstance(self.patches, (str, bytes, bytearray)) or not isinstance(
                self.patches, Sequence
            ):
                raise TypeError(
                    "patches must be a sequence of FoodPatch objects or None, "
                    f"got {type(self.patches).__name__}."
                )
            patch_list: list[FoodPatch] = []
            for idx, patch in enumerate(self.patches):
                if not isinstance(patch, FoodPatch):
                    raise TypeError(
                        f"patches[{idx}] must be a FoodPatch instance, "
                        f"got {type(patch).__name__}."
                    )
                if not (
                    0.0 <= patch.x <= self.simulation.world_width
                    and 0.0 <= patch.y <= self.simulation.world_height
                ):
                    raise ValueError(
                        f"patches[{idx}] at ({patch.x}, {patch.y}) lies outside "
                        f"world bounds [0, {self.simulation.world_width}] x "
                        f"[0, {self.simulation.world_height}]."
                    )
                patch_list.append(patch)
            resolved_patches = tuple(patch_list)

        if isinstance(self.tags, (str, bytes, bytearray)) or not isinstance(
            self.tags, Sequence
        ):
            raise TypeError(
                f"tags must be a sequence of strings, got {type(self.tags).__name__}."
            )
        resolved_tags = tuple(
            _validate_non_empty_str(tag, f"tags[{idx}]")
            for idx, tag in enumerate(self.tags)
        )

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "num_steps", resolved_steps)
        object.__setattr__(self, "duration", resolved_duration)
        object.__setattr__(self, "stop_on_extinction", stop_on_extinction)
        object.__setattr__(self, "record_interval", record_interval)
        object.__setattr__(self, "record_history", record_history)
        object.__setattr__(self, "patches", resolved_patches)
        object.__setattr__(self, "tags", resolved_tags)

    @property
    def effective_num_steps(self) -> int:
        """Return exact simulation steps to run from ``num_steps`` or ``duration``.

        Uses ``math.isclose`` against the nearest integer so binary floating-point
        representation error in ``duration / dt`` does not add a spurious extra
        step, then applies ``math.ceil`` for non-multiple positive durations.
        """
        if self.num_steps is not None:
            return self.num_steps
        assert self.duration is not None
        if self.duration == 0.0:
            return 0
        ratio = self.duration / self.simulation.dt
        if not math.isfinite(ratio):
            raise ValueError(
                f"duration / dt produced a non-finite step ratio ({ratio!r})."
            )
        nearest = round(ratio)
        if nearest >= 1 and math.isclose(
            ratio, nearest, rel_tol=1e-12, abs_tol=0.0
        ):
            return nearest
        return math.ceil(ratio)

    @property
    def effective_duration(self) -> float:
        """Return total simulated time covered by ``effective_num_steps``."""
        return self.effective_num_steps * self.simulation.dt


def resolve_seed(seed: int | None = None) -> int:
    """Resolve ``seed`` into a validated 63-bit integer in ``[0, 2**63 - 1]``.

    Both explicit seeds and auto-generated seeds share the inclusive range
    ``[0, MAX_EXPERIMENT_SEED]`` (``[0, 2**63 - 1]``). When ``seed is None``,
    draws a fresh value using ``secrets.randbits(63)`` so normal unseeded runs
    obtain a recordable, replayable master seed before constructing ``Simulation``.
    """
    if seed is None:
        return secrets.randbits(63)
    return _validate_seed_value(seed)


def resolve_experiment_config(
    config: ExperimentConfig,
    *,
    seed: int | None = None,
) -> ExperimentConfig:
    """Return a copy of ``config`` with a guaranteed concrete integer ``seed``."""
    if not isinstance(config, ExperimentConfig):
        raise TypeError(
            "config must be an ExperimentConfig instance, "
            f"got {type(config).__name__}."
        )
    target_seed = (
        resolve_seed(seed)
        if seed is not None
        else resolve_seed(config.simulation.seed)
    )
    resolved_sim = replace(config.simulation, seed=target_seed)
    return replace(config, simulation=resolved_sim)


def _organism_config_to_dict(cfg: OrganismConfig) -> dict[str, float]:
    return {
        "max_energy": cfg.max_energy,
        "initial_energy": cfg.initial_energy,
        "max_speed": cfg.max_speed,
        "max_turn_rate": cfg.max_turn_rate,
        "basal_metabolism": cfg.basal_metabolism,
        "movement_cost_rate": cfg.movement_cost_rate,
        "eat_rate": cfg.eat_rate,
        "eat_radius": cfg.eat_radius,
        "energy_per_resource": cfg.energy_per_resource,
        "reproduction_threshold": cfg.reproduction_threshold,
        "offspring_energy_fraction": cfg.offspring_energy_fraction,
        "reproduction_efficiency": cfg.reproduction_efficiency,
    }


def _organism_config_from_dict(data: Mapping[str, Any]) -> OrganismConfig:
    if not isinstance(data, Mapping):
        raise TypeError(
            f"organism_config must be a JSON object, got {type(data).__name__}."
        )
    _check_mapping_keys(data, _ORGANISM_KEYS, "organism_config")
    return OrganismConfig(**data)


def _simulation_config_to_dict(cfg: SimulationConfig) -> dict[str, Any]:
    return {
        "world_width": cfg.world_width,
        "world_height": cfg.world_height,
        "dt": cfg.dt,
        "cell_size": cfg.cell_size,
        "max_capacity": cfg.max_capacity,
        "regeneration_rate": cfg.regeneration_rate,
        "baseline_capacity": cfg.baseline_capacity,
        "num_patches": cfg.num_patches,
        "patch_spread_range": list(cfg.patch_spread_range),
        "patch_peak_range": (
            None if cfg.patch_peak_range is None else list(cfg.patch_peak_range)
        ),
        "initial_resource_fill_ratio": cfg.initial_resource_fill_ratio,
        "initial_population": cfg.initial_population,
        "max_population": cfg.max_population,
        "organism_config": _organism_config_to_dict(cfg.organism_config),
        "initial_energy": cfg.initial_energy,
        "seed": cfg.seed,
    }


def _simulation_config_from_dict(data: Mapping[str, Any]) -> SimulationConfig:
    if not isinstance(data, Mapping):
        raise TypeError(
            f"simulation must be a JSON object, got {type(data).__name__}."
        )
    _check_mapping_keys(data, _SIMULATION_KEYS, "simulation")

    kwargs: dict[str, Any] = dict(data)
    if "organism_config" in kwargs:
        kwargs["organism_config"] = _organism_config_from_dict(
            kwargs["organism_config"]
        )
    if "patch_spread_range" in kwargs and isinstance(
        kwargs["patch_spread_range"], list
    ):
        kwargs["patch_spread_range"] = tuple(kwargs["patch_spread_range"])
    if (
        "patch_peak_range" in kwargs
        and kwargs["patch_peak_range"] is not None
        and isinstance(kwargs["patch_peak_range"], list)
    ):
        kwargs["patch_peak_range"] = tuple(kwargs["patch_peak_range"])

    return SimulationConfig(**kwargs)


def experiment_config_to_dict(config: ExperimentConfig) -> dict[str, Any]:
    """Serialize an ``ExperimentConfig`` into a JSON-compatible dictionary."""
    if not isinstance(config, ExperimentConfig):
        raise TypeError(
            "config must be an ExperimentConfig instance, "
            f"got {type(config).__name__}."
        )
    return {
        "schema_version": EXPERIMENT_SCHEMA_VERSION,
        "name": config.name,
        "description": config.description,
        "simulation": _simulation_config_to_dict(config.simulation),
        "num_steps": config.num_steps,
        "duration": config.duration,
        "stop_on_extinction": config.stop_on_extinction,
        "record_interval": config.record_interval,
        "record_history": config.record_history,
        "patches": (
            None
            if config.patches is None
            else [
                {
                    "x": patch.x,
                    "y": patch.y,
                    "spread": patch.spread,
                    "peak_amount": patch.peak_amount,
                }
                for patch in config.patches
            ]
        ),
        "tags": list(config.tags),
    }


def experiment_config_from_dict(data: Mapping[str, Any]) -> ExperimentConfig:
    """Deserialize and strictly validate an ``ExperimentConfig`` from a mapping."""
    if not isinstance(data, Mapping):
        raise TypeError(
            f"Experiment config must be a JSON object, got {type(data).__name__}."
        )
    _check_mapping_keys(data, _TOP_LEVEL_KEYS, "experiment_config")

    if "schema_version" in data:
        version = _validate_positive_int(data["schema_version"], "schema_version")
        if version != EXPERIMENT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported experiment config schema_version {version}; "
                f"expected {EXPERIMENT_SCHEMA_VERSION}."
            )

    if "simulation" in data:
        simulation = _simulation_config_from_dict(data["simulation"])
    else:
        simulation = SimulationConfig()

    raw_patches = data.get("patches")
    if raw_patches is None:
        patches: tuple[FoodPatch, ...] | None = None
    else:
        if isinstance(raw_patches, (str, bytes, bytearray)) or not isinstance(
            raw_patches, Sequence
        ):
            raise TypeError(
                f"patches must be a JSON array or null, got {type(raw_patches).__name__}."
            )
        parsed_patches: list[FoodPatch] = []
        for idx, item in enumerate(raw_patches):
            if not isinstance(item, Mapping):
                raise TypeError(
                    f"patches[{idx}] must be a JSON object, got {type(item).__name__}."
                )
            _check_mapping_keys(item, _PATCH_KEYS, f"patches[{idx}]")
            parsed_patches.append(FoodPatch(**item))
        patches = tuple(parsed_patches)

    raw_tags = data.get("tags", ())
    if isinstance(raw_tags, (str, bytes, bytearray)) or not isinstance(
        raw_tags, Sequence
    ):
        raise TypeError(
            f"tags must be a JSON array of strings, got {type(raw_tags).__name__}."
        )

    return ExperimentConfig(
        name=data.get("name", "experiment"),
        description=data.get("description", ""),
        simulation=simulation,
        num_steps=data.get("num_steps"),
        duration=data.get("duration"),
        stop_on_extinction=data.get("stop_on_extinction", False),
        record_interval=data.get("record_interval", 1),
        record_history=data.get("record_history", False),
        patches=patches,
        tags=tuple(raw_tags),
    )


def save_experiment_config(
    config: ExperimentConfig,
    path: str | Path,
) -> Path:
    """Write ``config`` to a formatted JSON file, rejecting non-finite values."""
    target = Path(path)
    payload = experiment_config_to_dict(config)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return target


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ``ExperimentConfig`` from a JSON file."""
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        data = json.load(handle, parse_constant=_reject_non_finite_json)
    return experiment_config_from_dict(data)
