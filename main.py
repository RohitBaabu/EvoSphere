"""Entry point for launching the interactive EvoSphere ecosystem simulation."""

from __future__ import annotations

import argparse
import math

from src.agents.organism import OrganismConfig
from src.simulation.engine import Simulation, SimulationConfig
from src.visualization.app import SimulationApp


def build_default_config(seed: int | None = 42) -> SimulationConfig:
    """Create a balanced ecosystem configuration for interactive visualization."""
    organism_cfg = OrganismConfig(
        max_energy=100.0,
        initial_energy=65.0,
        max_speed=10.0,
        max_turn_rate=math.pi * 1.5,
        basal_metabolism=0.5,
        movement_cost_rate=0.12,
        eat_rate=8.0,
        eat_radius=1.2,
        energy_per_resource=1.0,
        reproduction_threshold=85.0,
        offspring_energy_fraction=0.5,
    )
    return SimulationConfig(
        world_width=100.0,
        world_height=100.0,
        dt=0.05,
        cell_size=1.0,
        max_capacity=100.0,
        regeneration_rate=0.08,
        baseline_capacity=1.5,
        num_patches=6,
        patch_spread_range=(6.0, 14.0),
        initial_population=25,
        max_population=150,
        organism_config=organism_cfg,
        seed=seed,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse optional command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Launch the EvoSphere artificial-life ecosystem simulator."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible simulation runs (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Initialize and run the EvoSphere Pygame CE application."""
    args = parse_args(argv)
    config = build_default_config(seed=args.seed)
    simulation = Simulation(config)
    app = SimulationApp(simulation)
    app.run()


if __name__ == "__main__":
    main()
