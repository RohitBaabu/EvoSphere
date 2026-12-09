"""Off-screen unit tests for WorldRenderer and Theme."""

from __future__ import annotations

import math

import numpy as np
import pygame
import pytest

from src.agents.organism import OrganismConfig
from src.environment.resources import FoodPatch
from src.simulation.engine import Simulation, SimulationConfig
from src.visualization.camera import Camera
from src.visualization.renderer import WorldRenderer
from src.visualization.theme import DEFAULT_THEME


class TestWorldRenderer:
    """Off-screen surface tests for terrain, caching, clipping, and creatures."""

    def test_offscreen_render_and_simulation_immutability(self) -> None:
        cfg = SimulationConfig(initial_population=5, seed=42)
        sim = Simulation(cfg)
        sim.step()
        snapshot = sim.get_render_snapshot()

        before_res = sim.resources.total_resources
        before_orgs = [
            (o.id, o.x, o.y, o.heading, o.energy, o.age)
            for o in sim.population.organisms
        ]

        surface = pygame.Surface((400, 300))
        camera = Camera(400, 300)
        camera.fit_world(*snapshot.world_dimensions)

        renderer = WorldRenderer(DEFAULT_THEME)
        renderer.render(surface, snapshot, camera)

        # Simulation state must be untouched
        assert sim.resources.total_resources == before_res
        assert [
            (o.id, o.x, o.y, o.heading, o.energy, o.age)
            for o in sim.population.organisms
        ] == before_orgs

    def test_terrain_y_axis_matches_world_coordinates(self) -> None:
        # Place a bright food patch in the upper-left (x=20, y=80) in Y-up coords
        patch = FoodPatch(x=20.0, y=80.0, spread=6.0, peak_amount=100.0)
        cfg = SimulationConfig(
            world_width=100.0,
            world_height=100.0,
            initial_population=0,
            seed=1,
        )
        sim = Simulation(cfg, patches=[patch])
        snapshot = sim.get_render_snapshot()

        surface = pygame.Surface((400, 400))
        camera = Camera(400, 400)
        camera.fit_world(100.0, 100.0, padding=0.0)

        renderer = WorldRenderer()
        renderer.render(surface, snapshot, camera)

        # World (20, 80) maps to screen (80, 80) (top-left quadrant)
        sx_patch, sy_patch = camera.world_to_screen(20.0, 80.0)
        sx_bottom_left, sy_bottom_left = camera.world_to_screen(20.0, 20.0)
        sx_top_right, sy_top_right = camera.world_to_screen(80.0, 80.0)

        assert sx_patch < 200 and sy_patch < 200
        patch_green = surface.get_at((round(sx_patch), round(sy_patch)))[1]
        bl_green = surface.get_at(
            (round(sx_bottom_left), round(sy_bottom_left))
        )[1]
        tr_green = surface.get_at((round(sx_top_right), round(sy_top_right)))[1]

        assert patch_green > bl_green + 40
        assert patch_green > tr_green + 40

    def test_depleted_patch_retains_faint_capacity_tint(self) -> None:
        patch = FoodPatch(x=50.0, y=50.0, spread=8.0, peak_amount=100.0)
        cfg = SimulationConfig(
            world_width=100.0,
            world_height=100.0,
            initial_population=0,
            initial_resource_fill_ratio=0.0,
            seed=2,
        )
        sim = Simulation(cfg, patches=[patch])
        snapshot = sim.get_render_snapshot()

        surface = pygame.Surface((300, 300))
        camera = Camera(300, 300)
        camera.fit_world(100.0, 100.0, padding=0.0)
        renderer = WorldRenderer()
        renderer.render(surface, snapshot, camera)

        center_color = surface.get_at((150, 150))[:3]
        corner_color = surface.get_at((10, 10))[:3]
        assert center_color != corner_color
        assert center_color[1] > corner_color[1]

    def test_terrain_surface_caching_and_rebuild_on_change(self) -> None:
        cfg = SimulationConfig(
            world_width=40.0,
            world_height=40.0,
            initial_population=0,
            initial_resource_fill_ratio=0.5,
            regeneration_rate=0.5,
            seed=7,
        )
        sim = Simulation(cfg)
        surface = pygame.Surface((300, 300))
        camera = Camera(300, 300)
        camera.fit_world(40.0, 40.0)
        renderer = WorldRenderer(resource_change_threshold=0.25)

        snap_1 = sim.get_render_snapshot()
        renderer.render(surface, snap_1, camera)
        assert renderer.terrain_rebuild_count == 1

        # Re-rendering unchanged snapshot (or zooming/panning) reuses cache
        camera.zoom_at(150.0, 150.0, 1.5)
        renderer.render(surface, snap_1, camera)
        assert renderer.terrain_rebuild_count == 1

        # Significant resource regeneration triggers rebuild
        sim.step(dt=1.0)
        snap_2 = sim.get_render_snapshot()
        renderer.render(surface, snap_2, camera)
        assert renderer.terrain_rebuild_count == 2

        # Manual clear_cache triggers rebuild on next render
        renderer.clear_cache()
        renderer.render(surface, snap_2, camera)
        assert renderer.terrain_rebuild_count == 3

    def test_extreme_zoom_and_offscreen_pan_clipping(self) -> None:
        sim = Simulation(SimulationConfig(initial_population=2, seed=11))
        snapshot = sim.get_render_snapshot()
        surface = pygame.Surface((320, 240))
        renderer = WorldRenderer()

        # Extreme zoom-in should clip to viewport cells without large allocations
        zoomed_cam = Camera(320, 240, center_x=50.0, center_y=50.0, zoom=200.0)
        renderer.render(surface, snapshot, zoomed_cam)

        # Off-screen pan fills only background_color
        offscreen_cam = Camera(
            320, 240, center_x=-500.0, center_y=-500.0, zoom=8.0
        )
        renderer.render(surface, snapshot, offscreen_cam)
        assert surface.get_at((160, 120))[:3] == DEFAULT_THEME.background_color

    def test_procedural_creature_orientation_eyes_and_energy_color(
        self,
    ) -> None:
        cfg = SimulationConfig(
            world_width=40.0,
            world_height=40.0,
            initial_population=0,
            baseline_capacity=0.0,
            num_patches=0,
            seed=5,
        )
        sim = Simulation(cfg, patches=[])
        org_high = sim.population.create_organism(
            15.0,
            20.0,
            heading=0.0,
            speed=3.0,
            energy=95.0,
            config=OrganismConfig(max_energy=100.0),
        )
        org_low = sim.population.create_organism(
            25.0,
            20.0,
            heading=math.pi / 2,
            speed=0.0,
            energy=10.0,
            config=OrganismConfig(max_energy=100.0),
        )
        assert org_high.alive and org_low.alive

        snapshot = sim.get_render_snapshot()
        surface = pygame.Surface((400, 400))
        camera = Camera(400, 400)
        camera.fit_world(40.0, 40.0, padding=0.0)

        renderer = WorldRenderer()
        renderer.render(surface, snapshot, camera)

        hx, hy = camera.world_to_screen(15.0, 20.0)
        lx, ly = camera.world_to_screen(25.0, 20.0)
        high_center_rgb = surface.get_at((round(hx), round(hy)))[:3]
        low_center_rgb = surface.get_at((round(lx), round(ly)))[:3]

        # Both creatures visibly differ from terrain and from each other by energy
        assert high_center_rgb != DEFAULT_THEME.world_base_color
        assert low_center_rgb != DEFAULT_THEME.world_base_color
        assert high_center_rgb != low_center_rgb

        # Orientation check for org_high (heading=0 -> nose points +x, tail -x):
        # nose tip at +1.05 * body_r should be drawn, while perpendicular +y at
        # 1.05 * body_r is empty terrain (proving elongated oriented shape).
        nose_x = round(hx + 8.0)
        perp_y = round(hy - 9.0)
        nose_rgb = surface.get_at((nose_x, round(hy)))[:3]
        perp_rgb = surface.get_at((round(hx), perp_y))[:3]
        assert sum(abs(c - b) for c, b in zip(nose_rgb, DEFAULT_THEME.world_base_color)) > 40
        assert max(abs(c - b) for c, b in zip(perp_rgb, DEFAULT_THEME.world_base_color)) <= 4

    def test_renderer_validation(self) -> None:
        with pytest.raises(TypeError):
            WorldRenderer(theme="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            WorldRenderer(resource_change_threshold=-0.1)
        with pytest.raises(ValueError):
            WorldRenderer(max_capacity_hint=0.0)

        renderer = WorldRenderer()
        sim = Simulation(SimulationConfig(initial_population=0, seed=1))
        snap = sim.get_render_snapshot()
        surf = pygame.Surface((100, 100))
        cam = Camera(100, 100)

        with pytest.raises(TypeError):
            renderer.render("not surface", snap, cam)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            renderer.render(surf, "not snapshot", cam)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            renderer.render(surf, snap, "not camera")  # type: ignore[arg-type]

    def test_seeded_food_distribution_reproducibility_and_distinct_seeds(self) -> None:
        cfg_a1 = SimulationConfig(initial_population=0, seed=101)
        cfg_a2 = SimulationConfig(initial_population=0, seed=101)
        cfg_b = SimulationConfig(initial_population=0, seed=202)

        snap_a1 = Simulation(cfg_a1).get_render_snapshot()
        snap_a2 = Simulation(cfg_a2).get_render_snapshot()
        snap_b = Simulation(cfg_b).get_render_snapshot()

        assert np.array_equal(snap_a1.resource_grid, snap_a2.resource_grid)
        assert np.array_equal(snap_a1.capacity_grid, snap_a2.capacity_grid)
        assert not np.array_equal(snap_a1.resource_grid, snap_b.resource_grid)

        cam = Camera(320, 320)
        cam.fit_world(*snap_a1.world_dimensions)

        s_a1 = pygame.Surface((320, 320))
        s_a2 = pygame.Surface((320, 320))
        s_b = pygame.Surface((320, 320))

        WorldRenderer().render(s_a1, snap_a1, cam)
        WorldRenderer().render(s_a2, snap_a2, cam)
        WorldRenderer().render(s_b, snap_b, cam)

        assert pygame.image.tobytes(s_a1, "RGB") == pygame.image.tobytes(s_a2, "RGB")
        assert pygame.image.tobytes(s_a1, "RGB") != pygame.image.tobytes(s_b, "RGB")

    def test_resource_depletion_and_regeneration_visual_correspondence(self) -> None:
        patch = FoodPatch(x=50.0, y=50.0, spread=12.0, peak_amount=10.0)
        cfg = SimulationConfig(
            world_width=100.0,
            world_height=100.0,
            initial_population=0,
            num_patches=0,
            baseline_capacity=0.0,
            regeneration_rate=0.4,
            seed=17,
        )
        sim = Simulation(cfg, patches=[patch])
        renderer = WorldRenderer()
        cam = Camera(300, 300)
        cam.fit_world(100.0, 100.0)

        surf_full = pygame.Surface((300, 300))
        renderer.render(surf_full, sim.get_render_snapshot(), cam)
        assert renderer.particle_rebuild_count == 1
        assert renderer.particle_count > 0

        # Deplete resources mechanically across the patch
        consumed = sim.resources.consume(50.0, 50.0, 100_000.0, radius=25.0)
        assert consumed > 0.0

        surf_depleted = pygame.Surface((300, 300))
        renderer.render(surf_depleted, sim.get_render_snapshot(), cam)

        # Particle positions stay cached (not regenerated per depletion/regeneration)
        assert renderer.particle_rebuild_count == 1

        arr_full = pygame.surfarray.array3d(surf_full)
        arr_depleted = pygame.surfarray.array3d(surf_depleted)
        assert not np.array_equal(arr_full, arr_depleted)

        # Sample patch core region around center
        green_full = float(arr_full[110:190, 110:190, 1].mean())
        green_depleted = float(arr_depleted[110:190, 110:190, 1].mean())
        assert green_depleted < green_full - 15.0

        # Regenerate mechanically back toward capacity
        for _ in range(60):
            sim.step()

        surf_regen = pygame.Surface((300, 300))
        renderer.render(surf_regen, sim.get_render_snapshot(), cam)
        assert renderer.particle_rebuild_count == 1

        arr_regen = pygame.surfarray.array3d(surf_regen)
        green_regen = float(arr_regen[110:190, 110:190, 1].mean())
        assert green_regen > green_depleted + 15.0

    def test_particle_placement_is_deterministic_across_renderers(self) -> None:
        sim = Simulation(SimulationConfig(initial_population=0, seed=55))
        snap = sim.get_render_snapshot()
        cam = Camera(300, 300)
        cam.fit_world(*snap.world_dimensions)

        r1 = WorldRenderer()
        r2 = WorldRenderer()
        s1 = pygame.Surface((300, 300))
        s2 = pygame.Surface((300, 300))

        r1.render(s1, snap, cam)
        r2.render(s2, snap, cam)

        assert r1.particle_count > 0
        assert r1.particle_count == r2.particle_count
        assert r1.particle_rebuild_count == 1
        assert r2.particle_rebuild_count == 1
        assert pygame.image.tobytes(s1, "RGB") == pygame.image.tobytes(s2, "RGB")

    def test_terrain_cache_rebuilds_on_accumulated_gradual_resource_changes(self) -> None:
        cfg = SimulationConfig(
            world_width=100.0,
            world_height=100.0,
            cell_size=2.0,
            initial_population=0,
            num_patches=0,
            baseline_capacity=5.0,
            regeneration_rate=0.0,
            seed=9,
        )
        sim = Simulation(cfg, patches=())
        renderer = WorldRenderer(resource_change_threshold=0.5)
        cam = Camera(200, 200)
        cam.fit_world(100.0, 100.0)
        surf = pygame.Surface((200, 200))

        renderer.render(surf, sim.get_render_snapshot(), cam)
        assert renderer.terrain_rebuild_count == 1

        # Consume 0.2 (< threshold 0.5) in 30 distinct cells so max_diff <= 0.2
        # while total_diff == 6.0 > threshold * 10.0 (5.0).
        for idx in range(30):
            x = 5.0 + (idx % 10) * 8.0
            y = 5.0 + (idx // 10) * 8.0
            sim.resources.consume(x, y, 0.2)

        renderer.render(surf, sim.get_render_snapshot(), cam)
        assert renderer.terrain_rebuild_count == 2
