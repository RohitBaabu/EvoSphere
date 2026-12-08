"""Headless unit tests for SimulationApp and main configuration."""

from __future__ import annotations

import pygame
import pytest

import main as app_main
from src.simulation.engine import Simulation, SimulationConfig
from src.visualization.app import SimulationApp
from src.visualization.ui import UIAction


class TestSimulationApp:
    """Tests for accumulator, controls, UI dispatch, resize, and reset."""

    def test_initial_state_and_fixed_timestep_accumulator(self) -> None:
        sim = Simulation(SimulationConfig(dt=0.1, initial_population=3, seed=42))
        app = SimulationApp(
            sim, width=1280, height=800, max_frame_dt=0.1, max_catchup_steps=4
        )

        assert app.camera.viewport_size == (1280, 800)
        assert app.speed_multiplier == 1.0
        assert sim.step_count == 0

        # Sub-dt frame accumulates without stepping yet
        assert app.update_simulation(0.04) == 0
        assert sim.step_count == 0
        assert app.accumulator == pytest.approx(0.04)

        # Next frame crosses 0.1 -> executes 1 step with 0.02 remainder
        assert app.update_simulation(0.08) == 1
        assert sim.step_count == 1
        assert app.accumulator == pytest.approx(0.02)

        # Lag spike is clamped by max_frame_dt and max_catchup_steps
        app.increase_speed()  # 2.0x
        app.increase_speed()  # 4.0x
        # 1.0s frame clamped to 0.1s * 4.0x = 0.4s -> +0.02 = 0.42 -> 4 steps (capped)
        steps = app.update_simulation(1.0)
        assert steps == 4
        assert sim.step_count == 5

        # Pausing clears accumulator and blocks updates
        app.toggle_pause()
        assert sim.paused is True
        assert app.accumulator == 0.0
        assert app.update_simulation(0.5) == 0
        assert sim.step_count == 5
        assert app.accumulator == 0.0

    def test_keyboard_and_button_controls_and_reproducible_reset(self) -> None:
        sim = Simulation(SimulationConfig(dt=0.1, initial_population=4, seed=77))
        app = SimulationApp(sim)
        initial_positions = [o.position for o in sim.population.organisms]

        # Space pauses
        app.handle_event(
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)
        )
        assert sim.paused is True

        # N single-steps while remaining paused
        app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n))
        assert sim.step_count == 1
        assert sim.paused is True

        # Speed +/- controls
        app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_EQUALS))
        assert app.speed_multiplier == 2.0
        app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_MINUS))
        assert app.speed_multiplier == 1.0

        # Click Reset button -> clears time, step_count, accumulator, terrain cache
        reset_btn = next(
            b for b in app.hud.buttons if b.action == UIAction.RESET
        )
        app.handle_event(
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=reset_btn.rect.center
            )
        )
        assert sim.step_count == 0
        assert sim.time == 0.0
        assert sim.paused is False
        assert app.accumulator == 0.0
        assert [o.position for o in sim.population.organisms] == initial_positions

        # Clicking Play/Pause, Step, Speed buttons works cleanly
        toggle_btn = next(
            b for b in app.hud.buttons if b.action == UIAction.TOGGLE_PAUSE
        )
        step_btn = next(
            b for b in app.hud.buttons if b.action == UIAction.STEP_ONCE
        )
        up_btn = next(
            b for b in app.hud.buttons if b.action == UIAction.SPEED_UP
        )
        down_btn = next(
            b for b in app.hud.buttons if b.action == UIAction.SPEED_DOWN
        )
        app.handle_event(
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=toggle_btn.rect.center
            )
        )
        assert sim.paused is True
        app.handle_event(
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=step_btn.rect.center
            )
        )
        assert sim.step_count == 1
        assert sim.paused is True
        app.handle_event(
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=up_btn.rect.center
            )
        )
        assert app.speed_multiplier == 2.0
        app.handle_event(
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=down_btn.rect.center
            )
        )
        assert app.speed_multiplier == 1.0

        # R key resets cleanly too
        app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r))
        assert sim.step_count == 0

        # Escape and QUIT stop running state
        app._running = True
        app.handle_event(
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)
        )
        assert app.running is False

        app._running = True
        app.handle_event(pygame.event.Event(pygame.QUIT))
        assert app.running is False

    def test_camera_pan_zoom_fit_and_window_resize(self) -> None:
        sim = Simulation(SimulationConfig(initial_population=2, seed=5))
        app = SimulationApp(sim, width=1000, height=800)

        initial_zoom = app.camera.zoom
        # Resize before manual pan/zoom keeps world fitted to new viewport
        app.handle_event(pygame.event.Event(pygame.VIDEORESIZE, w=600, h=400))
        assert app.camera.viewport_size == (600, 400)
        assert app.camera.zoom < initial_zoom

        # Mouse wheel zooms toward cursor
        cursor = (200, 150)
        world_before = app.camera.screen_to_world(*cursor)
        app.handle_event(
            pygame.event.Event(pygame.MOUSEWHEEL, y=2), mouse_pos=cursor
        )
        assert app.camera.screen_to_world(*cursor) == pytest.approx(world_before)
        zoomed_level = app.camera.zoom

        # Mouse drag on world canvas pans camera
        center_before = app.camera.center
        app.handle_event(
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=(300, 200)
            )
        )
        app.handle_event(
            pygame.event.Event(pygame.MOUSEMOTION, pos=(350, 230))
        )
        app.handle_event(
            pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(350, 230))
        )
        assert app.camera.center != center_before

        # Resizing after manual adjustment preserves user zoom
        app.resize(900, 700)
        assert app.camera.zoom == pytest.approx(zoomed_level)

        # F re-fits entire world to viewport
        app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_f))
        assert app.camera.center == pytest.approx((50.0, 50.0))

    def test_render_frame_and_main_config(self) -> None:
        cfg = app_main.build_default_config(seed=123)
        parsed = app_main.parse_args(["--seed", "99"])
        assert cfg.seed == 123
        assert parsed.seed == 99

        sim = Simulation(cfg)
        app = SimulationApp(sim, width=800, height=600)
        surf = pygame.Surface((800, 600))
        snap = app.render_frame(surf, fps=60.0, mouse_pos=(400, 300))
        assert snap.stats.step_index == 0
        assert len(snap.organisms) == cfg.initial_population

        with pytest.raises(TypeError):
            SimulationApp("not a sim")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            app.update_simulation(-0.1)
        with pytest.raises(TypeError):
            app.update_simulation(True)
