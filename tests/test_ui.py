"""Headless unit tests for HudOverlay, UIButton, and UIAction."""

from __future__ import annotations

import pygame
import pytest

from src.simulation.engine import Simulation, SimulationConfig
from src.visualization.theme import DEFAULT_THEME
from src.visualization.ui import HudOverlay, UIAction


class TestHudOverlay:
    """Tests for HUD layout, hit testing, off-screen drawing, and validation."""

    def test_layout_button_rects_and_hit_detection(self) -> None:
        hud = HudOverlay(DEFAULT_THEME)
        buttons = hud.layout(1280, 800, paused=False)

        actions = [btn.action for btn in buttons]
        assert actions == [
            UIAction.TOGGLE_PAUSE,
            UIAction.STEP_ONCE,
            UIAction.RESET,
            UIAction.SPEED_DOWN,
            UIAction.SPEED_UP,
            UIAction.FIT_WORLD,
        ]
        assert buttons[0].label == "Pause"

        # Distinct non-overlapping rectangles
        for i, b1 in enumerate(buttons):
            assert hud.handle_click(b1.rect.center) == b1.action
            assert hud.contains_point(b1.rect.center) is True
            for j, b2 in enumerate(buttons):
                if i != j:
                    assert not b1.rect.colliderect(b2.rect)

        assert hud.handle_click((640, 400)) is None
        assert hud.contains_point((640, 400)) is False
        assert hud.contains_point(hud.panel_rect.center) is True

        paused_buttons = hud.layout(1280, 800, paused=True)
        assert paused_buttons[0].label == "Play"

    def test_offscreen_draw_updates_layout_and_preserves_simulation(
        self,
    ) -> None:
        sim = Simulation(SimulationConfig(initial_population=4, seed=12))
        sim.step()
        snap = sim.get_render_snapshot()

        surface = pygame.Surface((1000, 700))
        hud = HudOverlay()
        hud.draw(
            surface,
            snap,
            fps=60.0,
            speed_multiplier=2.0,
            mouse_pos=hud.panel_rect.center,
        )

        # Bar should be positioned near bottom of 1000x700 surface
        assert hud.bar_rect.bottom <= 700
        assert hud.bar_rect.centerx == pytest.approx(500, abs=2)
        assert sim.step_count == 1

    def test_validation_rejects_invalid_inputs(self) -> None:
        with pytest.raises(TypeError):
            HudOverlay(theme="bad")  # type: ignore[arg-type]

        hud = HudOverlay()
        with pytest.raises(ValueError):
            hud.layout(0, 800)
        with pytest.raises(TypeError):
            hud.layout(True, 800)

        sim = Simulation(SimulationConfig(initial_population=0, seed=1))
        snap = sim.get_render_snapshot()
        surf = pygame.Surface((400, 300))

        with pytest.raises(TypeError):
            hud.draw("bad", snap, fps=60.0, speed_multiplier=1.0)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            hud.draw(surf, "bad", fps=60.0, speed_multiplier=1.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            hud.draw(surf, snap, fps=-1.0, speed_multiplier=1.0)
        with pytest.raises(TypeError):
            hud.draw(surf, snap, fps=60.0, speed_multiplier=True)
