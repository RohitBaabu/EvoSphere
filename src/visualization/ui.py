"""HUD overlay and interactive button controls for EvoSphere visualization."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
import math
from numbers import Real

import pygame

from src.simulation.engine import RenderSnapshot
from src.visualization.theme import DEFAULT_THEME, Theme


class UIAction(Enum):
    """High-level UI commands emitted by HUD controls."""

    TOGGLE_PAUSE = auto()
    STEP_ONCE = auto()
    RESET = auto()
    SPEED_DOWN = auto()
    SPEED_UP = auto()
    FIT_WORLD = auto()


@dataclass(frozen=True, slots=True)
class UIButton:
    """Clickable button descriptor with hit-testing bounds."""

    action: UIAction
    label: str
    rect: pygame.Rect


def _validate_non_negative(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(
            f"{name} must be a real number, got {type(value).__name__}."
        )
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}.")
    return numeric


class HudOverlay:
    """Draws read-only telemetry and reports button clicks without mutating Simulation."""

    _PANEL_MARGIN = 14
    _PANEL_WIDTH = 248
    _PANEL_HEIGHT = 212
    _BAR_HEIGHT = 44
    _BUTTON_HEIGHT = 30
    _BUTTON_GAP = 8

    def __init__(self, theme: Theme = DEFAULT_THEME) -> None:
        """Initialize fonts and UI layout state."""
        if not isinstance(theme, Theme):
            raise TypeError(
                f"theme must be a Theme instance, got {type(theme).__name__}."
            )
        if not pygame.font.get_init():
            pygame.font.init()

        self._theme: Theme = theme
        self._title_font: pygame.font.Font = pygame.font.SysFont(
            "consolas,dejavusansmono,monospace", 15, bold=True
        )
        self._body_font: pygame.font.Font = pygame.font.SysFont(
            "consolas,dejavusansmono,monospace", 13
        )
        self._hint_font: pygame.font.Font = pygame.font.SysFont(
            "consolas,dejavusansmono,monospace", 11
        )
        self._panel_rect: pygame.Rect = pygame.Rect(
            self._PANEL_MARGIN,
            self._PANEL_MARGIN,
            self._PANEL_WIDTH,
            self._PANEL_HEIGHT,
        )
        self._bar_rect: pygame.Rect = pygame.Rect(0, 0, 0, self._BAR_HEIGHT)
        self._buttons: tuple[UIButton, ...] = ()

    @property
    def buttons(self) -> tuple[UIButton, ...]:
        """Return the current laid-out clickable buttons."""
        return self._buttons

    @property
    def panel_rect(self) -> pygame.Rect:
        """Return the telemetry HUD bounding rectangle."""
        return self._panel_rect.copy()

    @property
    def bar_rect(self) -> pygame.Rect:
        """Return the bottom control bar bounding rectangle."""
        return self._bar_rect.copy()

    def layout(
        self, viewport_width: int, viewport_height: int, *, paused: bool = False
    ) -> tuple[UIButton, ...]:
        """Compute HUD panel and button rectangles for ``viewport_width`` x ``viewport_height``."""
        if isinstance(viewport_width, bool) or not isinstance(
            viewport_width, int
        ):
            raise TypeError("viewport_width must be an integer.")
        if isinstance(viewport_height, bool) or not isinstance(
            viewport_height, int
        ):
            raise TypeError("viewport_height must be an integer.")
        if viewport_width < 1 or viewport_height < 1:
            raise ValueError("Viewport dimensions must be >= 1.")

        self._panel_rect = pygame.Rect(
            self._PANEL_MARGIN,
            self._PANEL_MARGIN,
            self._PANEL_WIDTH,
            self._PANEL_HEIGHT,
        )

        specs = [
            (UIAction.TOGGLE_PAUSE, "Play" if paused else "Pause", 76),
            (UIAction.STEP_ONCE, "Step", 64),
            (UIAction.RESET, "Reset", 68),
            (UIAction.SPEED_DOWN, "Speed -", 78),
            (UIAction.SPEED_UP, "Speed +", 78),
            (UIAction.FIT_WORLD, "Fit", 54),
        ]
        total_btn_w = sum(w for _, _, w in specs) + self._BUTTON_GAP * (
            len(specs) - 1
        )
        bar_w = total_btn_w + 20
        bar_x = max(self._PANEL_MARGIN, (viewport_width - bar_w) // 2)
        bar_y = max(
            self._PANEL_MARGIN,
            viewport_height - self._BAR_HEIGHT - self._PANEL_MARGIN,
        )
        self._bar_rect = pygame.Rect(bar_x, bar_y, bar_w, self._BAR_HEIGHT)

        cur_x = bar_x + 10
        btn_y = bar_y + (self._BAR_HEIGHT - self._BUTTON_HEIGHT) // 2
        built: list[UIButton] = []
        for action, label, width in specs:
            rect = pygame.Rect(cur_x, btn_y, width, self._BUTTON_HEIGHT)
            built.append(UIButton(action=action, label=label, rect=rect))
            cur_x += width + self._BUTTON_GAP

        self._buttons = tuple(built)
        return self._buttons

    def handle_click(self, pos: tuple[int, int]) -> UIAction | None:
        """Return the ``UIAction`` for the button containing ``pos``, or ``None``."""
        for button in self._buttons:
            if button.rect.collidepoint(pos):
                return button.action
        return None

    def contains_point(self, pos: tuple[int, int]) -> bool:
        """Return whether ``pos`` lies over the HUD panel or control bar."""
        return self._panel_rect.collidepoint(pos) or self._bar_rect.collidepoint(
            pos
        )

    def draw(
        self,
        surface: pygame.Surface,
        snapshot: RenderSnapshot,
        *,
        fps: float,
        speed_multiplier: float,
        mouse_pos: tuple[int, int] | None = None,
    ) -> None:
        """Draw telemetry HUD and interactive control bar onto ``surface``."""
        if not isinstance(surface, pygame.Surface):
            raise TypeError(
                "surface must be a pygame.Surface, "
                f"got {type(surface).__name__}."
            )
        if not isinstance(snapshot, RenderSnapshot):
            raise TypeError(
                "snapshot must be a RenderSnapshot, "
                f"got {type(snapshot).__name__}."
            )
        valid_fps = _validate_non_negative(fps, "fps")
        valid_speed = _validate_non_negative(speed_multiplier, "speed_multiplier")

        vw, vh = surface.get_size()
        self.layout(vw, vh, paused=snapshot.paused)

        self._draw_telemetry_panel(
            surface, snapshot, fps=valid_fps, speed_multiplier=valid_speed
        )
        self._draw_control_bar(surface, mouse_pos=mouse_pos)

    def _draw_telemetry_panel(
        self,
        surface: pygame.Surface,
        snapshot: RenderSnapshot,
        *,
        fps: float,
        speed_multiplier: float,
    ) -> None:
        panel = pygame.Surface(self._panel_rect.size, pygame.SRCALPHA)
        panel.fill((14, 20, 24, 205))
        pygame.draw.rect(
            panel,
            self._theme.world_border_color,
            panel.get_rect(),
            width=1,
            border_radius=8,
        )

        pop = snapshot.stats.population
        status_text = "PAUSED" if snapshot.paused else "RUNNING"
        status_color = (232, 178, 92) if snapshot.paused else (106, 222, 152)

        title_surf = self._title_font.render("EVOSPHERE", True, (226, 236, 232))
        status_surf = self._title_font.render(status_text, True, status_color)
        panel.blit(title_surf, (12, 10))
        panel.blit(
            status_surf,
            (self._panel_rect.width - status_surf.get_width() - 12, 10),
        )

        rows = [
            ("Population", f"{pop.size}"),
            ("Sim Time", f"{snapshot.stats.time:.1f}"),
            ("Births / Deaths", f"{pop.total_births} / {pop.total_deaths}"),
            ("Avg Energy", f"{pop.average_energy:.1f}"),
            ("Resources", f"{snapshot.stats.total_resources:.0f}"),
            ("Speed", f"{speed_multiplier:.2f}x"),
            ("FPS", f"{fps:.0f}"),
        ]

        y = 38
        for label, value in rows:
            lbl_surf = self._body_font.render(label, True, (158, 174, 170))
            val_surf = self._body_font.render(value, True, (232, 240, 236))
            panel.blit(lbl_surf, (12, y))
            panel.blit(
                val_surf,
                (self._panel_rect.width - val_surf.get_width() - 12, y),
            )
            y += 22

        hint_surf = self._hint_font.render(
            "Space Pause  N Step  R Reset  F Fit", True, (122, 138, 134)
        )
        panel.blit(hint_surf, (12, self._panel_rect.height - 20))
        surface.blit(panel, self._panel_rect.topleft)

    def _draw_control_bar(
        self,
        surface: pygame.Surface,
        *,
        mouse_pos: tuple[int, int] | None,
    ) -> None:
        bar = pygame.Surface(self._bar_rect.size, pygame.SRCALPHA)
        bar.fill((14, 20, 24, 205))
        pygame.draw.rect(
            bar,
            self._theme.world_border_color,
            bar.get_rect(),
            width=1,
            border_radius=8,
        )
        surface.blit(bar, self._bar_rect.topleft)

        for button in self._buttons:
            hovered = mouse_pos is not None and button.rect.collidepoint(
                mouse_pos
            )
            bg_color = (48, 72, 66) if hovered else (28, 40, 42)
            border_color = (
                (118, 178, 146) if hovered else self._theme.world_border_color
            )
            pygame.draw.rect(
                surface, bg_color, button.rect, border_radius=5
            )
            pygame.draw.rect(
                surface, border_color, button.rect, width=1, border_radius=5
            )
            text_surf = self._body_font.render(
                button.label, True, (230, 240, 236)
            )
            tx = button.rect.centerx - text_surf.get_width() // 2
            ty = button.rect.centery - text_surf.get_height() // 2
            surface.blit(text_surf, (tx, ty))
