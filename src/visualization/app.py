"""Interactive Pygame CE application loop for EvoSphere."""

from __future__ import annotations

import math
from numbers import Real

import pygame

from src.simulation.engine import RenderSnapshot, Simulation
from src.visualization.camera import Camera
from src.visualization.renderer import WorldRenderer
from src.visualization.theme import DEFAULT_THEME, Theme
from src.visualization.ui import HudOverlay, UIAction


def _validate_positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(
            f"{name} must be a real number, got {type(value).__name__}."
        )
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}.")
    return numeric


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__}."
        )
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}.")
    return value


class SimulationApp:
    """Coordinates Pygame CE windowing, input, fixed-timestep updates, and HUD."""

    DEFAULT_WIDTH: int = 1280
    DEFAULT_HEIGHT: int = 800
    DEFAULT_TARGET_FPS: int = 60
    DEFAULT_SPEED_PRESETS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)

    def __init__(
        self,
        simulation: Simulation,
        *,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        target_fps: int = DEFAULT_TARGET_FPS,
        max_frame_dt: float = 0.1,
        max_catchup_steps: int = 8,
        world_padding: float = 48.0,
        theme: Theme = DEFAULT_THEME,
        title: str = "EvoSphere — Artificial Life Simulation",
    ) -> None:
        """Initialize the interactive application without opening a display window yet."""
        if not isinstance(simulation, Simulation):
            raise TypeError(
                "simulation must be a Simulation instance, "
                f"got {type(simulation).__name__}."
            )
        vw = _validate_positive_int(width, "width")
        vh = _validate_positive_int(height, "height")
        fps = _validate_positive_int(target_fps, "target_fps")
        frame_cap = _validate_positive(max_frame_dt, "max_frame_dt")
        catchup_cap = _validate_positive_int(
            max_catchup_steps, "max_catchup_steps"
        )

        self._sim: Simulation = simulation
        self._target_fps: int = fps
        self._max_frame_dt: float = frame_cap
        self._max_catchup_steps: int = catchup_cap
        self._world_padding: float = world_padding
        self._title: str = title

        self._camera: Camera = Camera(vw, vh)
        self._camera.fit_world(
            *self._sim.world.dimensions, padding=self._world_padding
        )
        self._renderer: WorldRenderer = WorldRenderer(
            theme=theme,
            max_capacity_hint=self._sim.resources.max_capacity,
        )
        self._hud: HudOverlay = HudOverlay(theme=theme)
        self._hud.layout(vw, vh, paused=self._sim.paused)

        self._speed_index: int = self.DEFAULT_SPEED_PRESETS.index(1.0)
        self._accumulator: float = 0.0
        self._running: bool = False
        self._dragging: bool = False
        self._last_drag_pos: tuple[int, int] = (0, 0)
        self._user_adjusted_camera: bool = False

    @property
    def simulation(self) -> Simulation:
        """Return the coordinated ``Simulation`` instance."""
        return self._sim

    @property
    def camera(self) -> Camera:
        """Return the ``Camera`` used for world-to-screen mapping."""
        return self._camera

    @property
    def renderer(self) -> WorldRenderer:
        """Return the ``WorldRenderer``."""
        return self._renderer

    @property
    def hud(self) -> HudOverlay:
        """Return the ``HudOverlay``."""
        return self._hud

    @property
    def speed_multiplier(self) -> float:
        """Return the active simulation speed multiplier."""
        return self.DEFAULT_SPEED_PRESETS[self._speed_index]

    @property
    def accumulator(self) -> float:
        """Return the current fixed-timestep accumulator value in sim time units."""
        return self._accumulator

    @property
    def running(self) -> bool:
        """Return whether the application loop is active."""
        return self._running

    def stop(self) -> None:
        """Signal the application loop to exit cleanly."""
        self._running = False

    def toggle_pause(self) -> None:
        """Pause or resume the simulation without leaving residual time backlog."""
        if self._sim.paused:
            self._sim.resume()
        else:
            self._sim.pause()
            self._accumulator = 0.0

    def step_once(self) -> None:
        """Advance exactly one simulation tick and remain paused."""
        self._sim.step_once()
        self._accumulator = 0.0

    def reset_simulation(self) -> None:
        """Reset simulation state, accumulator, visual caches, and camera fit."""
        self._sim.reset()
        self._accumulator = 0.0
        self._renderer.clear_cache()
        self.fit_world()

    def increase_speed(self) -> float:
        """Step up to the next simulation speed preset."""
        if self._speed_index < len(self.DEFAULT_SPEED_PRESETS) - 1:
            self._speed_index += 1
        return self.speed_multiplier

    def decrease_speed(self) -> float:
        """Step down to the previous simulation speed preset."""
        if self._speed_index > 0:
            self._speed_index -= 1
        return self.speed_multiplier

    def fit_world(self) -> None:
        """Fit the entire simulation world cleanly inside the current viewport."""
        self._camera.fit_world(
            *self._sim.world.dimensions, padding=self._world_padding
        )
        self._user_adjusted_camera = False

    def resize(self, width: int, height: int) -> None:
        """Handle viewport resizing cleanly and keep the world fitted if untouched."""
        w = _validate_positive_int(width, "width")
        h = _validate_positive_int(height, "height")
        self._camera.resize(w, h)
        if not self._user_adjusted_camera:
            self._camera.fit_world(
                *self._sim.world.dimensions, padding=self._world_padding
            )
        self._hud.layout(w, h, paused=self._sim.paused)

    def update_simulation(self, frame_dt: float) -> int:
        """Advance fixed-timestep accumulator and execute bounded simulation ticks.

        Args:
            frame_dt: Elapsed wall-clock frame time in seconds (>= 0).

        Returns:
            Number of simulation ticks executed in this frame.
        """
        if isinstance(frame_dt, bool) or not isinstance(frame_dt, Real):
            raise TypeError(
                "frame_dt must be a real number, "
                f"got {type(frame_dt).__name__}."
            )
        elapsed = float(frame_dt)
        if not math.isfinite(elapsed) or elapsed < 0.0:
            raise ValueError(
                f"frame_dt must be finite and >= 0, got {frame_dt!r}."
            )

        if self._sim.paused:
            self._accumulator = 0.0
            return 0

        clamped_dt = min(elapsed, self._max_frame_dt)
        self._accumulator += clamped_dt * self.speed_multiplier

        steps_run = 0
        step_dt = self._sim.dt
        while (
            self._accumulator >= step_dt
            and steps_run < self._max_catchup_steps
        ):
            self._sim.step()
            self._accumulator -= step_dt
            steps_run += 1

        # Cap remaining backlog after lag spikes to avoid spiral-of-death freezes
        if (
            steps_run == self._max_catchup_steps
            and self._accumulator >= step_dt
        ):
            self._accumulator = step_dt * 0.5

        return steps_run

    def handle_event(
        self,
        event: pygame.event.Event,
        *,
        mouse_pos: tuple[int, int] | None = None,
    ) -> None:
        """Process a single Pygame input or window event."""
        if event.type == pygame.QUIT:
            self._running = False
            return

        if event.type == pygame.VIDEORESIZE:
            new_w = max(1, int(event.w))
            new_h = max(1, int(event.h))
            if (new_w, new_h) != self._camera.viewport_size:
                self.resize(new_w, new_h)
            return

        if hasattr(pygame, "WINDOWRESIZED") and event.type == pygame.WINDOWRESIZED:
            new_w = max(1, int(event.x))
            new_h = max(1, int(event.y))
            if (new_w, new_h) != self._camera.viewport_size:
                self.resize(new_w, new_h)
            return

        if event.type == pygame.KEYDOWN:
            self._handle_keydown(event.key)
            return

        if event.type == pygame.MOUSEWHEEL:
            if event.y == 0:
                return
            if mouse_pos is not None:
                mx, my = mouse_pos
            elif pygame.display.get_init():
                mx, my = pygame.mouse.get_pos()
            else:
                vw, vh = self._camera.viewport_size
                mx, my = (vw // 2, vh // 2)
            self._camera.zoom_at(mx, my, 1.15 ** event.y)
            self._user_adjusted_camera = True
            return

        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                action = self._hud.handle_click(event.pos)
                if action is not None:
                    self._dispatch_ui_action(action)
                elif not self._hud.contains_point(event.pos):
                    self._dragging = True
                    self._last_drag_pos = event.pos
            elif event.button == 2:
                self._dragging = True
                self._last_drag_pos = event.pos
            return

        if event.type == pygame.MOUSEBUTTONUP:
            if event.button in (1, 2):
                self._dragging = False
            return

        if event.type == pygame.MOUSEMOTION and self._dragging:
            dx = event.pos[0] - self._last_drag_pos[0]
            dy = event.pos[1] - self._last_drag_pos[1]
            if dx != 0 or dy != 0:
                self._camera.pan_by_pixels(dx, dy)
                self._last_drag_pos = event.pos
                self._user_adjusted_camera = True

    def render_frame(
        self,
        surface: pygame.Surface,
        *,
        fps: float = 0.0,
        mouse_pos: tuple[int, int] | None = None,
    ) -> RenderSnapshot:
        """Fetch one ``RenderSnapshot`` and draw the world and HUD onto ``surface``."""
        snapshot = self._sim.get_render_snapshot()
        self._renderer.render(surface, snapshot, self._camera)
        self._hud.draw(
            surface,
            snapshot,
            fps=fps,
            speed_multiplier=self.speed_multiplier,
            mouse_pos=mouse_pos,
        )
        return snapshot

    def run(self) -> None:
        """Open the resizable Pygame CE window and run the main event loop."""
        pygame.init()
        try:
            screen = pygame.display.set_mode(
                self._camera.viewport_size, pygame.RESIZABLE
            )
            pygame.display.set_caption(self._title)
            clock = pygame.time.Clock()
            self._running = True

            while self._running:
                frame_dt = clock.tick(self._target_fps) / 1000.0
                for event in pygame.event.get():
                    self.handle_event(event)
                if not self._running:
                    break

                self.update_simulation(frame_dt)
                current_screen = pygame.display.get_surface()
                if current_screen is None:
                    current_screen = screen
                self.render_frame(
                    current_screen,
                    fps=clock.get_fps(),
                    mouse_pos=pygame.mouse.get_pos(),
                )
                pygame.display.flip()
        finally:
            self._running = False
            pygame.quit()

    def _handle_keydown(self, key: int) -> None:
        if key == pygame.K_SPACE:
            self.toggle_pause()
        elif key == pygame.K_n:
            self.step_once()
        elif key == pygame.K_r:
            self.reset_simulation()
        elif key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self.increase_speed()
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.decrease_speed()
        elif key == pygame.K_f:
            self.fit_world()
        elif key == pygame.K_ESCAPE:
            self.stop()

    def _dispatch_ui_action(self, action: UIAction) -> None:
        if action == UIAction.TOGGLE_PAUSE:
            self.toggle_pause()
        elif action == UIAction.STEP_ONCE:
            self.step_once()
        elif action == UIAction.RESET:
            self.reset_simulation()
        elif action == UIAction.SPEED_DOWN:
            self.decrease_speed()
        elif action == UIAction.SPEED_UP:
            self.increase_speed()
        elif action == UIAction.FIT_WORLD:
            self.fit_world()
