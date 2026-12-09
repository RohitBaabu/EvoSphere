"""Procedural 2D Pygame CE renderer consuming immutable RenderSnapshot objects."""

from __future__ import annotations

import math
from numbers import Real
import zlib

import numpy as np
from numpy.typing import NDArray
import pygame

from src.simulation.engine import OrganismRenderState, RenderSnapshot
from src.visualization.camera import Camera
from src.visualization.theme import DEFAULT_THEME, RGBColor, Theme


def _lerp_color(c1: RGBColor, c2: RGBColor, t: float) -> RGBColor:
    """Linearly interpolate between two RGB tuples for ``t`` in ``[0.0, 1.0]``."""
    clamped = max(0.0, min(1.0, t))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * clamped)),
        int(round(c1[1] + (c2[1] - c1[1]) * clamped)),
        int(round(c1[2] + (c2[2] - c1[2]) * clamped)),
    )


def _validate_non_negative(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(
            f"{name} must be a real number, got {type(value).__name__}."
        )
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}.")
    return numeric


class WorldRenderer:
    """Read-only procedural renderer for terrain, food particles, and creatures.

    Consumes immutable ``RenderSnapshot`` objects and maps coordinates via a
    ``Camera`` without ever mutating ``Simulation``, ``Population``,
    ``Organism``, or ``ResourceSystem``.
    """

    def __init__(
        self,
        theme: Theme = DEFAULT_THEME,
        *,
        resource_change_threshold: float = 0.1,
        max_capacity_hint: float | None = None,
    ) -> None:
        """Initialize the world renderer.

        Args:
            theme: Visual palette and creature sizing configuration.
            resource_change_threshold: Minimum max-cell delta (or one-tenth of
                total-grid delta) required to rebuild the cached terrain surface
                (>= 0).
            max_capacity_hint: Optional positive capacity reference used for
                consistent vegetation color normalization.
        """
        if not isinstance(theme, Theme):
            raise TypeError(
                f"theme must be a Theme instance, got {type(theme).__name__}."
            )
        threshold = _validate_non_negative(
            resource_change_threshold, "resource_change_threshold"
        )
        if max_capacity_hint is not None:
            cap_hint = _validate_non_negative(
                max_capacity_hint, "max_capacity_hint"
            )
            if cap_hint <= 0.0:
                raise ValueError(
                    "max_capacity_hint must be > 0 when provided."
                )
        else:
            cap_hint = None

        self._theme: Theme = theme
        self._resource_change_threshold: float = threshold
        self._max_capacity_hint: float | None = cap_hint

        # Cached terrain state
        self._cached_base_surface: pygame.Surface | None = None
        self._cached_resources: NDArray[np.float64] | None = None
        self._cached_capacity: NDArray[np.float64] | None = None
        self._terrain_noise: NDArray[np.float64] | None = None
        self._terrain_rebuild_count: int = 0

        # Deterministic cached particle field derived from capacity_grid
        self._particle_capacity: NDArray[np.float64] | None = None
        self._particle_world_dims: tuple[float, float] | None = None
        self._p_rows: NDArray[np.intp] = np.empty(0, dtype=np.intp)
        self._p_cols: NDArray[np.intp] = np.empty(0, dtype=np.intp)
        self._p_x: NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._p_y: NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._p_caps: NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._p_cap_norm: NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._p_thresholds: NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._p_sizes: NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._p_base_rgb: NDArray[np.float64] = np.empty(
            (0, 3), dtype=np.float64
        )
        self._particle_rebuild_count: int = 0

    @property
    def theme(self) -> Theme:
        """Return the active ``Theme``."""
        return self._theme

    @property
    def terrain_rebuild_count(self) -> int:
        """Return the total number of times the terrain surface was rebuilt."""
        return self._terrain_rebuild_count

    @property
    def particle_rebuild_count(self) -> int:
        """Return how many times the deterministic particle layout was built."""
        return self._particle_rebuild_count

    @property
    def particle_count(self) -> int:
        """Return the number of deterministic visual food particles."""
        return int(self._p_x.size)

    def clear_cache(self) -> None:
        """Invalidate cached terrain surfaces and particle layout."""
        self._cached_base_surface = None
        self._cached_resources = None
        self._cached_capacity = None
        self._particle_capacity = None
        self._particle_world_dims = None

    def render(
        self,
        surface: pygame.Surface,
        snapshot: RenderSnapshot,
        camera: Camera,
    ) -> None:
        """Render the complete ecosystem frame onto ``surface``."""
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
        if not isinstance(camera, Camera):
            raise TypeError(
                f"camera must be a Camera, got {type(camera).__name__}."
            )

        surface.fill(self._theme.background_color)
        self._render_terrain(surface, snapshot, camera)
        self._render_particles(surface, snapshot, camera)
        self._render_world_border(surface, snapshot.world_dimensions, camera)
        self._render_organisms(surface, snapshot.organisms, camera)

    def _ensure_terrain_noise(
        self, rows: int, cols: int
    ) -> NDArray[np.float64]:
        if (
            self._terrain_noise is not None
            and self._terrain_noise.shape == (rows, cols)
        ):
            return self._terrain_noise

        seed = ((rows * 100003) ^ (cols * 19997)) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)
        fine = rng.uniform(-1.0, 1.0, size=(rows, cols))
        coarse_raw = rng.uniform(-1.0, 1.0, size=(rows, cols))

        # 3x3 smoothed noise for subtle organic terrain blotches
        padded = np.pad(coarse_raw, 1, mode="edge")
        coarse = (
            padded[:-2, :-2]
            + padded[:-2, 1:-1]
            + padded[:-2, 2:]
            + padded[1:-1, :-2]
            + padded[1:-1, 1:-1]
            + padded[1:-1, 2:]
            + padded[2:, :-2]
            + padded[2:, 1:-1]
            + padded[2:, 2:]
        ) / 9.0

        noise = 0.35 * fine + 0.65 * coarse
        max_abs = max(float(np.max(np.abs(noise))), 1e-6)
        self._terrain_noise = noise / max_abs
        return self._terrain_noise

    def _ensure_terrain_surface(
        self, snapshot: RenderSnapshot
    ) -> pygame.Surface:
        res = snapshot.resource_grid
        cap = snapshot.capacity_grid

        needs_rebuild = (
            self._cached_base_surface is None
            or self._cached_resources is None
            or self._cached_capacity is None
            or self._cached_resources.shape != res.shape
            or self._cached_capacity.shape != cap.shape
            or not np.array_equal(cap, self._cached_capacity)
        )
        if not needs_rebuild and self._cached_resources is not None:
            if self._resource_change_threshold == 0.0:
                needs_rebuild = not np.array_equal(res, self._cached_resources)
            else:
                diff = np.abs(res - self._cached_resources)
                max_diff = float(np.max(diff))
                total_diff = float(np.sum(diff))
                needs_rebuild = (
                    max_diff > self._resource_change_threshold
                    or total_diff > self._resource_change_threshold * 10.0
                )

        if needs_rebuild:
            self._cached_base_surface = self._build_terrain_surface(res, cap)
            self._cached_resources = res
            self._cached_capacity = cap
            self._terrain_rebuild_count += 1

        assert self._cached_base_surface is not None
        return self._cached_base_surface

    def _build_terrain_surface(
        self,
        resource_grid: NDArray[np.float64],
        capacity_grid: NDArray[np.float64],
    ) -> pygame.Surface:
        """Build a ``(cols, rows)`` RGB Pygame surface via vectorized NumPy."""
        if resource_grid.size == 0 or capacity_grid.size == 0:
            return pygame.Surface((1, 1))

        rows, cols = resource_grid.shape
        noise = self._ensure_terrain_noise(rows, cols)

        ref_max = (
            self._max_capacity_hint
            if self._max_capacity_hint is not None
            else max(float(capacity_grid.max()), float(resource_grid.max()), 1.0)
        )

        cap_norm = np.clip(capacity_grid / ref_max, 0.0, 1.0)
        res_norm = np.clip(resource_grid / ref_max, 0.0, 1.0)
        # Organic edge variation keeps patches natural without hiding zero depletion
        organic_mod = 1.0 + 0.14 * noise
        res_vis = np.clip(np.sqrt(res_norm) * organic_mod, 0.0, 1.0)

        base_rgb = np.array(self._theme.world_base_color, dtype=np.float64)
        cap_rgb = np.array(self._theme.capacity_tint_color, dtype=np.float64)
        low_rgb = np.array(self._theme.resource_low_color, dtype=np.float64)
        mid_rgb = np.array(self._theme.resource_mid_color, dtype=np.float64)
        high_rgb = np.array(self._theme.resource_high_color, dtype=np.float64)

        # Subtle natural variation on barren earth + faint capacity bed tint
        soil_rgb = base_rgb + noise[..., None] * 2.5
        cap_blend = np.clip(cap_norm * (0.65 + 0.1 * noise), 0.0, 0.72)[..., None]
        rgb = soil_rgb * (1.0 - cap_blend) + cap_rgb * cap_blend

        # Two-segment gradient for active vegetation density
        low_t = np.clip(res_vis * 2.0, 0.0, 1.0)[..., None]
        high_t = np.clip((res_vis - 0.5) * 2.0, 0.0, 1.0)[..., None]
        veg_low_mid = low_rgb * (1.0 - low_t) + mid_rgb * low_t
        veg_rgb = np.where(
            res_vis[..., None] <= 0.5,
            veg_low_mid,
            mid_rgb * (1.0 - high_t) + high_rgb * high_t,
        )

        veg_alpha = np.clip(res_vis * 0.88, 0.0, 0.88)[..., None]
        rgb = rgb * (1.0 - veg_alpha) + veg_rgb * veg_alpha

        # Flip row axis so Y-up row=0 sits at the bottom of Pygame's Y-down surface,
        # then transpose (rows, cols, 3) -> (cols, rows, 3) for surfarray.make_surface.
        rgb_u8 = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        surf_array = np.ascontiguousarray(rgb_u8[::-1, :, :].transpose(1, 0, 2))
        return pygame.surfarray.make_surface(surf_array)

    def _ensure_particles(self, snapshot: RenderSnapshot) -> None:
        cap = snapshot.capacity_grid
        dims = snapshot.world_dimensions
        if (
            self._particle_capacity is not None
            and self._particle_world_dims == dims
            and self._particle_capacity.shape == cap.shape
            and np.array_equal(cap, self._particle_capacity)
        ):
            return

        self._build_particle_field(cap, dims)
        self._particle_capacity = cap
        self._particle_world_dims = dims
        self._particle_rebuild_count += 1

    def _build_particle_field(
        self,
        capacity_grid: NDArray[np.float64],
        world_dimensions: tuple[float, float],
    ) -> None:
        """Deterministically place vegetation/food particles from capacity_grid."""
        rows, cols = capacity_grid.shape
        world_w, world_h = world_dimensions
        if rows == 0 or cols == 0 or capacity_grid.size == 0:
            self._p_rows = np.empty(0, dtype=np.intp)
            self._p_cols = np.empty(0, dtype=np.intp)
            self._p_x = np.empty(0, dtype=np.float64)
            self._p_y = np.empty(0, dtype=np.float64)
            self._p_caps = np.empty(0, dtype=np.float64)
            self._p_cap_norm = np.empty(0, dtype=np.float64)
            self._p_thresholds = np.empty(0, dtype=np.float64)
            self._p_sizes = np.empty(0, dtype=np.float64)
            self._p_base_rgb = np.empty((0, 3), dtype=np.float64)
            return

        ref_max = (
            self._max_capacity_hint
            if self._max_capacity_hint is not None
            else max(float(capacity_grid.max()), 1.0)
        )
        cap_norm = np.clip(capacity_grid / ref_max, 0.0, 1.0)

        cap_crc = zlib.crc32(
            np.ascontiguousarray(capacity_grid, dtype=np.float64).tobytes()
        )
        ss = np.random.SeedSequence(
            [
                cap_crc,
                rows,
                cols,
                int(round(world_w * 100.0)),
                int(round(world_h * 100.0)),
            ]
        )
        rng = np.random.default_rng(ss)

        # Select candidate cells and assign organic cluster counts
        rich_mask = cap_norm >= 0.03
        sparse_mask = (cap_norm >= 0.005) & (~rich_mask)

        counts = np.zeros((rows, cols), dtype=np.int32)
        u_rich = rng.random(size=(rows, cols))
        u_rich_2 = rng.random(size=(rows, cols))
        counts[rich_mask] = (
            1
            + (u_rich[rich_mask] < cap_norm[rich_mask]).astype(np.int32)
            + (u_rich_2[rich_mask] < 0.6 * cap_norm[rich_mask]).astype(np.int32)
        )
        u_sparse = rng.random(size=(rows, cols))
        counts[sparse_mask] = (u_sparse[sparse_mask] < 0.12).astype(np.int32)

        r_nz, c_nz = np.nonzero(counts)
        if r_nz.size == 0:
            self._p_rows = np.empty(0, dtype=np.intp)
            self._p_cols = np.empty(0, dtype=np.intp)
            self._p_x = np.empty(0, dtype=np.float64)
            self._p_y = np.empty(0, dtype=np.float64)
            self._p_caps = np.empty(0, dtype=np.float64)
            self._p_cap_norm = np.empty(0, dtype=np.float64)
            self._p_thresholds = np.empty(0, dtype=np.float64)
            self._p_sizes = np.empty(0, dtype=np.float64)
            self._p_base_rgb = np.empty((0, 3), dtype=np.float64)
            return

        rep = counts[r_nz, c_nz]
        p_rows = np.repeat(r_nz, rep)
        p_cols = np.repeat(c_nz, rep)
        total = p_rows.size

        cell_w = world_w / cols
        cell_h = world_h / rows
        self._p_rows = p_rows
        self._p_cols = p_cols
        self._p_x = (p_cols + rng.uniform(0.08, 0.92, size=total)) * cell_w
        self._p_y = (p_rows + rng.uniform(0.08, 0.92, size=total)) * cell_h
        self._p_caps = np.maximum(capacity_grid[p_rows, p_cols], 1e-12)
        self._p_cap_norm = cap_norm[p_rows, p_cols]
        self._p_thresholds = rng.uniform(0.04, 0.86, size=total)

        cell_scale = min(cell_w, cell_h)
        self._p_sizes = (
            rng.uniform(0.11, 0.28, size=total)
            * cell_scale
            * (0.65 + 0.45 * self._p_cap_norm)
        )

        # Precompute botanical hue variation per particle
        hue_t = rng.uniform(0.0, 1.0, size=total)
        p_low = np.array(self._theme.particle_low_color, dtype=np.float64)
        p_mid = np.array(self._theme.particle_mid_color, dtype=np.float64)
        p_high = np.array(self._theme.particle_high_color, dtype=np.float64)
        low_part = p_low + (p_mid - p_low) * np.clip(hue_t * 2.0, 0.0, 1.0)[
            ..., None
        ]
        high_part = p_mid + (p_high - p_mid) * np.clip(
            (hue_t - 0.5) * 2.0, 0.0, 1.0
        )[..., None]
        self._p_base_rgb = np.where(
            hue_t[..., None] <= 0.5, low_part, high_part
        )

    def _render_terrain(
        self,
        surface: pygame.Surface,
        snapshot: RenderSnapshot,
        camera: Camera,
    ) -> None:
        base_surface = self._ensure_terrain_surface(snapshot)
        world_w, world_h = snapshot.world_dimensions
        rows, cols = snapshot.resource_grid.shape
        if rows == 0 or cols == 0:
            return

        vw, vh = surface.get_size()
        vx_left, vy_top = camera.screen_to_world(0.0, 0.0)
        vx_right, vy_bottom = camera.screen_to_world(float(vw), float(vh))

        wx0 = max(0.0, vx_left)
        wx1 = min(world_w, vx_right)
        wy0 = max(0.0, vy_bottom)
        wy1 = min(world_h, vy_top)
        if wx1 <= wx0 or wy1 <= wy0:
            return

        cell_w = world_w / cols
        cell_h = world_h / rows

        c0 = max(0, min(cols - 1, math.floor(wx0 / cell_w)))
        c1 = max(c0 + 1, min(cols, math.ceil(wx1 / cell_w)))
        r0 = max(0, min(rows - 1, math.floor(wy0 / cell_h)))
        r1 = max(r0 + 1, min(rows, math.ceil(wy1 / cell_h)))

        # Convert Y-up row range [r0, r1) to Pygame Y-down surface range [sy0, sy1)
        sy0 = rows - r1
        sy1 = rows - r0

        slice_wx0 = c0 * cell_w
        slice_wx1 = c1 * cell_w
        slice_wy0 = r0 * cell_h
        slice_wy1 = r1 * cell_h

        px_left, py_top = camera.world_to_screen(slice_wx0, slice_wy1)
        px_right, py_bottom = camera.world_to_screen(slice_wx1, slice_wy0)

        dest_x = math.floor(px_left)
        dest_y = math.floor(py_top)
        dest_w = max(1, math.ceil(px_right) - dest_x)
        dest_h = max(1, math.ceil(py_bottom) - dest_y)

        sub_rect = pygame.Rect(c0, sy0, c1 - c0, sy1 - sy0)
        sub_surface = base_surface.subsurface(sub_rect)
        scaled = pygame.transform.smoothscale(sub_surface, (dest_w, dest_h))
        surface.blit(scaled, (dest_x, dest_y))

    def _render_particles(
        self,
        surface: pygame.Surface,
        snapshot: RenderSnapshot,
        camera: Camera,
    ) -> None:
        """Render deterministic vegetation/food particles driven by resource_grid."""
        self._ensure_particles(snapshot)
        if self._p_x.size == 0:
            return

        res = snapshot.resource_grid
        if res.shape != snapshot.capacity_grid.shape or res.size == 0:
            return

        res_vals = res[self._p_rows, self._p_cols]
        fill_ratios = res_vals / self._p_caps
        active = fill_ratios > self._p_thresholds
        if not np.any(active):
            return

        vw, vh = surface.get_size()
        zoom = camera.zoom
        cx, cy = camera.center

        sx_active = vw * 0.5 + (self._p_x[active] - cx) * zoom
        sy_active = vh * 0.5 - (self._p_y[active] - cy) * zoom

        margin = max(4.0, zoom * 0.6)
        in_view = (
            (sx_active >= -margin)
            & (sx_active <= vw + margin)
            & (sy_active >= -margin)
            & (sy_active <= vh + margin)
        )
        if not np.any(in_view):
            return

        sx_vis = sx_active[in_view]
        sy_vis = sy_active[in_view]

        thresh_active = self._p_thresholds[active][in_view]
        fill_vis = np.clip(fill_ratios[active][in_view], 0.0, 1.0)
        vis_strength = np.clip(
            (fill_vis - thresh_active) / np.maximum(1.0 - thresh_active, 1e-6),
            0.0,
            1.0,
        )
        cap_vis = self._p_cap_norm[active][in_view]
        radii = np.maximum(
            1.0,
            self._p_sizes[active][in_view] * zoom * (0.45 + 0.55 * vis_strength),
        )

        # Modulate particle brightness from underlying soil/vegetation tone
        bg_rgb = np.array(self._theme.resource_low_color, dtype=np.float64)
        glow_rgb = np.array(self._theme.particle_glow_color, dtype=np.float64)
        base_rgb = self._p_base_rgb[active][in_view]

        brightness = (0.32 + 0.68 * vis_strength) * (0.45 + 0.55 * cap_vis)
        brightness = np.clip(brightness, 0.18, 1.0)[..., None]
        core_colors = np.clip(
            np.rint(bg_rgb * (1.0 - brightness) + base_rgb * brightness), 0, 255
        ).astype(np.uint8)
        halo_colors = np.clip(
            np.rint(bg_rgb * 0.55 + glow_rgb * (0.45 * brightness)), 0, 255
        ).astype(np.uint8)

        sx_list = np.rint(sx_vis).astype(np.int32).tolist()
        sy_list = np.rint(sy_vis).astype(np.int32).tolist()
        r_list = np.rint(radii).astype(np.int32).tolist()
        c_list = [tuple(rgb) for rgb in core_colors.tolist()]
        h_list = [tuple(rgb) for rgb in halo_colors.tolist()]

        for px, py, pr, core_c, halo_c in zip(
            sx_list, sy_list, r_list, c_list, h_list, strict=True
        ):
            if pr >= 2:
                pygame.draw.circle(surface, halo_c, (px, py), pr + 1)
            pygame.draw.circle(surface, core_c, (px, py), max(1, pr))

    def _render_world_border(
        self,
        surface: pygame.Surface,
        world_dimensions: tuple[float, float],
        camera: Camera,
    ) -> None:
        world_w, world_h = world_dimensions
        left, top = camera.world_to_screen(0.0, world_h)
        right, bottom = camera.world_to_screen(world_w, 0.0)

        vw, vh = surface.get_size()
        if right < 0 or left > vw or bottom < 0 or top > vh:
            return

        rect = pygame.Rect(
            round(left),
            round(top),
            max(1, round(right - left)),
            max(1, round(bottom - top)),
        )
        pygame.draw.rect(surface, self._theme.world_border_color, rect, width=2)

    def _render_organisms(
        self,
        surface: pygame.Surface,
        organisms: tuple[OrganismRenderState, ...],
        camera: Camera,
    ) -> None:
        vw, vh = surface.get_size()
        for org in organisms:
            sx, sy = camera.world_to_screen(org.x, org.y)
            e_ratio = (
                max(0.0, min(1.0, org.energy / org.max_energy))
                if org.max_energy > 0.0
                else 0.0
            )
            scale = (
                self._theme.creature_min_scale
                + (
                    self._theme.creature_max_scale
                    - self._theme.creature_min_scale
                )
                * (0.3 + 0.7 * e_ratio)
            )
            body_r = max(
                3.0, camera.scale_length(self._theme.creature_base_radius) * scale
            )

            margin = body_r * 2.0
            if (
                sx < -margin
                or sx > vw + margin
                or sy < -margin
                or sy > vh + margin
            ):
                continue

            body_color = self._energy_color(e_ratio)
            self._draw_creature(surface, org, sx, sy, body_r, body_color)

    def _energy_color(self, ratio: float) -> RGBColor:
        if ratio <= 0.5:
            return _lerp_color(
                self._theme.creature_low_energy,
                self._theme.creature_mid_energy,
                ratio * 2.0,
            )
        return _lerp_color(
            self._theme.creature_mid_energy,
            self._theme.creature_high_energy,
            (ratio - 0.5) * 2.0,
        )

    def _draw_creature(
        self,
        surface: pygame.Surface,
        org: OrganismRenderState,
        sx: float,
        sy: float,
        body_r: float,
        body_color: RGBColor,
    ) -> None:
        # Screen-space forward unit vector (world +y maps to screen -y)
        fx = math.cos(org.heading)
        fy = -math.sin(org.heading)
        # Right-hand perpendicular unit vector
        rx = -fy
        ry = fx

        # Subtle procedural tail wag based on read-only age, speed, and ID
        wag_amp = 0.08 + 0.24 * min(1.0, org.speed / 3.0)
        wag = wag_amp * math.sin(org.age * 8.0 + org.id * 1.7)

        def pt(forward: float, side: float) -> tuple[float, float]:
            return (
                sx + (forward * fx + side * rx) * body_r,
                sy + (forward * fy + side * ry) * body_r,
            )

        # Teardrop / organic microorganism silhouette with broad head and tapered tail
        body_points = [
            pt(1.05, 0.0),          # Nose tip
            pt(0.75, 0.52),         # Right forehead
            pt(0.20, 0.72),         # Right shoulder
            pt(-0.45, 0.42 + 0.25 * wag),   # Right flank
            pt(-1.45, wag),         # Tapered tail tip
            pt(-0.45, -0.42 + 0.25 * wag),  # Left flank
            pt(0.20, -0.72),        # Left shoulder
            pt(0.75, -0.52),        # Left forehead
        ]

        pygame.draw.polygon(surface, body_color, body_points)
        if body_r >= 5.0:
            pygame.draw.polygon(
                surface, self._theme.creature_outline_color, body_points, width=1
            )

        # Forward-facing eyes
        if body_r >= 4.0:
            eye_r = max(1.2, 0.21 * body_r)
            pupil_r = max(1.0, 0.11 * body_r)
            for side_sign in (-1.0, 1.0):
                ex, ey = pt(0.42, side_sign * 0.34)
                px = ex + 0.06 * body_r * fx
                py = ey + 0.06 * body_r * fy
                pygame.draw.circle(
                    surface,
                    self._theme.creature_eye_sclera,
                    (round(ex), round(ey)),
                    max(1, round(eye_r)),
                )
                pygame.draw.circle(
                    surface,
                    self._theme.creature_eye_pupil,
                    (round(px), round(py)),
                    max(1, round(pupil_r)),
                )
