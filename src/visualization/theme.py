"""Color palettes and visual styling constants for EvoSphere."""

from __future__ import annotations

from dataclasses import dataclass

type RGBColor = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class Theme:
    """Immutable color and sizing theme for the scientific ecosystem renderer."""

    # Terrain & world
    background_color: RGBColor = (11, 15, 19)
    world_base_color: RGBColor = (19, 25, 29)
    world_border_color: RGBColor = (64, 88, 82)
    capacity_tint_color: RGBColor = (32, 48, 39)

    # Vegetation / resource gradient stops
    resource_low_color: RGBColor = (29, 64, 44)
    resource_mid_color: RGBColor = (46, 134, 76)
    resource_high_color: RGBColor = (116, 218, 128)

    # Creature energy gradient & facial details
    creature_low_energy: RGBColor = (198, 96, 76)
    creature_mid_energy: RGBColor = (74, 194, 184)
    creature_high_energy: RGBColor = (168, 246, 168)
    creature_outline_color: RGBColor = (14, 22, 26)
    creature_eye_sclera: RGBColor = (238, 246, 242)
    creature_eye_pupil: RGBColor = (12, 18, 22)

    # Creature sizing in world units
    creature_base_radius: float = 0.8
    creature_min_scale: float = 0.75
    creature_max_scale: float = 1.35


DEFAULT_THEME = Theme()
