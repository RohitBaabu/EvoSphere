"""Unit tests for the 2D Y-up Camera transformation math."""

from __future__ import annotations

import pytest

from src.visualization.camera import Camera


class TestCameraTransformations:
    """Tests for coordinate conversions, panning, zooming, and resizing."""

    def test_world_and_screen_conversion_and_y_axis_flip(self) -> None:
        cam = Camera(
            viewport_width=800,
            viewport_height=600,
            center_x=50.0,
            center_y=50.0,
            zoom=5.0,
        )

        # Center maps to viewport center
        assert cam.world_to_screen(50.0, 50.0) == pytest.approx((400.0, 300.0))
        assert cam.screen_to_world(400.0, 300.0) == pytest.approx((50.0, 50.0))

        # World +y maps to screen -y (upward in Y-up -> smaller screen Y)
        sx, sy = cam.world_to_screen(60.0, 70.0)
        assert sx == pytest.approx(450.0)
        assert sy == pytest.approx(200.0)
        assert cam.screen_to_world(sx, sy) == pytest.approx((60.0, 70.0))

        # World (0, 0) bottom-left maps below and left of center
        assert cam.world_to_screen(0.0, 0.0) == pytest.approx((150.0, 550.0))
        assert cam.scale_length(12.0) == pytest.approx(60.0)

    def test_pan_and_pan_by_pixels(self) -> None:
        cam = Camera(
            viewport_width=800,
            viewport_height=600,
            center_x=50.0,
            center_y=50.0,
            zoom=4.0,
        )

        cam.pan(10.0, -5.0)
        assert cam.center == pytest.approx((60.0, 45.0))

        # Dragging world right (+40 px) and down (+20 px) moves world point with cursor
        before_screen = cam.world_to_screen(60.0, 45.0)
        assert before_screen == pytest.approx((400.0, 300.0))
        cam.pan_by_pixels(40.0, 20.0)
        after_screen = cam.world_to_screen(60.0, 45.0)
        assert after_screen == pytest.approx((440.0, 320.0))

    def test_zoom_at_anchors_cursor_world_position_and_clamps_limits(
        self,
    ) -> None:
        cam = Camera(
            viewport_width=1000,
            viewport_height=800,
            center_x=50.0,
            center_y=50.0,
            zoom=10.0,
            min_zoom=2.0,
            max_zoom=40.0,
        )

        cursor = (250.0, 180.0)
        world_before = cam.screen_to_world(*cursor)

        cam.zoom_at(*cursor, 2.0)
        assert cam.zoom == pytest.approx(20.0)
        assert cam.screen_to_world(*cursor) == pytest.approx(world_before)

        # Clamped to max_zoom while still anchoring correctly
        cam.zoom_at(*cursor, 10.0)
        assert cam.zoom == pytest.approx(40.0)
        assert cam.screen_to_world(*cursor) == pytest.approx(world_before)

        # Clamped to min_zoom while still anchoring correctly
        cam.zoom_at(*cursor, 0.01)
        assert cam.zoom == pytest.approx(2.0)
        assert cam.screen_to_world(*cursor) == pytest.approx(world_before)

    def test_fit_world_and_resize(self) -> None:
        cam = Camera(viewport_width=1000, viewport_height=600)
        cam.fit_world(100.0, 100.0, padding=50.0)

        # Available height is 600 - 100 = 500 -> zoom = 5.0
        assert cam.zoom == pytest.approx(5.0)
        assert cam.center == pytest.approx((50.0, 50.0))

        cam.resize(1200, 900)
        assert cam.viewport_size == (1200, 900)
        assert cam.center == pytest.approx((50.0, 50.0))
        assert cam.zoom == pytest.approx(5.0)
        assert cam.world_to_screen(50.0, 50.0) == pytest.approx((600.0, 450.0))

    def test_validation_rejects_invalid_inputs(self) -> None:
        with pytest.raises(ValueError):
            Camera(viewport_width=0)
        with pytest.raises(TypeError):
            Camera(viewport_height=True)
        with pytest.raises(ValueError):
            Camera(min_zoom=10.0, max_zoom=5.0)
        with pytest.raises(ValueError):
            Camera(zoom=0.0)
        with pytest.raises(ValueError):
            Camera(center_x=float("nan"))

        cam = Camera()
        with pytest.raises(ValueError):
            cam.scale_length(-1.0)
        with pytest.raises(ValueError):
            cam.zoom_at(100.0, 100.0, 0.0)
        with pytest.raises(TypeError):
            cam.pan(True, 0.0)
        with pytest.raises(ValueError):
            cam.resize(800, 0)
        with pytest.raises(ValueError):
            cam.fit_world(0.0, 100.0)
        with pytest.raises(ValueError):
            cam.fit_world(100.0, 100.0, padding=-1.0)
