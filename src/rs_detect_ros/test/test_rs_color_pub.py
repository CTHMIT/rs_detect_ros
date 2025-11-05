#!/usr/bin/env python3
"""Tests for RealSense camera publisher."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest


@pytest.fixture
def mock_realsense():
    """Mock pyrealsense2 module."""
    with patch("pyrealsense2.pipeline") as mock_pipe:
        mock_frame = MagicMock()
        mock_frame.get_data.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        mock_frameset = MagicMock()
        mock_frameset.get_color_frame.return_value = mock_frame

        mock_pipe_instance = MagicMock()
        mock_pipe_instance.wait_for_frames.return_value = mock_frameset
        mock_pipe.return_value = mock_pipe_instance

        yield mock_pipe_instance


class TestRSColorPublisher:
    """Test RealSense publisher node."""

    def test_initialization(self, rclpy_context, mock_realsense):
        """Test node initializes correctly."""
        from rs_detect_ros.nodes.rs_color_pub import RSColorPublisher

        node = RSColorPublisher()

        assert node.get_name() == "rs_color_publisher"
        assert node.width == 640

        node.destroy_node()

    def test_camera_setup(self, rclpy_context, mock_realsense):
        """Test camera setup."""
        from rs_detect_ros.nodes.rs_color_pub import RSColorPublisher

        node = RSColorPublisher()

        assert node.pipeline_started
        mock_realsense.start.assert_called_once()

        node.destroy_node()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
