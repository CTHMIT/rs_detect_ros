#!/usr/bin/env python3
"""Tests for RealSense camera publisher."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import rclpy


@pytest.fixture
def mock_realsense():
    """Mock pyrealsense2 module."""
    with patch("pyrealsense2.pipeline") as mock_pipe, patch("pyrealsense2.config") as mock_cfg:

        # Mock frame data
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

    def test_initialization(self, mock_realsense):
        """Test node initializes correctly."""
        rclpy.init()

        from rs_detect_ros.rs_color_pub import RSColorPublisher

        node = RSColorPublisher()

        assert node.get_name() == "rs_color_publisher"
        assert node.width == 640
        assert node.height == 480

        node.destroy_node()
        rclpy.shutdown()

    def test_camera_setup(self, mock_realsense):
        """Test camera setup."""
        rclpy.init()

        from rs_detect_ros.rs_color_pub import RSColorPublisher

        node = RSColorPublisher()

        assert node.pipeline_started
        mock_realsense.start.assert_called_once()

        node.destroy_node()
        rclpy.shutdown()

    def test_publish_frame(self, mock_realsense):
        """Test frame publishing."""
        rclpy.init()

        from rs_detect_ros.rs_color_pub import RSColorPublisher

        node = RSColorPublisher()

        # Should not crash
        node.publish_frame()

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
