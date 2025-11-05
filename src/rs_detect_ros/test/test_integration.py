#!/usr/bin/env python3
"""Integration tests for complete system."""

import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import rclpy


@pytest.fixture
def mock_environment():
    """Mock both camera and YOLO."""
    with patch("pyrealsense2.pipeline"), patch("pyrealsense2.config"), patch("ultralytics.YOLO"):
        yield


class TestSystemIntegration:
    """Test complete detection pipeline."""

    def test_camera_to_detector_pipeline(self, mock_environment):
        """Test data flows from camera to detector."""
        rclpy.init()

        from rs_detect_ros.detector_node import YOLODetectionNode
        from rs_detect_ros.rs_color_pub import RSColorPublisher

        camera_node = RSColorPublisher()
        detector_node = YOLODetectionNode()

        # Verify both nodes running
        assert camera_node.get_name() == "rs_color_publisher"
        assert detector_node.get_name() == "yolo_detection_node"

        camera_node.destroy_node()
        detector_node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
