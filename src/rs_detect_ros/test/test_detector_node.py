#!/usr/bin/env python3
"""Tests for YOLO detection node."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import rclpy
from sensor_msgs.msg import Image
from std_msgs.msg import Header


@pytest.fixture
def detector_node(rclpy_context):
    """Fixture to create detector node."""
    with patch("ultralytics.YOLO"):
        from rs_detect_ros.nodes.detector_node import YOLODetectionNode

        node = YOLODetectionNode()
        yield node
        node.destroy_node()


class TestDetectorNode:
    """Test detector node functionality."""

    def test_node_initialization(self, detector_node):
        """Test node initializes with correct parameters."""
        assert detector_node.get_name() == "yolo_detection_node"
        assert detector_node.width == 640
        assert detector_node.height == 480

    def test_image_callback(self, detector_node):
        """Test image processing callback."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        msg = Image()
        msg.height = 480
        msg.width = 640
        msg.encoding = "bgr8"
        msg.step = 640 * 3
        msg.data = img.tobytes()
        msg.header = Header()

        detector_node.model = MagicMock()
        detector_node.model.return_value = []

        detector_node.image_callback(msg)
        assert detector_node.frame_count > 0

    def test_publish_detections(self, detector_node):
        """Test detection publishing."""
        tracks = [(0, 1, 100.0, 200.0, None)]
        header = Header()

        detector_node.publish_detections(tracks, header)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
