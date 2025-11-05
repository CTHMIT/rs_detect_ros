#!/usr/bin/env python3
"""Tests for YOLO detection node."""

import cv2
import numpy as np
import pytest
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray


@pytest.fixture
def detector_node():
    """Fixture to create and cleanup detector node."""
    rclpy.init()

    # Mock YOLO to avoid loading actual model
    import sys
    from unittest.mock import MagicMock

    sys.modules["ultralytics"] = MagicMock()

    from rs_detect_ros.detector_node import YOLODetectionNode

    node = YOLODetectionNode()
    yield node

    node.destroy_node()
    rclpy.shutdown()


class TestDetectorNode:
    """Test detector node functionality."""

    def test_node_initialization(self, detector_node):
        """Test node initializes with correct parameters."""
        assert detector_node.get_name() == "yolo_detection_node"
        assert detector_node.width == 640
        assert detector_node.height == 480
        assert detector_node.fps == 30

    def test_parameter_validation(self):
        """Test parameter validation."""
        rclpy.init()

        import sys
        from unittest.mock import MagicMock

        sys.modules["ultralytics"] = MagicMock()

        from rs_detect_ros.detector_node import YOLODetectionNode

        # Should raise error if classes/names mismatch
        with pytest.raises(ValueError):
            node = YOLODetectionNode()
            node.set_parameters(
                [
                    rclpy.parameter.Parameter(
                        "target_classes", rclpy.Parameter.Type.INTEGER_ARRAY, [0, 1]
                    ),
                    rclpy.parameter.Parameter(
                        "class_names", rclpy.Parameter.Type.STRING_ARRAY, ["water"]
                    ),
                ]
            )

        rclpy.shutdown()

    def test_image_callback(self, detector_node):
        """Test image processing callback."""
        # Create test image
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        msg = Image()
        msg.height = 480
        msg.width = 640
        msg.encoding = "bgr8"
        msg.step = 640 * 3
        msg.data = img.tobytes()

        # Mock YOLO results
        detector_node.model = MagicMock()
        detector_node.model.return_value = []

        # Should not crash
        detector_node.image_callback(msg)
        assert detector_node.frame_count > 0


class TestDetectionPublishing:
    """Test detection message publishing."""

    def test_publish_detections(self):
        """Test detection publishing."""
        rclpy.init()

        import sys
        from unittest.mock import MagicMock

        sys.modules["ultralytics"] = MagicMock()

        from std_msgs.msg import Header

        from rs_detect_ros.detector_node import YOLODetectionNode

        node = YOLODetectionNode()

        # Create test tracks
        tracks = [(0, 1, 100.0, 200.0, None)]
        header = Header()

        node.publish_detections(tracks, header)

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
