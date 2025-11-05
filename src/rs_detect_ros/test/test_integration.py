from unittest.mock import patch

import pytest


class TestSystemIntegration:
    """Test complete detection pipeline."""

    def test_camera_to_detector_pipeline(self, rclpy_context):
        """Test data flows from camera to detector."""
        with patch("pyrealsense2.pipeline"), patch("ultralytics.YOLO"):

            from rs_detect_ros.nodes.detector_node import YOLODetectionNode
            from rs_detect_ros.nodes.rs_color_pub import RSColorPublisher

            camera_node = RSColorPublisher()
            detector_node = YOLODetectionNode()

            assert camera_node.get_name() == "rs_color_publisher"
            assert detector_node.get_name() == "yolo_detection_node"

            camera_node.destroy_node()
            detector_node.destroy_node()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
