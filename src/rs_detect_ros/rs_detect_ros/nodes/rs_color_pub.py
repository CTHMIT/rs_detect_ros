#!/usr/bin/env python3
"""
RealSense Publisher
"""

import threading

import numpy as np
import pyrealsense2 as rs
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image

from utils.logger import LOGGER


class RSColorPublisher(Node):

    def __init__(self):
        super().__init__("rs_color_publisher")

        self.declare_parameters(
            namespace="",
            parameters=[
                ("width", 640),
                ("height", 480),
                ("fps", 30),
                ("frame_id", "camera_color_optical_frame"),
            ],
        )

        self.width = self.get_parameter("width").value
        self.height = self.get_parameter("height").value
        self.fps = self.get_parameter("fps").value
        self.frame_id = self.get_parameter("frame_id").value

        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.pub = self.create_publisher(Image, "/camera/color/image_raw", qos)

        self.msg = Image()
        self.msg.header.frame_id = self.frame_id
        self.msg.height = self.height
        self.msg.width = self.width
        self.msg.encoding = "bgr8"
        self.msg.is_bigendian = 0
        self.msg.step = self.width * 3

        self.pipe = None
        self.running = False
        self.pipeline_started = False

        if not self.setup_camera():
            raise RuntimeError("Failed to initialize camera")

        self.running = True
        self.thread = threading.Thread(target=self.capture_loop, daemon=True)
        self.thread.start()

        LOGGER.info(f"Camera ready: {self.width}x{self.height}@{self.fps}")

    def setup_camera(self) -> bool:
        try:
            self.pipe = rs.pipeline()
            cfg = rs.config()
            cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)

            self.pipe.start(cfg)
            self.pipeline_started = True

            # Warm up
            for _ in range(5):
                self.pipe.wait_for_frames()

            LOGGER.info("Camera initialized")
            return True
        except Exception as e:
            LOGGER.error(f"Camera init failed: {e}")
            return False

    def capture_loop(self):
        """Optimized capture loop - minimal overhead."""
        while self.running and rclpy.ok():
            try:
                frames = self.pipe.wait_for_frames(timeout_ms=5000)
                if not frames:
                    continue

                color_frame = frames.get_color_frame()
                if not color_frame:
                    continue

                img_data = np.asanyarray(color_frame.get_data())

                self.msg.data = img_data.tobytes()
                self.msg.header.stamp = self.get_clock().now().to_msg()

                self.pub.publish(self.msg)

            except Exception as e:
                if self.running:
                    LOGGER.warning(f"Capture error: {e}", throttle_duration_sec=5.0)

    def destroy_node(self):
        self.running = False
        if hasattr(self, "thread"):
            self.thread.join(timeout=2.0)
        if self.pipe:
            try:
                self.pipe.stop()
            except:
                pass
        self.pipeline_started = False
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = RSColorPublisher()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
