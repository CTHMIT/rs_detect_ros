#!/usr/bin/env python3
"""
YOLO Detection Node with Temporal Filtering
"""

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

from rs_detect_ros.common.filters import MultiObjectTracker
from utils.logger import LOGGER


class YOLODetectionNode(Node):
    """YOLO-based object detection node"""

    def __init__(self):
        super().__init__("yolo_detection_node")

        self.declare_parameters(
            namespace="",
            parameters=[
                ("model_path", "models/weights/best.pt"),
                ("target_classes", [0, 1, 4]),
                ("class_names", ["bottle", "green_can", "red_can"]),
                ("confidence_threshold", 0.5),
                ("iou_threshold", 0.3),
                ("fps", 30),
                ("width", 640),
                ("height", 480),
                ("tracker_window_size", 9),
                ("tracker_hampel_threshold", 3.5),
                ("tracker_max_distance", 40),
                ("tracker_max_missed_frames", 15),
                ("tracker_min_cutoff", 1.7),
                ("tracker_beta", 0.3),
                ("publish_annotated", True),
                ("publish_statistics", True),
                ("image_topic", "/camera/color/image_raw"),
                ("use_half_precision", True),
                ("skip_frame_interval", 0),
            ],
        )

        self.model_path = self.get_parameter("model_path").value
        self.target_classes = self.get_parameter("target_classes").value
        self.class_names = self.get_parameter("class_names").value
        self.confidence_threshold = self.get_parameter("confidence_threshold").value
        self.iou_threshold = self.get_parameter("iou_threshold").value
        self.fps = self.get_parameter("fps").value
        self.width = int(self.get_parameter("width").value)
        self.height = int(self.get_parameter("height").value)
        self.publish_annotated = self.get_parameter("publish_annotated").value
        self.publish_statistics = self.get_parameter("publish_statistics").value
        self.image_topic = self.get_parameter("image_topic").value
        self.use_half_precision = self.get_parameter("use_half_precision").value
        self.skip_frame_interval = self.get_parameter("skip_frame_interval").value

        if len(self.target_classes) != len(self.class_names):
            LOGGER.error(
                f"Mismatch: {len(self.target_classes)} classes but "
                f"{len(self.class_names)} names"
            )
            raise ValueError("target_classes and class_names length mismatch")

        self.class_map = dict(zip(self.target_classes, self.class_names))

        self.bridge = CvBridge()

        if YOLO is None:
            LOGGER.error("Ultralytics YOLO not installed! Install with: pip install ultralytics")
            raise ImportError("Ultralytics YOLO not available")

        LOGGER.info(f"Loading YOLO model from: {self.model_path}")
        try:
            self.model = YOLO(self.model_path)

            if self.use_half_precision:
                try:
                    self.model.to("cuda").half()
                    LOGGER.info("✓ Using FP16 (half precision) on GPU")
                except:
                    LOGGER.warning("GPU/FP16 not available, using CPU")

            LOGGER.info("✓ YOLO model loaded successfully")
        except Exception as e:
            LOGGER.error(f"Failed to load YOLO model: {e}")
            raise

        # Initialize tracker with parameters
        self.tracker = MultiObjectTracker(
            fps=self.fps,
            window_size=self.get_parameter("tracker_window_size").value,
            hampel_threshold=self.get_parameter("tracker_hampel_threshold").value,
            max_distance=self.get_parameter("tracker_max_distance").value,
            max_missed_frames=self.get_parameter("tracker_max_missed_frames").value,
            min_cutoff=self.get_parameter("tracker_min_cutoff").value,
            beta=self.get_parameter("tracker_beta").value,
        )

        # LOW LATENCY QoS for image subscription
        low_latency_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,  # Only keep latest frame
        )

        # Subscribe to camera images
        self.image_sub = self.create_subscription(
            Image, self.image_topic, self.image_callback, low_latency_qos
        )

        # Publishers
        self.detections_pub = self.create_publisher(Detection2DArray, "/detections/filtered", 10)

        if self.publish_annotated:
            self.annotated_pub = self.create_publisher(
                Image, "/detections/annotated", low_latency_qos  # Low latency for visualization
            )

        if self.publish_statistics:
            self.stats_pub = self.create_publisher(
                String, "/detections/statistics", QoSProfile(depth=1)
            )
            self.stats_timer = self.create_timer(1.0, self.publish_statistics_callback)

        # State
        self.last_tracks = []
        self.frame_count = 0
        self.detection_count = 0
        self.skipped_frames = 0

        LOGGER.info(
            f"YOLO Detection Node started (LOW LATENCY MODE)\n"
            f"  Target classes: {self.target_classes} -> {self.class_names}\n"
            f"  Confidence: {self.confidence_threshold}\n"
            f"  Half precision: {self.use_half_precision}\n"
            f"  Skip interval: {self.skip_frame_interval}\n"
            f"  Tracker: window={self.get_parameter('tracker_window_size').value}, "
            f"max_dist={self.get_parameter('tracker_max_distance').value}px"
        )

    def image_callback(self, msg):
        """Process incoming camera image."""
        self.frame_count += 1

        # Frame skipping for lower latency
        if self.skip_frame_interval > 0:
            if self.frame_count % (self.skip_frame_interval + 1) != 0:
                self.skipped_frames += 1
                return

        try:
            # Convert ROS image to OpenCV
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            LOGGER.warning(f"Failed to convert image: {e}", throttle_duration_sec=5.0)
            return

        try:
            h, w = cv_image.shape[:2]
            self.height, self.width = int(h), int(w)
        except Exception as e:
            LOGGER.warning(f"Can not get the image size: {h}x{w}")
            pass

        # Validate image
        if cv_image is None or cv_image.size == 0:
            LOGGER.warning("Received empty image", throttle_duration_sec=5.0)
            return

        # Get timestamp
        timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        # Run YOLO detection
        detections_by_class = self.detect_objects(cv_image, timestamp)

        # Update tracker
        tracked_objects = self.tracker.update(detections_by_class)
        self.last_tracks = tracked_objects

        # Publish detections
        self.publish_detections(tracked_objects, msg.header)

        # Publish annotated image (optional, adds latency)
        if self.publish_annotated:
            self.publish_annotated_image(cv_image, tracked_objects, msg.header)

    def detect_objects(self, image, timestamp):
        """Perform YOLO detection on image."""
        # Initialize empty results for target classes
        detections_by_class = {cls: [] for cls in self.target_classes}

        try:
            # Run YOLO inference with optimizations
            results = self.model(
                image,
                verbose=False,
                iou=self.iou_threshold,
                conf=self.confidence_threshold,
                half=self.use_half_precision,  # Use FP16
                device="cuda:0" if self.use_half_precision else "cpu",
            )
        except Exception as e:
            LOGGER.warning(f"YOLO inference error: {e}", throttle_duration_sec=5.0)
            return detections_by_class

        if not results or len(results) == 0:
            return detections_by_class

        result = results[0]

        if result.boxes is None or len(result.boxes) == 0:
            return detections_by_class

        # Process detections
        for i, box in enumerate(result.boxes):
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            # Check if this is a target class
            if cls not in self.target_classes:
                continue

            if conf < self.confidence_threshold:
                continue

            self.detection_count += 1

            # Get center from bbox (faster than mask processing)
            xyxy = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = xyxy
            center_x = (x1 + x2) / 2.0
            center_y = (y1 + y2) / 2.0

            detections_by_class[cls].append(
                (center_x, center_y, None, timestamp)  # Skip angle for speed
            )

        return detections_by_class

    def publish_detections(self, tracks, header):
        """Publish filtered detections."""
        msg = Detection2DArray()
        msg.header = header

        for class_id, track_id, x, y, theta in tracks:
            detection = Detection2D()

            # Set ID
            class_name = self.class_map.get(class_id, str(class_id))
            detection.id = f"{class_name}-{track_id}"

            # Set position
            detection.bbox.center.position.x = float(x)
            detection.bbox.center.position.y = float(y)

            # Set angle if available
            if theta is not None:
                detection.bbox.center.theta = float(theta)

            # Add hypothesis with class info
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = class_name
            hypothesis.hypothesis.score = 1.0
            detection.results.append(hypothesis)

            msg.detections.append(detection)

        self.detections_pub.publish(msg)

    def publish_annotated_image(self, image, tracks, header):
        """Publish image with detection annotations - SIMPLIFIED for speed."""
        # Work directly on image (no copy) for speed
        annotated = image

        # Simplified drawing
        for class_id, track_id, x, y, theta in tracks:
            center = (int(x), int(y))

            # Simple circle only
            cv2.circle(annotated, center, 6, (0, 255, 255), -1)

            # Minimal text
            class_name = self.class_map.get(class_id, str(class_id))
            label = f"{class_name}#{track_id}"
            cv2.putText(
                annotated,
                label,
                (int(x) + 10, int(y) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 255),
                1,
            )

        # Publish
        try:
            msg = self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
            msg.header = header
            self.annotated_pub.publish(msg)
        except Exception as e:
            LOGGER.warning(f"Failed to publish annotated image: {e}", throttle_duration_sec=5.0)

    def publish_statistics_callback(self):
        """Publish tracker statistics periodically."""
        stats = self.tracker.get_statistics()

        lines = []
        lines.append(f"Total tracks: {stats.total_tracks}")
        lines.append(f"Frames: {self.frame_count} (Skipped: {self.skipped_frames})")
        lines.append(f"Detections: {self.detection_count}")

        if stats.tracks_by_class:
            class_strs = []
            for cls, count in sorted(stats.tracks_by_class.items()):
                name = self.class_map.get(cls, str(cls))
                class_strs.append(f"{name}={count}")
            lines.append(f"By class: {', '.join(class_strs)}")

        lines.append(f"Created: {stats.total_created}, " f"Deleted: {stats.total_deleted}")

        msg = String(data=" | ".join(lines))
        self.stats_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)

    node = None
    try:
        node = YOLODetectionNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\nShutting down...")
    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()
    finally:
        if node:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
