

# RealSense YOLOv8 ROS 2 Detection Workspace

This is a ROS 2 workspace containing the `rs_detect_ros` package, designed for real-time object detection using an Intel RealSense camera and a YOLOv8 model. It incorporates a Multi-Object Tracker for temporal filtering and smoothing of detections.

## Project Structure

This workspace contains one main ROS 2 package:

  * **`rs_detect_ros`**: The core package that handles camera image acquisition, YOLO detection, and object tracking.

## Features

The `rs_detect_ros` package provides two main ROS 2 nodes:

1.  **`rs_color_pub` (RealSense Image Publisher Node)**

      * Initializes the Intel RealSense camera.
      * Configures the image stream based on `width`, `height`, and `fps` parameters from `config/detection_params.yaml`.
      * Publishes BGR8-formatted color images to the `/camera/color/image_raw` topic.

2.  **`detector_node` (YOLO Detection Node)**

      * Subscribes to the `/camera/color/image_raw` topic.
      * Loads the specified YOLO model (e.g., `models/weights/best.pt`) using the `ultralytics` library.
      * Performs real-time detection on images, with an option for half-precision (FP16) acceleration.
      * Filters detections based on `confidence_threshold` and `iou_threshold`.
      * Retains only class IDs specified in `target_classes`.
      * Uses a `MultiObjectTracker` to track and smooth the detected object centers.
      * Publishes tracked results as `vision_msgs/Detection2DArray` to the `/detections/filtered` topic.
      * (Optional)
        - Publishes annotated images to `/detections/annotated`.
        - Publishes tracker statistics to `/detections/statistics`.

## How to Use

### 1\. Install Dependencies

This project uses PDM for Python dependencies and relies on ROS 2 packages.

**Python Dependencies (from `pyproject.toml`):**

  * `ultralytics>=8.3.223`
  * `pydantic-settings>=2.11.0`
  * `pydantic>=2.12.3`
  * `pyrealsense2>=2.56.5.9235`
  * `opencv-contrib-python<4.10`
  * `numpy<2`
  * `setuptools>=79.0.1`
  * `colcon-common-extensions>=0.3.0`

**ROS 2 Dependencies (from `package.xml`):**

  * `rclpy`
  * `sensor_msgs`
  * `vision_msgs`
  * `std_msgs`
  * `cv_bridge`
  * `launch_ros`

### 2\. Configuration

The main configuration file is located at `src/rs_detect_ros/config/detection_params.yaml`.

You can modify this file to adjust:

  * **Camera settings**: `width`, `height`, `fps`.
  * **Model path**: `model_path` (e.g., `models/weights/best.pt`).
  * **Detection targets**: `target_classes` (list of class IDs) and `class_names` (corresponding names).
  * **Detection thresholds**: `confidence_threshold` and `iou_threshold`.
  * **Tracker parameters**: `tracker_window_size`, `tracker_max_distance`, etc.
  * **Publishing options**: `publish_annotated`, `publish_statistics`.

### 3\. Build Workspace

From the workspace root, run:

```bash
colcon build
```

### 4\. Launch Nodes

This project provides a launch file `bringup.launch.py` to start all nodes.

```bash
source install/setup.bash
ros2 launch rs_detect_ros bringup.launch.py
```

#### Launch Arguments

  * `params_file`: Path to the parameter file (default: `config/detection_params.yaml`).
  * `launch_camera`: Whether to launch the `rs_color_pub` node (default: `true`).

If you are using a different node (e.g., `realsense2_camera`) to publish `/camera/color/image_raw`, you can launch the detector only:

```bash
ros2 launch rs_detect_ros bringup.launch.py launch_camera:=false
```

## Nodes & Topics

### Nodes

  * `/rs_color_publisher`: (Optional) Publishes RealSense images.
  * `/yolo_detector`: Runs YOLO detection and tracking.

### Subscriptions

  * `/camera/color/image_raw` (`sensor_msgs/Image`): Raw image topic subscribed to by `yolo_detector`.

### Publications

  * `/camera/color/image_raw` (`sensor_msgs/Image`): Published by `rs_color_publisher`.
  * `/detections/filtered` (`vision_msgs/Detection2DArray`): Published by `yolo_detector`; contains tracked and smoothed detection results.
  * `/detections/annotated` (`sensor_msgs/Image`): (Optional) Published by `yolo_detector`; contains the image with visual annotations.
  * `/detections/statistics` (`std_msgs/String`): (Optional) Published by `yolo_detector`; contains tracker statistics.

## License

This project is licensed under the **Wistron Public View-Only License (WPVOL) v1.0**.

SPDX-License-Identifier: LicenseRef-WPVOL-1.0
Copyright (c) 2024–2025 Wistron Corporation. All rights reserved.

**THIS IS NOT AN OPEN-SOURCE LICENSE.**

Please see the `LICENSE` file in the repository root for full terms and "View-Only" restrictions.
