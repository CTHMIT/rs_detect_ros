#!/usr/bin/env python3
"""
RealSense Detection System Launch File
Launches RealSense camera publisher and YOLO detection node.
"""

from launch import LaunchDescription  # type: ignore[attr-defined]
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    """Generate launch description for detection system."""

    pkg_share = FindPackageShare("rs_detect_ros")

    default_params_file = PathJoinSubstitution([pkg_share, "config", "detection_params.yaml"])

    params_file_arg = DeclareLaunchArgument(
        "params_file",
        default_value=default_params_file,
        description="Full path to parameter YAML file",
    )

    launch_camera_arg = DeclareLaunchArgument(
        "launch_camera",
        default_value="true",
        description="Whether to launch RealSense camera node (true/false)",
    )

    params_file = LaunchConfiguration("params_file")
    launch_camera = LaunchConfiguration("launch_camera")

    camera_node = Node(
        package="rs_detect_ros",
        executable="rs_color_pub",
        name="rs_color_publisher",
        output="screen",
        respawn=True,
        respawn_delay=2.0,
        parameters=[params_file],
        condition=IfCondition(launch_camera),
    )

    detector_node = Node(
        package="rs_detect_ros",
        executable="detector_node",
        name="yolo_detector",
        output="screen",
        parameters=[params_file],
    )

    return LaunchDescription(
        [
            params_file_arg,
            launch_camera_arg,
            camera_node,
            detector_node,
        ]
    )
