#!/usr/bin/env python3
"""Integration and launch tests - FIXED."""

import os
import sys

import pytest
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch_ros.actions import Node


class TestLaunchFiles:
    """Test launch file functionality."""

    def test_bringup_launch(self):
        """Test bringup launch file loads correctly."""
        # Add launch directory to path
        launch_dir = os.path.join(os.path.dirname(__file__), "..", "launch")
        sys.path.insert(0, launch_dir)

        try:
            from rs_detect_ros.launch.test_launch import generate_launch_description

            ld = generate_launch_description()
            assert isinstance(ld, LaunchDescription)

            nodes = [a for a in ld.entities if isinstance(a, Node)]
            assert len(nodes) >= 1
        finally:
            sys.path.pop(0)

    def test_launch_arguments(self):
        """Test launch arguments are declared."""
        launch_dir = os.path.join(os.path.dirname(__file__), "..", "launch")
        sys.path.insert(0, launch_dir)

        try:
            from rs_detect_ros.launch.test_launch import generate_launch_description

            ld = generate_launch_description()
            args = [a for a in ld.entities if isinstance(a, DeclareLaunchArgument)]

            arg_names = [arg.name for arg in args]
            assert "params_file" in arg_names
            assert "launch_camera" in arg_names
        finally:
            sys.path.pop(0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
