#!/usr/bin/env python3
"""Tests for launch files."""

import launch
import launch_ros
import pytest
from launch import LaunchDescription  # type: ignore[attr-defined]
from launch_ros.actions import Node


def test_bringup_launch():
    """Test bringup launch file loads correctly."""
    from rs_detect_ros.bringup_launch import generate_launch_description

    ld = generate_launch_description()
    assert isinstance(ld, LaunchDescription)

    # Check nodes exist
    nodes = [action for action in ld.entities if isinstance(action, Node)]
    assert len(nodes) >= 1  # At least detector node


def test_launch_arguments():
    """Test launch arguments are declared."""
    from launch.actions import DeclareLaunchArgument

    from rs_detect_ros.bringup_launch import generate_launch_description

    ld = generate_launch_description()
    args = [action for action in ld.entities if isinstance(action, DeclareLaunchArgument)]

    arg_names = [arg.name for arg in args]
    assert "params_file" in arg_names
    assert "launch_camera" in arg_names


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
