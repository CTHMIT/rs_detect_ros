import os
from glob import glob

from setuptools import find_packages, setup

package_name = "rs_detect_ros"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="cthsu",
    maintainer_email="chuntsehsu@gmail.com",
    description="YOLO detect use ROS2 from Realsense",
    license="Wistron Public View-Only License (WPVOL) v1.0",
    extras_require={
        "test": [
            "pytest",
        ],
    },
    entry_points={
        "console_scripts": [
            "rs_color_pub=rs_detect_ros.nodes.rs_color_pub:main",
            "detector_node=rs_detect_ros.nodes.detector_node:main",
        ],
    },
)
