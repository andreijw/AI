"""rl_ros_bringup: an ament_python package with no Python of its own.

It installs the launch files, the parameters and the RViz config, and the ``navigator`` and
``sim_bridge`` console scripts, which run ``rl_ros.nodes`` from the rl-ros distribution (installed
for the system Python, as docs/navigation.md "Running the ROS 2 nodes" does).
"""

from glob import glob

from setuptools import setup

PACKAGE = "rl_ros_bringup"

setup(
    name=PACKAGE,
    version="0.1.0",
    packages=[],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{PACKAGE}"]),
        (f"share/{PACKAGE}", ["package.xml"]),
        (f"share/{PACKAGE}/launch", glob("launch/*.launch.py")),
        (f"share/{PACKAGE}/config", glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="andreijw",
    description="Launch files and console scripts of the rl-ros navigation nodes.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "navigator = rl_ros.nodes.navigator:main",
            "sim_bridge = rl_ros.nodes.sim_bridge:main",
        ],
    },
)
