from setuptools import find_packages, setup

package_name = "splicev_perception"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Anonymous Author(s)",
    maintainer_email="anonymous@example.com",
    description="Perception node of the SPLICE-V vehicle experiment: camera frames to detector backends (mock, oracle, Dpub, DFP32, VE2302 board), detections, timing, health and the Gazebo overlay.",
    license="Proprietary",
    tests_require=["pytest"],
    entry_points={"console_scripts": [
        "perception_node = splicev_perception.perception_node:main",
    ]},
)
