from setuptools import find_packages, setup

package_name = "splicev_evaluation"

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
    description="Recording, lockstep stepping and camera triggering of the SPLICE-V vehicle experiment (truth stays out of the control path).",
    license="Proprietary",
    tests_require=["pytest"],
    entry_points={"console_scripts": [
        "recorder_node = splicev_evaluation.recorder_node:main",
        "lockstep_driver = splicev_evaluation.lockstep_driver:main",
        "camera_trigger = splicev_evaluation.camera_trigger:main",
    ]},
)
