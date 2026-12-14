from setuptools import find_packages, setup

package_name = "splicev_control"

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
    description="Fixed vehicle controller of the SPLICE-V vehicle experiment: hazard assessment, tracking, braking law, perception-health policy, lockstep latency injection.",
    license="Proprietary",
    tests_require=["pytest"],
    entry_points={"console_scripts": [
        "controller_node = splicev_control.controller_node:main",
    ]},
)
