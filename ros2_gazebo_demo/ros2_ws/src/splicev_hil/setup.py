from setuptools import find_packages, setup

package_name = "splicev_hil"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="Anonymous Author(s)",
    maintainer_email="anonymous@example.com",
    description="ROS-independent core of the SPLICE-V hardware-in-the-loop experiment",
    license="Proprietary",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "splicev-hil = splicev_hil.cli:main",
        ],
    },
)
