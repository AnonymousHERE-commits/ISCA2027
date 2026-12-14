# Entry points of the repository.  `make help` lists them.
PY      ?= python3
PKG     := ros2_ws/src/splicev_hil
EXAMPLES := $(sort $(wildcard examples/[0-9][0-9]_*.py))

.PHONY: help test smoke examples figures docs-check worlds-check check ros-build sim demo-import clean

help:  ## list the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-13s %s\n", $$1, $$2}'

test:  ## unit, integration and loopback tests (ROS-free)
	$(PY) -m pytest -q

smoke:  ## every example in quick mode (pytest -m smoke)
	$(PY) -m pytest -q -m smoke examples

examples:  ## all examples at full resolution -> docs/figures/examples/
	@for e in $(EXAMPLES); do echo "== $$e"; $(PY) $$e || exit 1; done

figures: examples  ## examples + the architecture diagram
	$(PY) docs/figures/make_architecture.py

docs-check:  ## every relative link and image in the Markdown files resolves
	$(PY) scripts/check_docs.py

worlds-check:  ## shipped example worlds match the generator
	$(PY) scripts/make_example_worlds.py --check

check: test docs-check worlds-check  ## what CI runs without ROS

ros-build:  ## colcon build of the ROS 2 workspace (Jazzy sourced; same flags as setup_host.sh --build)
	cd ros2_ws && colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo

sim:  ## smoke world with the mock detector and the Ogre2 GUI (after ros-build)
	scripts/run_sim.sh

demo-import:  ## import the demo workflow's renders: make demo-import ASSETS=/tmp/assets RUN=<id> SHA=<commit>
	$(PY) scripts/import_demo_assets.py $(ASSETS) --run-id $(RUN) --commit $(SHA)

clean:  ## caches and build outputs
	rm -rf .pytest_cache ros2_ws/build ros2_ws/install ros2_ws/log
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
