"""Finding and stopping what is left of a Gazebo run, and the EGL vendor choice (no ROS needed)."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from splicev_bringup.launch_util import egl_vendor, run_processes, stop_processes

ROOT = Path(__file__).resolve().parents[4]
linux = pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="needs Linux /proc")

# ignores SIGINT and SIGTERM, as the Gazebo GUI does once it runs
STUBBORN = ("import signal, time\n"
            "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "print('ready', flush=True)\n"
            "time.sleep(60)\n")


def _wait_for(pred, timeout=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.05)
    return False


@linux
def test_processes_of_a_run_are_found_by_partition_and_stopped(tmp_path):
    part = f"splicev_test_{os.getpid()}"
    world = str(tmp_path / "world.sdf")
    env = dict(os.environ, GZ_PARTITION=part)
    other = subprocess.Popen(["sleep", "30"])                                      # not of the run
    other_part = subprocess.Popen(["sleep", "30"], env=dict(os.environ, GZ_PARTITION=part + "x"))
    obedient = subprocess.Popen(["sleep", "30"], env=env)
    gui = subprocess.Popen(["bash", "-c", 'exec -a "gz sim gui" sleep 30'], env=env)  # renamed, like the fork
    server = subprocess.Popen(["bash", "-c", f'exec -a "gz sim -s {world}" sleep 30'])  # no partition
    stubborn = subprocess.Popen([sys.executable, "-c", STUBBORN], env=env, stdout=subprocess.PIPE, text=True)
    procs = (other, other_part, obedient, gui, server, stubborn)
    try:
        assert stubborn.stdout.readline().strip() == "ready"
        assert _wait_for(lambda: gui.pid in run_processes(part, name="gz sim gui"))
        assert _wait_for(lambda: server.pid in run_processes(None, world_sdf=world))
        assert run_processes(part) == sorted([obedient.pid, gui.pid, stubborn.pid])
        assert run_processes(part, name="gz sim gui") == [gui.pid]
        assert run_processes(None) == []
        assert run_processes(part, world_sdf=world) == sorted([obedient.pid, gui.pid, server.pid, stubborn.pid])

        left = stop_processes(lambda: run_processes(part, world_sdf=world), grace_s=0.5)
        assert left == 0
        assert obedient.wait(5) == -signal.SIGINT
        assert stubborn.wait(5) == -signal.SIGKILL
        assert gui.wait(5) == -signal.SIGINT and server.wait(5) == -signal.SIGINT
        assert other.poll() is None and other_part.poll() is None
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.wait()


@linux
def test_reap_cli_reports_and_stops_leftovers(tmp_path):
    part = f"splicev_cli_{os.getpid()}"
    p = subprocess.Popen(["sleep", "30"], env=dict(os.environ, GZ_PARTITION=part))
    try:
        assert _wait_for(lambda: p.pid in run_processes(part))
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "gz_reap.py"), part, "--list"],
                           capture_output=True, text=True, timeout=30)
        assert r.returncode == 1 and str(p.pid) in r.stderr and p.poll() is None
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "gz_reap.py"), part, "--grace-s", "1"],
                           capture_output=True, text=True, timeout=30)
        assert r.returncode == 0 and "stopped" in r.stderr
        assert p.wait(5) == -signal.SIGINT
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "gz_reap.py"), part],
                           capture_output=True, text=True, timeout=30)
        assert r.returncode == 0 and r.stderr == ""
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()


def test_egl_vendor_choice(tmp_path):
    vendor = tmp_path / "10_nvidia.json"
    vendor.write_text("{}")
    assert egl_vendor("auto", {}, str(vendor), probe=lambda: True) == str(vendor)
    assert egl_vendor("auto", {}, str(vendor), probe=lambda: False) is None          # driver not running
    assert egl_vendor("auto", {"__EGL_VENDOR_LIBRARY_FILENAMES": "x.json"}, str(vendor), probe=lambda: True) is None
    assert egl_vendor("auto", {}, str(tmp_path / "missing.json"), probe=lambda: True) is None
    assert egl_vendor("system", {}, str(vendor), probe=lambda: True) is None
    assert egl_vendor("/etc/egl/mine.json") == "/etc/egl/mine.json"
