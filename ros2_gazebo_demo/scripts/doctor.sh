#!/usr/bin/env bash
# Read-only inventory of a workstation (and its VE2302 board link) for the vehicle experiment.
#
#   scripts/doctor.sh                                   # this machine
#   scripts/doctor.sh --board 10.161.0.15               # + the board: ping, ssh, board service probe
#   scripts/doctor.sh --render-test                     # + 3 s of headless Ogre2 rendering: which GPU draws?
#   scripts/doctor.sh --project ~/ISCA2027 --out doctor.txt
#
# Installs nothing, needs no sudo, changes no configuration. It reports what is present, what is
# missing, and the next step for each gap.  Options:
#   --board HOST  --user USER (petalinux)  --port PORT (9900)  --project DIR  --render-test  --out FILE
set -uo pipefail

BOARD="" ; BUSER="petalinux" ; BPORT=9900 ; PROJECT="" ; RENDER=0 ; OUT=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --board) BOARD="$2"; shift 2 ;;
    --user) BUSER="$2"; shift 2 ;;
    --port) BPORT="$2"; shift 2 ;;
    --project) PROJECT="$2"; shift 2 ;;
    --render-test) RENDER=1; shift ;;
    --out) OUT="$2"; shift 2 ;;
    -h|--help) sed -n 2,12p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
if [[ -n "$OUT" ]]; then exec > >(tee "$OUT") 2>&1; fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ME="${USER:-$(id -un)}"
NEXT=()
have() { command -v "$1" >/dev/null 2>&1; }
hdr()  { printf '\n== %s\n' "$*"; }
ok()   { printf '  [ok]   %s\n' "$*"; }
info() { printf '  [..]   %s\n' "$*"; }
miss() { printf '  [MISS] %s\n' "$1"; [[ -n "${2:-}" ]] && NEXT+=("$2"); }
warn() { printf '  [WARN] %s\n' "$1"; [[ -n "${2:-}" ]] && NEXT+=("$2"); }

# ------------------------------------------------------------------ system
hdr "System"
. /etc/os-release 2>/dev/null || true
info "OS: ${PRETTY_NAME:-unknown} (codename ${VERSION_CODENAME:-?}), kernel $(uname -r), $(uname -m)"
info "CPU: $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2 | sed 's/^ *//') x $(nproc)"
info "RAM: $(awk '/MemTotal/ {printf "%.1f GiB", $2/1048576}' /proc/meminfo)  disk free in \$HOME: $(df -h "$HOME" 2>/dev/null | awk 'NR==2 {print $4}')"
info "session: ${XDG_SESSION_TYPE:-none}  DISPLAY=${DISPLAY:-unset}  WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-unset}"
if [[ "${VERSION_CODENAME:-}" == "noble" ]]; then
  ok "Ubuntu 24.04: ROS 2 Jazzy + Gazebo Harmonic install natively (scripts/setup_host.sh)"
else
  warn "not Ubuntu 24.04: ROS 2 Jazzy packages target noble" \
       "use the container (docker/Dockerfile.workstation, run with --gpus all and the NVIDIA container toolkit) or a 24.04 install"
fi
if [[ "${XDG_SESSION_TYPE:-}" == "wayland" ]]; then
  info "Wayland session: if the Gazebo GUI misbehaves, start it with QT_QPA_PLATFORM=xcb"
fi

# ------------------------------------------------------------------ GPU
hdr "GPU and OpenGL/EGL (Ogre2 needs OpenGL >= 3.3 on a hardware driver)"
GPUS=""
if have lspci; then
  GPUS="$(lspci -nn 2>/dev/null | grep -Ei 'vga|3d controller|display controller' || true)"
else
  for d in /sys/class/drm/card[0-9]*/device; do
    [[ -r "$d/vendor" ]] && GPUS+="$(cat "$d/vendor") $(cat "$d/device" 2>/dev/null)"$'\n'
  done
fi
if [[ -n "$GPUS" ]]; then
  while IFS= read -r l; do [[ -n "$l" ]] && info "device: $l"; done <<< "$GPUS"
else
  miss "no display adapter visible (VM or container without a GPU?)" "attach the GPU to this machine (or run on the GPU host)"
fi
NV=0; IG=0
grep -qiE 'nvidia|10de' <<< "$GPUS" && NV=1
grep -qiE 'intel|8086|amd/ati|advanced micro devices|1002' <<< "$GPUS" && IG=1
MODS="$(lsmod 2>/dev/null | awk '{print $1}' | grep -xE 'nvidia|nvidia_drm|nouveau|amdgpu|i915|xe' | tr '\n' ' ')"
info "kernel display modules: ${MODS:-none}"
if [[ $NV -eq 1 ]]; then
  SMI="$(have nvidia-smi && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1 | head -2 | tr '\n' ' ')"
  if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then
    ok "NVIDIA driver: $SMI"
  elif grep -qi 'version mismatch' <<< "$SMI"; then
    warn "NVIDIA driver updated but the previous kernel module is still loaded ($SMI)" "reboot, so the new NVIDIA kernel module loads"
  elif grep -qw nvidia <<< "$MODS"; then
    warn "nvidia module loaded but nvidia-smi fails: $SMI" "check the driver installation (dpkg -l | grep nvidia-driver)"
  else
    SB="$(mokutil --sb-state 2>/dev/null | head -1)"
    if grep -qi enabled <<< "$SB"; then
      miss "NVIDIA GPU present but the proprietary driver is not loaded (nouveau or none); $SB" \
           "sudo ubuntu-drivers install, then reboot and enrol the MOK key when asked (Secure Boot)"
    else
      miss "NVIDIA GPU present but the proprietary driver is not loaded (nouveau or none)" \
           "sudo ubuntu-drivers install, then reboot"
    fi
  fi
  GLXR="$( (have glxinfo && [[ -n "${DISPLAY:-}" ]] && glxinfo -B 2>/dev/null | grep -m1 'OpenGL renderer string') || true)"
  if [[ $IG -eq 1 ]] && ! grep -qi nvidia <<< "$GLXR"; then
    info "hybrid graphics, desktop not on the NVIDIA GPU: render Gazebo on it with"
    info "  __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia            (GUI, GLX)"
    info "  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json  (headless, EGL)"
  fi
fi
if have glxinfo && [[ -n "${DISPLAY:-}" ]]; then
  R="$(glxinfo -B 2>/dev/null | grep -E 'OpenGL renderer string' | cut -d: -f2- | sed 's/^ *//')"
  V="$(glxinfo -B 2>/dev/null | grep -E 'OpenGL core profile version string' | cut -d: -f2- | sed 's/^ *//')"
  if grep -qiE 'llvmpipe|softpipe|software' <<< "$R"; then
    warn "GLX renders in software ($R): the Gazebo GUI would draw on the CPU" "install/load the GPU driver (see above) so GLX reports the GPU"
  elif [[ -n "$R" ]]; then ok "GLX renderer: $R (core $V)"; fi
elif ! have glxinfo; then
  info "glxinfo not installed (sudo apt install mesa-utils) -- GLX renderer not checked"
fi
if have eglinfo; then
  EV="$(EGL_PLATFORM=surfaceless eglinfo -B 2>/dev/null | grep -m3 -E 'EGL vendor string|OpenGL core profile renderer|OpenGL renderer' | sed 's/^ *//' | tr '\n' ';')"
  [[ -n "$EV" ]] && info "EGL (headless): $EV"
else
  info "eglinfo not installed (sudo apt install mesa-utils-extra) -- EGL vendor not checked"
fi

# ------------------------------------------------------------------ ROS 2 and Gazebo
hdr "ROS 2, Gazebo Harmonic, Ogre2"
DISTROS="$(ls /opt/ros 2>/dev/null | tr '\n' ' ')"
if [[ -n "$DISTROS" ]]; then info "ROS 2 installs: $DISTROS"; fi
if [[ -f /opt/ros/jazzy/setup.bash ]]; then
  ok "ROS 2 Jazzy: /opt/ros/jazzy"
  GZV="$(bash -c 'source /opt/ros/jazzy/setup.bash >/dev/null 2>&1; timeout 30 gz sim --version 2>/dev/null' | tr '\n' ' ')"
  if [[ -n "$GZV" ]]; then ok "Gazebo: $GZV"; else
    miss "Gazebo (gz sim) not found with ROS 2 Jazzy sourced" "sudo apt install ros-jazzy-ros-gz  (scripts/setup_host.sh does it)"
  fi
  for p in ros-jazzy-ros-gz ros-jazzy-vision-msgs python3-colcon-common-extensions python3-rosdep; do
    if dpkg -s "$p" >/dev/null 2>&1; then ok "package $p"; else miss "package $p" "scripts/setup_host.sh (installs $p)"; fi
  done
else
  miss "ROS 2 Jazzy (/opt/ros/jazzy)" "scripts/setup_host.sh  (Ubuntu 24.04: ROS 2 Jazzy, ros_gz with Gazebo Harmonic + Ogre2, rosdep, build)"
fi
OGRE="$( (ls /opt/ros/*/opt/*/lib/libOgre*Main.so* /usr/lib/x86_64-linux-gnu/libOgre*Main.so* 2>/dev/null || true) | grep -E 'Ogre(Next)?Main\.so\.2' | head -2 | tr '\n' ' ')"
if [[ -n "$OGRE" ]]; then ok "Ogre2 (ogre-next) library: $OGRE"; else
  info "Ogre2 (ogre-next) library not found -- it comes with Gazebo Harmonic (ros-jazzy-ros-gz)"
fi
if [[ -f "$ROOT/ros2_ws/install/setup.bash" ]]; then ok "workspace built: $ROOT/ros2_ws/install"
elif [[ -d "$ROOT/ros2_ws/src" ]]; then miss "workspace not built" "scripts/setup_host.sh --build"; fi

# ------------------------------------------------------------------ Python
hdr "Python (detectors, evaluation, examples)"
if have python3; then
  python3 - <<'PY' 2>/dev/null || true
import importlib, sys
print(f"  [..]   python {sys.version.split()[0]}")
for m in ("numpy", "yaml", "cv2", "matplotlib", "PIL", "torch", "ultralytics"):
    try:
        mod = importlib.import_module(m)
        extra = ""
        if m == "torch":
            extra = f", CUDA {'yes: ' + mod.cuda.get_device_name(0) if mod.cuda.is_available() else 'no'}"
        print(f"  [ok]   {m} {getattr(mod, '__version__', '')}{extra}")
    except Exception:
        print(f"  [MISS] {m}" + ("  (only for the Dpub/DFP32 comparators)" if m in ("torch", "ultralytics") else ""))
PY
else
  miss "python3" "sudo apt install python3"
fi

# ------------------------------------------------------------------ AMD Vivado / Vitis / XRT
hdr "AMD Vivado, Vitis, PetaLinux, XRT"
# install roots of every layout (Vivado/2024.2/... and 2025.2/Vivado/...), extra disks and $HOME
ROOTS=(/tools /opt /data /mnt "/media/$ME" "$HOME")
SETTINGS="$( { for r in "${ROOTS[@]}"; do [[ -d "$r" ]] && find "$r" -maxdepth 5 -name settings64.sh \
               \( -path '*Vivado*' -o -path '*Vitis*' -o -path '*Model_Composer*' \) 2>/dev/null; done
             have locate && locate -b '\settings64.sh' 2>/dev/null | grep -E 'Vivado|Vitis'; } | sort -u)"
if [[ -n "$SETTINGS" ]]; then
  while IFS= read -r s; do info "settings: $s"; done <<< "$SETTINGS"
else
  info "no Vivado/Vitis settings64.sh under ${ROOTS[*]} (depth 5): find / -name settings64.sh 2>/dev/null"
fi
toolver() {  # name, version flag, settings script to source when not on PATH
  local name="$1" flag="$2" out=""
  if have "$name"; then out="$(timeout 120 "$name" "$flag" 2>/dev/null | grep -m1 -iE 'v?[0-9]{4}\.[0-9]|version')"
  else
    local s; s="$(grep -iE "/(${3})/" <<< "$SETTINGS" | head -1)"
    [[ -z "$s" ]] && s="$(head -1 <<< "$SETTINGS")"
    [[ -n "$s" ]] && out="$(bash -c "source '$s' >/dev/null 2>&1; command -v $name >/dev/null && timeout 120 $name $flag 2>/dev/null" | grep -m1 -iE 'v?[0-9]{4}\.[0-9]|version')"
  fi
  printf '%s' "$out"
}
for t in "vivado:-version:Vivado" "vitis:-version:Vitis" "v++:--version:Vitis" "aiecompiler:--version:Vitis"; do
  IFS=: read -r name flag dir <<< "$t"
  v="$(toolver "$name" "$flag" "$dir")"
  if [[ -n "$v" ]]; then ok "$name: $v"; else miss "$name not found (PATH or the settings above)" "source <install>/settings64.sh before building (Vivado for the XSA, Vitis for AIE/PL/xclbin)"; fi
done
if have petalinux-build; then ok "PetaLinux tools on PATH"; else
  P="$(for r in "${ROOTS[@]}"; do [[ -d "$r" ]] && find "$r" -maxdepth 5 -name settings.sh -path '*etalinux*' 2>/dev/null; done | head -1)"
  [[ -n "$P" ]] && info "PetaLinux tools: $P" || info "PetaLinux tools not found (only needed to build the board's Linux image)"
fi
if [[ -f /opt/xilinx/xrt/setup.sh ]]; then ok "XRT on the host: /opt/xilinx/xrt"; else info "no host XRT (/opt/xilinx/xrt): not needed for an embedded board, the board runs its own"; fi
[[ -n "${XILINXD_LICENSE_FILE:-}${LM_LICENSE_FILE:-}" ]] && info "licence variables: XILINXD_LICENSE_FILE=${XILINXD_LICENSE_FILE:-} LM_LICENSE_FILE=${LM_LICENSE_FILE:-}"
for d in "${PROJECT}" "$ROOT"; do
  [[ -z "$d" || ! -d "$d" ]] && continue
  X="$(find "$d" -maxdepth 6 \( -name '*.xpfm' -o -name '*.xsa' -o -name '*.xclbin' \) 2>/dev/null | head -12)"
  [[ -n "$X" ]] && while IFS= read -r f; do info "build artefact in $(basename "$d"): ${f#"$d"/}"; done <<< "$X"
done

# ------------------------------------------------------------------ board link
hdr "VE2302 board link (JTAG/UART over USB, Ethernet)"
if have lsusb; then
  U="$(lsusb 2>/dev/null | grep -Ei 'xilinx|03fd:|future technology|0403:|silicon lab|10c4:|digilent|trenz|cypress' || true)"
  if [[ -n "$U" ]]; then while IFS= read -r l; do ok "USB: $l"; done <<< "$U"
  else info "no JTAG/UART adapter on USB (Xilinx/FTDI/Silicon Labs) -- board not plugged in over USB?"; fi
else
  info "lsusb not installed (sudo apt install usbutils)"
fi
TTY="$(ls /dev/ttyUSB* /dev/ttyACM* 2>/dev/null | tr '\n' ' ')"
[[ -n "$TTY" ]] && info "serial ports: $TTY"
if id -nG 2>/dev/null | grep -qw dialout; then ok "user in group dialout (serial console)"
else warn "user not in group dialout: no access to the board's serial console" "sudo usermod -aG dialout $ME  (log in again)"; fi
RULES="$(ls /etc/udev/rules.d 2>/dev/null | grep -Ei 'xilinx|digilent|ftdi' | tr '\n' ' ')"
if [[ -n "$RULES" ]]; then ok "JTAG cable udev rules: $RULES"
elif [[ -n "$SETTINGS" ]]; then
  warn "no Xilinx/Digilent cable udev rules: the Vivado hardware server may not see the JTAG cable" \
       "sudo <Vivado>/data/xicom/cable_drivers/lin64/install_script/install_drivers/install_drivers"
fi
if have ip; then
  ip -br addr 2>/dev/null | awk '$1 != "lo" {printf "  [..]   net: %-16s %-8s %s\n", $1, $2, $3}'
fi
if [[ -n "$BOARD" ]]; then
  if ping -c 2 -W 2 "$BOARD" >/dev/null 2>&1; then ok "board $BOARD answers ping"
  else miss "board $BOARD does not answer ping" "check the cable, the board's IP (serial console: ip addr) and this host's address on that subnet"; fi
  for p in 22 "$BPORT"; do
    if timeout 3 bash -c "exec 3<>/dev/tcp/$BOARD/$p" 2>/dev/null; then ok "TCP $BOARD:$p open"
    else info "TCP $BOARD:$p closed$([[ $p == "$BPORT" ]] && echo ' (board service not running: board/deploy.sh <user>@<board> --start mock)')"; fi
  done
  if have ssh; then
    if timeout 10 ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new "$BUSER@$BOARD" true 2>/dev/null; then
      ok "ssh $BUSER@$BOARD (key login)"
      info "board: $(timeout 10 ssh -o BatchMode=yes "$BUSER@$BOARD" 'uname -r; python3 --version 2>&1; ls /opt/xilinx/xrt 2>/dev/null | head -1; cat /proc/device-tree/model 2>/dev/null' 2>/dev/null | tr '\0\n' '  ')"
    else
      warn "no key-based ssh to $BUSER@$BOARD" "ssh-copy-id $BUSER@$BOARD  (board/deploy.sh uses ssh and rsync)"
    fi
  fi
  if [[ -d "$ROOT/ros2_ws/src/splicev_hil" ]] && timeout 3 bash -c "exec 3<>/dev/tcp/$BOARD/$BPORT" 2>/dev/null; then
    PROBE="$(PYTHONPATH="$ROOT/ros2_ws/src/splicev_hil" timeout 60 python3 -m splicev_hil probe --host "$BOARD" --port "$BPORT" 2>/dev/null)"
    PROBE="$PROBE" python3 - <<'PY'
import json, os
try:
    d = json.loads(os.environ.get("PROBE", ""))
except ValueError:
    print("  [MISS] board service probe failed")
    raise SystemExit(0)
i, c = d.get("identity", {}), d.get("clock", {})
print("  [ok]   board service: runner %s (%s), healthy %s, %s %s, python %s"
      % (i.get("kind"), i.get("model_version"), i.get("healthy"), i.get("host"), i.get("machine"), i.get("python")))
if c:
    n = c.get("samples")
    print("  [..]   clock offset %.3f ms +- %.3f ms (%s samples)"
          % (c.get("offset_ns", 0) / 1e6, c.get("uncertainty_ns", 0) / 1e6, len(n) if isinstance(n, list) else n))
PY

  fi
fi

# ------------------------------------------------------------------ render test
if [[ $RENDER -eq 1 ]]; then
  hdr "Ogre2 render test (3 s, headless EGL)"
  if [[ -f /opt/ros/jazzy/setup.bash ]]; then
    T="$(mktemp -d)"
    cat > "$T/world.sdf" <<'SDF'
<?xml version="1.0"?>
<sdf version="1.9">
  <world name="doctor">
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <light type="directional" name="sun"><cast_shadows>true</cast_shadows><pose>0 0 10 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse><direction>-0.5 0.1 -0.9</direction></light>
    <model name="ground"><static>true</static><link name="l"><visual name="v"><geometry><plane><normal>0 0 1</normal>
      <size>60 60</size></plane></geometry></visual></link></model>
    <model name="box"><static>true</static><pose>6 0 0.5 0 0 0</pose><link name="l"><visual name="v"><geometry>
      <box><size>1 1 1</size></box></geometry></visual></link></model>
    <model name="cam"><static>true</static><pose>0 0 1.4 0 0 0</pose><link name="l">
      <sensor name="front" type="camera"><update_rate>30</update_rate><topic>doctor/front</topic><camera>
        <horizontal_fov>1.22</horizontal_fov><image><width>640</width><height>640</height></image>
        <clip><near>0.1</near><far>120</far></clip></camera></sensor></link></model>
  </world>
</sdf>
SDF
    START=$(date +%s.%N)
    bash -c "source /opt/ros/jazzy/setup.bash >/dev/null 2>&1; export GZ_PARTITION=doctor_$$; \
             timeout 90 gz sim -s -r --headless-rendering --iterations 3000 -v 3 '$T/world.sdf'" > "$T/gz.log" 2>&1
    RC=$?
    END=$(date +%s.%N)
    WALL="$(awk -v a="$START" -v b="$END" 'BEGIN {printf "%.1f", b - a}')"
    LOG="$HOME/.gz/rendering/ogre2.log"
    GLR="$(grep -m1 -E 'GL_RENDERER' "$LOG" 2>/dev/null | sed 's/.*GL_RENDERER *= *//')"
    GLV="$(grep -m1 -E 'GL_VERSION' "$LOG" 2>/dev/null | sed 's/.*GL_VERSION *= *//')"
    if [[ $RC -ne 0 ]]; then
      miss "gz sim exited with $RC (log: $T/gz.log)" "inspect $T/gz.log; with an NVIDIA GPU check the EGL vendor (see GPU)"
    elif grep -qiE 'llvmpipe|softpipe|software' <<< "$GLR"; then
      warn "Ogre2 rendered in software: $GLR (3 s simulated in $WALL s)" "load the GPU driver; on hybrid laptops export the EGL vendor variable shown under GPU"
    elif [[ -n "$GLR" ]]; then
      ok "Ogre2 rendered on: $GLR ($GLV); 3 s simulated in $WALL s"
    else
      info "rendered (3 s simulated in $WALL s); renderer not found in $LOG"
    fi
  else
    info "skipped: ROS 2 Jazzy / Gazebo not installed"
  fi
fi

# ------------------------------------------------------------------ summary
hdr "Next steps"
if [[ ${#NEXT[@]} -eq 0 ]]; then
  ok "nothing missing in what was checked"
else
  i=1
  while IFS= read -r n; do printf '  %d. %s\n' "$i" "$n"; i=$((i + 1)); done < <(printf '%s\n' "${NEXT[@]}" | awk '!seen[$0]++')
fi
exit 0
