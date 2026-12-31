# FLL BIOGLOW Studio-Grade 3D Physics Simulator (`sim/`)

Studio-rendered 3D MuJoCo physics simulator for **FIRST LEGO League BIOGLOW™ (2026–2027)** featuring the stud-accurate **SPIKE Prime Expansion Set (45681) Advanced Driving Base**, all **15 brick-accurate LDraw BIOGLOW mission models** with coupled gears/linkages/tendons, live **5×5 Hub LED matrix**, true DC motor & ultrasonic/optical sensor physics, direct **SPIKE App 3 Word Blocks (`.llsp3`)** execution, and a **2.5-minute Full Match multi-launch runner**.

## Quick Start

```bash
cd /home/rami/Work/FLL

# One-command interactive launcher (supports drag & drop .llsp3 + manual robot positioning!)
./launch_sim.sh
# Or preload a program (press Enter to run after positioning the robot):
./launch_sim.sh "robot/Scrimmage 3.llsp3"

cd /home/rami/Work/FLL/sim

# Launch the interactive workbench directly via uv
uv run fll-sim launch --attachment adb_dozer_blade --missions all

# Drive the robot interactively with keyboard controls (WASD/Arrows, Q/E Port C, Z/C Port D)
uv run fll-sim drive --attachment adb_dozer_blade --missions all

# Watch Scrimmage 3 (Move To L2) in studio 3D viewer with 4K shadows, live 5x5 LEDs & 3D trail
uv run fll-sim run "../robot/Scrimmage 3.llsp3" \
  --attachment adb_dozer_blade --missions all --x 0.35 --y 0.22 --heading -90

# Run a 2.5-minute multi-launch FLL match (swapping attachments & persisting mission state!)
uv run fll-sim match assets/matches/sample_bioglow_match.yaml --overlay match_paths.png

# Run 24-run Monte Carlo robustness sweep with randomized M04 referee layout & docks
uv run fll-sim batch ../robot/Scrimmage_3_PD.llsp3 \
  --runs 24 --workers 12 --randomize-m04 --randomize-docks \
  --overlay batch_cloud.png --x 0.35 --y 0.22 --heading -90

# Import a BrickLink Studio (.io / .mpd) or STL/OBJ attachment via CoACD
uv run fll-sim import-cad my_attachment.io --name my_claw --port-map "arm=C,bumper=none"

# Run 6-test hardware calibration suite & fit calibrated robot YAML from real-table measurements
uv run fll-sim calibrate --fit --straight-cm 100.0 --turn-360-deg 360.0 \
  --out assets/robots/team_robot_cal.yaml

# Run full automated test suite
uv run pytest
```

### Interactive Workbench Controls (`./launch_sim.sh` / `uv run fll-sim launch`)

- **Load & Run SPIKE Code (`.llsp3`)**: Drag and drop any `.llsp3` file onto the 3D window (loads & runs immediately; hold `Shift` while dropping to load without running), or press **`F`** to browse, **`N`** to cycle `robot/*.llsp3`, **`Tab`** to pick `whenProgramStarts` or a My Block, and **`Enter`** to start/stop.
- **Manual Robot Positioning** (preserves all mission states): Drive with **`WASD` / Arrows** (**`Q`/`E`** Port C, **`Z`/`C`** Port D, **`Shift`** precision), **`Ctrl + Left-Drag`** to place `(X, Y)` on the mat, **`Ctrl + Right-Drag`** to aim heading, **`Ctrl + Scroll`** or **`,` / `.`** to rotate (`Shift` for 1° steps), **`1` / `2`** to snap to Left/Right Launch Area.
- **Start / Pit-Stop / Reset**: **`M`** saves current pose as start, **`B`** returns only the robot to saved start (keeps solved missions), and **`R`** resets all missions back to saved start. Pressing any drive/arm key while code is running overrides into manual control.

## Visual models & simulation limitations

Without `--attachment`, the robot is a bare SPIKE Prime Advanced Driving Base.
Ports C and D turn the two 28-tooth gears. The old projecting arms no longer
contact the field, so the chassis can approach a wall more closely. Use
`--attachment` to fit a tool; its actuators then replace the gear drives.

The robot and all 15 missions use community LDraw reconstructions based on the
official instructions, not CAD supplied or endorsed by FIRST or LEGO. The meshes
load locally. To rebuild them from the pinned sources, run
`python tools/build_reference_models.py` from `sim/`. See
[model credits](assets/ldraw_cache/builds/ATTRIBUTION.md).

The simulator still approximates mission contacts and hinge axes. The ultrasonic
sensor measures the collision shapes, not individual studs or decorative parts.
