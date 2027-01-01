# FLL BIOGLOW Studio-Grade 3D Physics Simulator (`sim/`)

3D MuJoCo physics simulator for **FIRST LEGO League BIOGLOW™ (2026–2027)** featuring:

- **SPIKE Prime Expansion Set (45681) Advanced Driving Base** with part-by-part LDraw geometry, calibrated chassis colliders, and live **5×5 Hub LED matrix**.
- **All 15 BIOGLOW mission models** reconstructed part-by-part with official mat orientations, pin-connected M01 serial linkage, M02 live flexible green hoses (attached to seeds 2 & 3, untethered seed 1), heavy full-envelope non-sinking seeds, M06 leafcutter cam bounce/ejection, and complete official bonus + No-Equipment Constraint scoring.
- **Direct SPIKE App 3 Word Blocks (`.llsp3`) execution** with closed-loop DC motor torque-speed curves, backlash, stall detection, 7-ray ultrasonic cone, and optical color/reflection sensor physics.
- **Interactive drag-and-drop launcher & manual robot positioning workbench** (`./launch_sim.sh` / `fll-sim launch`).
- **2.5-minute multi-launch Match Runner** persisting mission states across attachment swaps, **Monte Carlo batch sweeps**, **CoACD CAD importer** (`.io`, `.mpd`, `.stl`, `.obj`, `.glb`), and **6-test hardware calibration**.

---

## Setup & Launching the Interactive Workbench

**Prerequisites:** [`uv`](https://docs.astral.sh/uv/) (automatically provisions Python 3.12 and dependencies from `pyproject.toml` / `uv.lock`).

### From the Repository Root

```bash
# Launch empty interactive 3D field (drag & drop any .llsp3 onto the window!)
./launch_sim.sh

# Preload a SPIKE Prime program (adjust robot position, then press Enter to run)
./launch_sim.sh "robot/Scrimmage 3.llsp3"

# Pass any CLI options (e.g. swap attachment or filter missions)
./launch_sim.sh --attachment dual_fork_lifter --missions M01,M02,M03
```

You can also double-click **[`../FLL-BIOGLOW-Simulator.desktop`](../FLL-BIOGLOW-Simulator.desktop)** (or drag & drop an `.llsp3` file straight onto the desktop icon), or run the VS Code task **`FLL: Launch Interactive Simulator (Drag & Drop .llsp3)`**.

### From `sim/`

```bash
uv run fll-sim launch --attachment adb_dozer_blade --missions all
```

---

## Step-by-Step Workflow: Manual Robot Positioning → Run SPIKE Code (`.llsp3`)

1. **Position & aim the robot manually:**
   - Drag the robot on the mat with **`Ctrl + Left-Drag`**, aim its heading with **`Ctrl + Right-Drag`**, fine-rotate with **`Ctrl + Scroll`** or **`,` / `.`** (hold **`Shift`** for `1°` steps), snap to Left/Right Launch Area with **`1` / `2`**, or drive manually with **`WASD` / Arrows**.
   - Manual repositioning **never disturbs mission models or loose field pieces**. A translucent green pad and arrow on the mat mark your saved launch pose.
2. **Load your `.llsp3` program:**
   - **Drag & drop** any `.llsp3` file onto the 3D window (starts running immediately; hold **`Shift`** while dropping to **preload without auto-starting**).
   - Or press **`F`** to open the native file browser, **`N`** to cycle through `robot/*.llsp3`, and **`Tab`** to pick `whenProgramStarts` or any My Block inside the file.
3. **Run & live-reload:**
   - Press **`Enter`** to start or stop execution. Whenever you start, the simulator automatically **reloads the `.llsp3` from disk** (so edits saved in LEGO SPIKE App take effect immediately), saves your current pose as the launch spot, and **zeroes motor encoders & IMU yaw** at your robot's exact manual position and heading.
   - Pressing any drive or attachment key while code is running immediately overrides into manual control.
4. **Pit-stop vs. full reset:**
   - **`B`** returns **only the robot** to the saved green launch marker (preserving all solved/moved missions for testing a second launch).
   - **`R`** (or **`Backspace`**) resets **all missions and the robot** back to your saved launch marker.

---

## Keyboard & Mouse Controls Reference

### SPIKE Code (`.llsp3`) Execution

| Input | Action |
| :--- | :--- |
| **Drag & Drop `.llsp3`** | Load & run immediately onto the 3D window |
| **`Shift` + Drag & Drop `.llsp3`** | Preload `.llsp3` without auto-starting |
| **`Enter`** | Start / Stop loaded SPIKE program (reloads from disk on start) |
| **`F`** | Open native `.llsp3` file browser |
| **`N`** | Cycle through discovered `robot/*.llsp3` files |
| **`Tab`** | Cycle entry point (`whenProgramStarts` or My Blocks) |

### Manual Robot Positioning & Launch Setup

| Input | Action |
| :--- | :--- |
| **`Ctrl` + Left-Drag** | Move robot `(X, Y)` directly on the mat (preserves missions) |
| **`Ctrl` + Right-Drag** | Aim robot heading toward the cursor |
| **`Alt` + Left / Right-Drag** | Poke (translate force) / twist (torque) any 3D mission part, seed, or lever |
| **`Ctrl` + Scroll** or **`,` / `.`** | Rotate heading `±5°` |
| **`Shift` + `Ctrl` + Scroll** or **`Shift` + `,` / `.`** | Fine-rotate heading `±1°` |
| **`1` / `2`** | Snap robot to Left / Right Launch Area |
| **`M`** | Save current robot pose as the green start marker |
| **`B`** | Return only the robot to saved start pose (keeps missions) |
| **`K`** / **`Shift` + `K`** | Hot-swap robot attachment live (preserves all mission states & pose) |
| **`R`** or **`Backspace`** | Reset all missions & robot to saved start pose |

### Manual Driving, Attachments & Camera / HUD

| Input | Action |
| :--- | :--- |
| **`W` / `S`** or **Up / Down** | Drive forward / reverse |
| **`A` / `D`** or **Left / Right** | Steer left / right |
| **`Q` / `E`** (or **`U` / `J`**) | Port C attachment motor up / down (holds position on release) |
| **`Z` / `C`** (or **`O` / `L`**) | Port D attachment motor up / down (holds position on release) |
| **`Shift` (hold)** | Precision slow mode (40% speed) |
| **`-` / `=`** (or **`[` / `]`**) | Adjust drive speed `−10%` / `+10%` |
| **`Space`** | Pause / Resume physics |
| **`V`** | Cycle camera presets (`overview`, `chase`, `follow`, `top`) |
| **`G`** | Toggle collision hull overlay |
| **`X`** | Toggle live contact points & contact-force arrows |
| **`T` / `H` / `P`** | Toggle 3D trail / toggle controls HUD / print live scorecard |
| **Mouse Drag / Right-Drag / Scroll** | Orbit / pan / zoom camera |
| **`Esc`** | Quit |

---

## Swappable Attachments & Field Options

Pass these options to `./launch_sim.sh`, `uv run fll-sim launch`, `drive`, `run`, or `batch`:

- **`--attachment`**: `adb_dozer_blade` (default), `dual_fork_lifter`, `wide_plow_sweeper`, `loop_hook_spear`, `seed_collector_tray`, `default` (bare ADB with spinning 28T Port C/D gears), or a path to an imported attachment YAML. Press **`K`** (`Shift+K`) in `launch`/`drive` to hot-swap attachments live.
- **`--missions`**: `all` (default), `none`, or comma-separated list (e.g. `M01,M02,M07,M13,M14`).
- **`--docks`**: Interchangeable dock assignment, e.g. `M13=mine,M14=farm,M15=city`.
- **`--m04-layout`**: Referee randomization slot for M04 Lucky Leaves (`0` = west, `1` = center, `2` = east).
- **`--x`, `--y`, `--heading`**: Initial robot pose (meters and CW degrees from `+X`).
- **`--llsp3`, `--proc`, `--auto-run`**: Preload a file/My Block (or run immediately on window open).

---

## CLI Subcommands Reference

All commands run from `sim/`:

```bash
# Interactive launcher / workbench (drag & drop .llsp3 + manual robot positioning)
uv run fll-sim launch [file.llsp3] [--attachment adb_dozer_blade] [--missions all] [--auto-run]

# Interactive keyboard drive mode (also supports --llsp3, --proc, --auto-run)
uv run fll-sim drive --attachment adb_dozer_blade --missions all

# Run a single .llsp3 file directly in the 3D viewer (or --headless)
uv run fll-sim run "../robot/Scrimmage 3.llsp3" \
  --attachment adb_dozer_blade --missions all --x 0.35 --y 0.22 --heading -90

# Run a 2.5-minute multi-launch FLL match (swapping attachments & persisting mission state)
uv run fll-sim match assets/matches/sample_bioglow_match.yaml --overlay match_paths.png

# Run parallel Monte Carlo robustness sweep with randomized M04 layout & docks
uv run fll-sim batch ../robot/Scrimmage_3_PD.llsp3 \
  --runs 24 --workers 12 --randomize-m04 --randomize-docks \
  --overlay batch_cloud.png --x 0.35 --y 0.22 --heading -90

# Convert BrickLink Studio (.io / .mpd / .ldr) or STL/OBJ/GLB attachments via CoACD
uv run fll-sim import-cad my_attachment.io --name my_claw --port-map "arm=C,bumper=none"

# Run 6-test hardware calibration suite & fit robot YAML from real-table measurements
uv run fll-sim calibrate --fit --straight-cm 100.0 --turn-360-deg 360.0 \
  --out assets/robots/team_robot_cal.yaml

# Inspect opcodes, variables, and My Blocks inside an .llsp3 project
uv run fll-sim inspect "../robot/Scrimmage 3.llsp3"
```

---

## Running Tests

```bash
cd sim
uv run pytest -v
```

---

## Visual Models & Simulation Limitations

Without `--attachment`, the robot is a bare SPIKE Prime Advanced Driving Base where Ports C and D turn the two 28-tooth gears. Use `--attachment` to mount a tool; its actuators then replace the gear drives.

The robot and all 15 missions use community LDraw reconstructions based on the official instructions, not CAD supplied or endorsed by FIRST or LEGO. The baked `.msh` meshes load locally; to rebuild them from the pinned sources, run `uv run python tools/build_reference_models.py` from `sim/`. See [model credits](assets/ldraw_cache/builds/ATTRIBUTION.md).

The simulator approximates mission contacts and hinge axes; the ultrasonic sensor raycasts the calibrated collision shapes rather than individual decorative studs.
