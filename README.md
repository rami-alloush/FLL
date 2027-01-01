# 🤖 FIRST LEGO League (FLL) SPIKE Prime Coaching Hub

Welcome to your central management repository for coaching FIRST LEGO League (FLL) Challenge using the LEGO SPIKE Prime set.

---

## 📁 Repository Structure

```text
FLL/
├── README.md                      # Central hub navigation & quick links
├── launch_sim.sh                  # One-command interactive 3D BIOGLOW simulator launcher
├── FLL-BIOGLOW-Simulator.desktop  # Linux desktop shortcut & drag-and-drop .llsp3 target
├── sim/                           # 3D MuJoCo BIOGLOW physics simulator, .llsp3 runtime, CAD importer & match runner
├── apps/                          # Interactive web apps for the team
│   ├── lego-parts-quiz/           # LEGO parts quiz (10-question rounds, score tracking)
│   ├── concept-quiz/              # FLL build concepts quiz (spatial orientation, Technic parts)
│   └── student-introductions/     # Student introduction app
├── docs/
│   ├── coach_handbook.md          # FLL Coaching rules, 4 Pillars & SPIKE Prime best practices
│   ├── season_timeline.md         # Season roadmap (Build, Code, Project, Tournament)
│   └── fll-founders-challenge-bioglow-EN.pdf  # Season challenge document
├── robot/                         # SPIKE Prime robot programs (.llsp3) & PD lessons
├── reference/                     # Building instructions PDFs & element overview
├── assets/elements/               # Curated SPIKE Prime element images
├── tools/                         # Element extraction & processing scripts (Python)
├── sessions/
│   ├── meeting_01_meet_and_greet.md # Detailed lesson plan & agenda for Meet & Greet
│   ├── Challenge_BIOGLOW_Session_*.pptx # Season session decks
│   └── templates/
│       └── session_template.md    # Template for future weekly team sessions
└── slides/
    ├── generate_meet_and_greet.js # Editable PowerPoint generator (PptxGenJS)
    ├── meet_and_greet_editable.pptx # Generated editable presentation
    ├── meet_and_greet.html        # Interactive modern slide presentation app
    └── meet_and_greet.md          # Legacy Markdown slide source deck
```

---

## 🚀 Quick Links

- **[FLL BIOGLOW 3D Physics Simulator Guide](sim/README.md)** — full launcher guide, keyboard/mouse controls, attachments, CLI commands, & match runner.
- **[Meet & Greet Editable PowerPoint](slides/meet_and_greet_editable.pptx)** — generated with PptxGenJS; text, shapes, and cards are editable in PowerPoint.
- **[Meet & Greet PowerPoint Generator](slides/generate_meet_and_greet.js)** — run `npm run generate:slides` to recreate the deck.
- **[Meet & Greet Slides (Interactive HTML Presentation)](slides/meet_and_greet.html)**
- **[Meet & Greet Markdown Deck](slides/meet_and_greet.md)**
- **[Meeting 1 Detailed Agenda & Lesson Plan](sessions/meeting_01_meet_and_greet.md)**
- **[FLL Coach Handbook & 4 Pillars Guide](docs/coach_handbook.md)**
- **[Season Timeline & Milestone Tracker](docs/season_timeline.md)**

---

## 🎮 3D BIOGLOW Physics Simulator & SPIKE Prime Launcher

**Prerequisites:** [`uv`](https://docs.astral.sh/uv/) (Python 3.12 and all simulator dependencies are managed automatically inside `sim/`).

### Three Easy Ways to Launch

1. **One-command script (from repo root):**
   ```bash
   ./launch_sim.sh
   # Or preload a SPIKE Prime program (press Enter to run after positioning):
   ./launch_sim.sh "robot/Scrimmage 3.llsp3"
   ```
2. **Linux desktop shortcut:** Double-click [`FLL-BIOGLOW-Simulator.desktop`](FLL-BIOGLOW-Simulator.desktop), or **drag & drop any `.llsp3` file onto the icon**.
3. **VS Code task:** Run **Terminal → Run Task… → `FLL: Launch Interactive Simulator (Drag & Drop .llsp3)`**.

### Quick Workflow (Students & Coaches)

1. **Launch the 3D field** with `./launch_sim.sh`.
2. **Manually place & aim the robot** (keeps all mission pieces untouched):
   - **`Ctrl + Left-Drag`** to move `(X, Y)` on the mat, **`Ctrl + Right-Drag`** to aim heading
   - **`Ctrl + Scroll`** or **`,` / `.`** to rotate (`Shift` for `1°` steps)
   - **`1` / `2`** to snap to the Left / Right Launch Area
   - **`WASD` / Arrows** to drive manually (**`Q`/`E`** Port C, **`Z`/`C`** Port D), **`Alt + Drag`** to hand-poke 3D mission parts, **`K`** to hot-swap attachments live, **`X`** to show contact force arrows
3. **Load & run your SPIKE App `.llsp3` code:**
   - **Drag & drop** any `.llsp3` file straight onto the 3D window (runs immediately; hold **`Shift`** while dropping to load without running), or press **`F`** to browse / **`N`** to cycle `robot/*.llsp3`.
   - Press **`Enter`** to start/stop execution — the simulator **live-reloads saved edits from SPIKE App** on every `Enter` and zeroes encoders & IMU yaw at your manual pose.
4. **Iterate & pit-stop:** Press **`B`** to return *only the robot* to your saved launch pose (keeping solved missions), or **`R`** to reset the entire field + robot back to your saved launch pose.

See **[sim/README.md](sim/README.md)** for the full keyboard/mouse controls tables, swappable attachments, headless/overlay runs, 2.5-minute multi-launch matches, Monte Carlo sweeps, CAD import, and hardware calibration.

---

## 🏆 The 4 Pillars of FLL Challenge

1. **Core Values**: *Discovery, Innovation, Impact, Inclusion, Teamwork, Fun* + *Gracious Professionalism®* & *Coopertition®*.
2. **Robot Game**: Building & programming autonomous SPIKE Prime robots for 2.5-minute matches.
3. **Robot Design**: Engineering process, mechanical stability, code modularity, and strategy presentation.
4. **Innovation Project**: Researching a real-world problem aligned with the season theme, developing an innovative solution, and sharing it with experts and the community.

---

## 🔑 Golden Rule of Coaching
> **"The kids do the work!"**
> As a coach, your role is to facilitate, inspire, manage logistics, and ask guiding questions—never to build or program for the team.
