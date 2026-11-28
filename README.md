# `granular_mujoco`: General-Purpose 3D Granular Physics & Soil Mechanics for MuJoCo

A reusable, robot-agnostic 3D Resistive Force Theory (RFT) & soil mechanics plugin and benchmarking suite for MuJoCo in Python. Load **any** MuJoCo MJCF/XML mechanism (primitives, articulated chains, vehicles, rotary drills, or STL meshes) and simulate, inspect, visualize, and benchmark its motion through dry sand or cohesive granular media.

## Package Structure

- `granular_mujoco/media.py` — `GranularMedium` dataclass (bulk density $\rho$, internal friction angle $\phi$, cohesion $c$, free-surface height $z_{\text{surface}}$, Rankine $K_p$, Coulomb wall friction $\mu_w$, Goldman/Li RFT parameters, and velocity regularization $v_{\text{reg}}$).
- `granular_mujoco/discretizer.py` — `SurfaceDiscretizer` automatically converting `box`, `cylinder`, `sphere`, `capsule`, `ellipsoid`, and `mesh` (STL) geoms into area-conserving local surface elements $(p_i, \hat{n}_i, dA_i)$, with body/geom include/exclude filters and `--ignore-noncolliding`.
- `granular_mujoco/rft_model.py` — Vectorized `GranularRFTModel` computing depth-dependent normal intrusion stress, Coulomb tangential friction, free-surface asymmetry & slip-wedge deflection, zero tension on receding faces ($v_i \cdot \hat{n}_i \le 0$), and `tanh(|v|/v_reg)` regularization.
- `granular_mujoco/granular_engine.py` — `GranularEngine` mapping `MjData` kinematics (`cvel`, `subtree_com`, `xipos`, `geom_xpos`, `geom_xmat`) into world wrenches applied via `data.xfrc_applied`, with semi-implicit backward-Euler damping stabilization (`implicit_damping=True`) to prevent explicit-step velocity-reversal spikes on stiff buried bodies.
- `granular_mujoco/controllers.py` — Generic `manual`, `const` (`--ctrl-value` / `--rpm`), `sine`, and `ramp` actuator controllers with `--actuators` subsetting.
- `granular_mujoco/inspector.py` — `inspect_model` & `format_inspection_report` for pre-flight body, geom, joint, actuator, bounding-box, and patch-density diagnostics.
- `granular_mujoco/runner.py` & `run_granular_sim.py` — Generic CLI & runner with a stationary world distance grid, green `START` marker, live trajectory trail, live distance/speed HUD (`--view` & `--record`), 3D force arrows (`--show-forces`), locomotion & COT benchmarking, 4-panel PNG auto-plotting (`--plot`), gravity override (`--gravity`), and offscreen video capture (`--record`).
- `models/` — Generic benchmark MJCF models (`flat_plate.xml`, `cylinder_probe.xml`, `wedge_plow.xml`, `articulated_swimmer.xml`) and burrowing robot XML/STL models.
- `tests/` — Terramechanics, literature sanity-check, and tooling validation suites (`test_granular_primitives.py`, `test_literature_sanity_checks.py`, `test_runner_and_tools.py`).
- `experiments/` — Burrowing robot v4.2 ablation and design-iteration scripts (`test_v4_2_fixes.py`, `test_v4_2_breakthrough.py`, `test_v4_2_winner.py`).
- `reports/` — Simulation outputs organized per run (`reports/v4_1/<run>/`, `reports/v4_2/<run>/`, `reports/validation/`), each bundling its video (`.mp4`), 4-panel plot (`_report.png`), and telemetry log (`_log.npz`).

## Quickstart

### Inspect Any Model Before Simulating

```bash
python run_granular_sim.py --model models/articulated_swimmer.xml --inspect
```

### Interactive 3D Viewer (with Live Force Arrows & Manual Sliders)

```bash
# Manual slider mode (default in --view): drag MuJoCo's Control sliders live
python run_granular_sim.py --model models/articulated_swimmer.xml --view --depth 0.10 --show-forces

# Sinusoidal traveling-wave gait with live force vectors
python run_granular_sim.py --model models/articulated_swimmer.xml --view --depth 0.10 --ctrl-mode sine --sin-amp 0.55 --sin-freq 1.5 --show-forces
```

### Headless Benchmarking, Plotting & Video Recording

```bash
python run_granular_sim.py --model models/articulated_swimmer.xml --headless --ctrl-mode sine --sin-amp 0.55 --sin-freq 1.5 --gravity 0 --depth 0.10 --duration 3.0 --output swimmer.npz --plot swimmer_summary.png --record swimmer.mp4 --show-forces
```

### Validation Tests

```bash
pytest -v
python tests/test_granular_primitives.py --plot
python tests/test_literature_sanity_checks.py
```

## Literature Validation & Sanity Checks

Beyond qualitative unit tests, `test_literature_sanity_checks.py` verifies `granular_mujoco` quantitatively against published granular terramechanics benchmarks and small-timestep reference integration:

| Benchmark | Published Reference | Measured Simulator Output | Status |
|---|---|---|---|
| **1. Vertical & Horizontal Stress Gradients** (`3.8 × 2.5 cm` plate at `5 cm` depth) | [Li, Zhang, & Goldman (*Science*, 2013)](https://arxiv.org/pdf/1303.7065) / Goldman Lab: glass beads $\alpha_z \approx 250\ \text{kN/m}^3$ | `glass_beads`: $\alpha_z = 268.3\ \text{kN/m}^3$ (`+7%`), $\alpha_x = 83.8\ \text{kN/m}^3$<br>`dry_sand`: $\alpha_z = 423.8\ \text{kN/m}^3$, $\alpha_x = 132.4\ \text{kN/m}^3$<br>`dense_sand`: $\alpha_z = 899.8\ \text{kN/m}^3$, $\alpha_x = 281.2\ \text{kN/m}^3$ | **PASS** |
| **2. Vertical Cylinder $H^2$ Drag Law** ($F_D = \eta \rho g d H^2$, $H = 3\text{–}12\ \text{cm}$) | [Albert et al. (*PRL*, 1999)](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.82.205): quadratic in $H$, depth-invariant $\eta$ | $R^2 = 1.00000$ vs. $H^2$<br>$\eta = 2.97$ (`glass_beads`), $\eta = 4.06$ (`dry_sand`) | **PASS** |
| **3. Drag-Induced Lift on Horizontal Cylinder** | [Ding, Gravish, & Goldman (*PRL*, 2011)](https://arxiv.org/pdf/1011.3861): symmetric cylinder produces net upward lift ($F_L > 0$) | `glass_beads`: `Lift/Drag = +0.174`<br>`dry_sand`: `Lift/Drag = +0.230` | **PASS** |
| **4. Rotating `20 mm` Plate Speed Independence** ($\omega \in \{0.5, 1.0, 2.0\}\ \text{rad/s}$) | [RFT-SiM (arXiv:2606.19504, 2026)](https://arxiv.org/html/2606.19504): quasi-static torque independent of speed | `0.5039 / 0.5039 / 0.5039 N·m` (strictly velocity-independent) | **PASS** |
| **5. Implicit (`dt = 2 ms`) vs. Explicit Ref (`dt = 0.05 ms`)** | Numerical convergence & static bearing check on buried multi-body mechanisms | `mean_Fz` matches total weight (`mg` = `2.60 N`) with zero upward ejection; eliminates explicit force spikes (`5.2 N` vs. `222.8 N` on buried plate+flap, `18.5 N` vs. `70.1 N` at `0.2 ms` on `burrowing_robot_v4_1.xml`) | **PASS** |

### Known Modeling Caveats

- **Hollow 3D-printed STL meshes:** `SurfaceDiscretizer` discretizes all triangles in a mesh geom; hollow printed shells therefore include interior cavity faces (~35–40% extra area on hollow fairings) unless a watertight outer-shell proxy mesh is used for RFT.
- **MuJoCo convex-hull mesh inertia:** MuJoCo computes default mesh mass from each STL's solid convex hull. Overlapping hollow shells (e.g., fairing + internal gearbox case) should specify explicit `mass` attributes from CAD/slicer weights rather than relying on default `density`.
- **Constraint coupling in semi-implicit damping:** `_stabilize_wrenches` solves `(M_eff + dt * D_rft) dqdot = dt * (f_other + tau_raw)` without MuJoCo's equality-constraint Jacobians (`qfrc_constraint`), which can leave minor high-frequency lateral force ripple on tightly constrained closed-loop linkages while remaining numerically stable.

---
## Folder Layout (post‑reorganization)
```
├── granular_mujoco/          # Core physics/RFT package
├── models/                   # MJCF XML & STL models
├── tests/                    # Validation suites (pytest)
├── experiments/              # Burrowing‑robot design‑iteration scripts
├── reports/                  # Simulation outputs, grouped per run
│   ├── validation/           # Benchmark plot(s)
│   ├── v4_1/                 # Baseline & variant runs for v4.1
│   └── v4_2/                 # Ablation & breakthrough runs for v4.2
├── run_granular_sim.py       # CLI entry‑point
├── pyproject.toml
├── README.md
└── .gitignore
```
All test scripts now live under `tests/` and experiment scripts under `experiments/`.  The `reports/` tree mirrors the original flat layout but groups each run’s video (`.mp4`), 4‑panel plot (`_report.png`), and telemetry log (`_log.npz`) inside its own folder.

---
## Running Experiments & Accessing Reports
- **Run an experiment** (e.g., the v4.2 ablation suite):
  ```bash
  python experiments/test_v4_2_fixes.py
  ```
  The script automatically writes its outputs to `reports/v4_2/<run_name>/`.

- **Inspect a specific run** after execution, e.g.:
  ```bash
  explorer reports/v4_2/v4_2_I_thin3mm_inphase
  ```
  You will find:
  * `v4_2_I_thin3mm_inphase.mp4` – high‑resolution video of the simulation
  * `v4_2_I_thin3mm_inphase_report.png` – 4‑panel engineering summary
  * `v4_2_I_thin3mm_inphase_log.npz` – raw telemetry data (loadable with `np.load`)

- **Headless benchmarking** remains unchanged; the CLI still supports `--headless`, `--plot`, and `--record` flags, with outputs landing in the appropriate `reports/` sub‑folder.

---
## Quick Reference for Common Commands
```bash
# Model inspection (no simulation)
python run_granular_sim.py --model models/articulated_swimmer.xml --inspect

# Interactive viewer with force arrows
python run_granular_sim.py --model models/articulated_swimmer.xml --view --depth 0.10 --show-forces

# Headless run with video & plot (outputs to reports/…)
python run_granular_sim.py \
    --model models/articulated_swimmer.xml \
    --headless --ctrl-mode sine --sin-amp 0.55 --sin-freq 1.5 \
    --gravity 0 --depth 0.10 --duration 3.0 \
    --record --plot

# Run the full test suite
pytest -v
```

---
## Reference Documentation
The rest of this README (package description, literature validation, known modeling caveats) remains unchanged.

