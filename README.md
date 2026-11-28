# `granular_mujoco`: General-Purpose 3D Granular Physics & Soil Mechanics for MuJoCo

A reusable, robot-agnostic 3D Resistive Force Theory (RFT) & soil mechanics plugin and benchmarking suite for MuJoCo in Python. Load **any** MuJoCo MJCF/XML mechanism (primitives, articulated chains, vehicles, rotary drills, or STL meshes) and simulate, inspect, visualize, and benchmark its motion through dry sand or cohesive granular media.

## Package Structure

- `granular_mujoco/media.py` — `GranularMedium` dataclass (bulk density $\rho$, internal friction angle $\phi$, cohesion $c$, free-surface height $z_{\text{surface}}$, Rankine $K_p$, Coulomb wall friction $\mu_w$, Goldman/Li RFT parameters, and velocity regularization $v_{\text{reg}}$).
- `granular_mujoco/discretizer.py` — `SurfaceDiscretizer` automatically converting `box`, `cylinder`, `sphere`, `capsule`, `ellipsoid`, and `mesh` (STL) geoms into area-conserving local surface elements $(p_i, \hat{n}_i, dA_i)$, with body/geom include/exclude filters and `--ignore-noncolliding`.
- `granular_mujoco/rft_model.py` — Vectorized `GranularRFTModel` computing depth-dependent normal intrusion stress, Coulomb tangential friction, free-surface asymmetry & slip-wedge deflection, zero tension on receding faces ($v_i \cdot \hat{n}_i \le 0$), and `tanh(|v|/v_reg)` regularization.
- `granular_mujoco/granular_engine.py` — `GranularEngine` mapping `MjData` kinematics (`cvel`, `subtree_com`, `xipos`, `geom_xpos`, `geom_xmat`) into world wrenches applied via `data.xfrc_applied`.
- `granular_mujoco/controllers.py` — Generic `manual`, `const` (`--ctrl-value` / `--rpm`), `sine`, and `ramp` actuator controllers with `--actuators` subsetting.
- `granular_mujoco/inspector.py` — `inspect_model` & `format_inspection_report` for pre-flight body, geom, joint, actuator, bounding-box, and patch-density diagnostics.
- `granular_mujoco/runner.py` & `run_granular_sim.py` — Generic CLI & runner with a stationary world distance grid, green `START` marker, live trajectory trail, live distance/speed HUD (`--view` & `--record`), 3D force arrows (`--show-forces`), locomotion & COT benchmarking, 4-panel PNG auto-plotting (`--plot`), gravity override (`--gravity`), and offscreen video capture (`--record`).
- `models/` — Generic benchmark MJCF models (`flat_plate.xml`, `cylinder_probe.xml`, `wedge_plow.xml`, `articulated_swimmer.xml`).
- `test_granular_primitives.py` & `test_runner_and_tools.py` — Terramechanics & tooling validation suites.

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
pytest test_granular_primitives.py test_runner_and_tools.py -v
python test_granular_primitives.py --plot
```
