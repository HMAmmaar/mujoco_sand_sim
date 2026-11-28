# `granular_mujoco`: General-Purpose 3D Granular Physics & Soil Mechanics for MuJoCo

A reusable, robot-agnostic 3D Resistive Force Theory (RFT) & soil mechanics plugin and benchmarking suite for MuJoCo in Python. Load **any** MuJoCo MJCF/XML mechanism (primitives, articulated chains, vehicles, rotary drills, or STL meshes) and simulate, inspect, visualize, and benchmark its motion through dry sand or cohesive granular media.

---

## Package & Folder Structure

```text
mujoco_sand_sim/
├── granular_mujoco/                  # Core 3D Granular RFT physics & simulation package
│   ├── media.py                      # GranularMedium presets (glass beads, loose/dry/dense sand)
│   ├── discretizer.py                # SurfaceDiscretizer (box, cylinder, sphere, capsule, ellipsoid, STL)
│   ├── rft_model.py                  # Vectorized GranularRFTModel (depth stress, Coulomb friction, tanh reg.)
│   ├── granular_engine.py            # GranularEngine + KKT equality-constrained implicit damping solve
│   ├── controllers.py                # Generic manual, const (--ctrl-value / --rpm), sine, ramp controllers
│   ├── inspector.py                  # Pre-flight body/geom/joint/actuator & patch-density diagnostics
│   └── runner.py                     # CLI runner, 3D force arrows, HUD, 4-panel PNG plot & MP4 recorder
├── models/
│   ├── flat_plate.xml                # Generic benchmark primitives
│   ├── cylinder_probe.xml
│   ├── wedge_plow.xml
│   ├── articulated_swimmer.xml
│   ├── v4_1/                         # 20 chronological v4.1 -> v4.2 design iterations (v4.1.0 .. v4.1.19)
│   │   └── v4.1.<n>_<desc>/          # Self-contained: .xml, (.stl), .mp4, _report.png, _log.npz, notes.txt
│   └── v4_2/                         # Real Fusion 360 v4.2 CAD validations (v4.2.0 .. v4.2.1)
│       └── v4.2.<n>_<desc>/          # Self-contained: .xml, (.stl), .mp4, _report.png, _log.npz, notes.txt
├── tests/                            # Terramechanics, literature sanity-check & tooling pytest suites
├── experiments/                      # Ablation & CAD-iteration runner scripts
├── reports/
│   └── validation/                   # Generic RFT benchmark validation plots
├── SIMULATION_CHANGELOG.md           # Full chronological metrics table & iteration reference
├── run_granular_sim.py               # Generic CLI entry-point
├── pyproject.toml
└── .gitignore
```

Every burrowing-robot iteration folder inside [`models/v4_1/`](models/v4_1/) and [`models/v4_2/`](models/v4_2/) is completely self-contained and bundles:
- `<tag>.xml` (plus any custom `.stl` geometry introduced in that iteration)
- `<tag>.mp4` (3D simulation video, when recorded)
- `<tag>_report.png` (4-panel telemetry summary plot, when recorded)
- `<tag>_log.npz` (raw MuJoCo/RFT time-series telemetry log, git-ignored locally)
- `notes.txt` (changes from previous iteration and engineering thought process)

---

## Burrowing Robot Version History (`v4.1.0` → `v4.2.1`)

Full numerical metrics for all 22 runs (4.0 s at `60 mm` burial depth, `patch_size = 0.02 m`, `--ignore-noncolliding`) are recorded in [`SIMULATION_CHANGELOG.md`](SIMULATION_CHANGELOG.md). Below is the design evolution across all 7 phases:

### Phase 1 — Establishing the Baseline & Crank Direction (`v4.1.0` – `v4.1.2`)
Because Hoeken's 4-bar linkage has an asymmetric cycle (`~197°` slow inner sweep vs. `~163°` fast outer sweep), spinning `+60 RPM` vs. `-60 RPM` swaps which half-cycle is slow (high-thrust) and which is fast (recovery):
- **`v4.1.0`** (`-60 RPM`, `2.0 s`, pre-KKT): Untouched `v4.1` STLs (`14.8 mm` thick `Paddle_Flap`, bulky `Paddle_Base`, blunt fairing, `0°` in-phase) — `+1.95 mm`, `1.257 N·m` startup spike.
- **`v4.1.1`** (`+60 RPM`, `4.0 s`, pre-KKT): Power stroke on the longer, slower inner sweep — `+1.45 mm`, `0.531 N·m` peak.
- **`v4.1.2`** (`-60 RPM`, `4.0 s`, pre-KKT): Fair 4.0 s baseline comparison — `-1.42 mm` backwards, `0.532 N·m` peak.
- **Takeaway:** `+60 RPM` beat `-60 RPM`, motivating an investigation into why net progress was still small.

### Phase 2 — Flipping the Flap Stop & Testing a Sandfish Snout (`v4.1.3` – `v4.1.5`)
- **`v4.1.3`**: Flipped flap stop to `[0.0, +1.45] rad` (`k=0`) to lock open on the fast `-60 RPM` outer stroke — `-1.14 mm`.
- **`v4.1.4`**: Replaced bulky `Paddle_Base` with a slim `6 mm` clevis + `1.25×` `Paddle_Flap` X-span — `-1.65 mm`.
- **`v4.1.5`**: Added a `30°` downward-sloping "sandfish" snout + blunt rear anchor STL — `-9.62 mm` backwards and `+24.68 mm` upward surfacing.
- **Takeaway:** In dense sand, passive flaps take `~0.35 s` to swing open on reversal, so the fast outer stroke (`-60 RPM`) ended before the flap opened, while the downward-sloping snout plowed the robot up and backwards.

### Phase 3 — Reverting to `+60 RPM` + Adding a Spring Return Bias (`v4.1.6` – `v4.1.9`)
- **`v4.1.6`**: Reverted flap stop to `[-1.45, 0] rad` at `+60 RPM` (passive `k=0.0005`, sandfish hull) — `+1.31 mm`.
- **`v4.1.7`**: Added light return spring bias (`k=0.05`, range `[-1.10, 0] rad`) so the flap snaps open at reversal — jumped to `+3.41 mm` (`2.6×` over passive).
- **`v4.1.8`**: `-60 RPM` control with the same spring bias — dropped to `+0.32 mm`.
- **`v4.1.9`**: Spring-biased paddles back on original blunt `v4.1` hull — `+1.23 mm`.
- **Takeaway:** Retain `v4.1`'s hinge stop direction (`+60 RPM`) and add a light O-ring return spring.

### Phase 4 — Thin `3 mm` Blade & `180°` Alternating Gait Ablation (`v4.1.10` – `v4.1.13`)
Even with a spring, the `14.8 mm`-thick `v4.1` flap presented `~37%` of its open frontal area when folded flat (`2.7:1` drag ratio):
- **`v4.1.10`**: `180°` alternating crawl gait on untouched `v4.1` hardware — `+1.44 mm`, peak torque dropped `0.531 → 0.337 N·m`.
- **`v4.1.11`**: Thin `50×36×3 mm` folding blade + slim clevis + spring on `v4.1` hull — `-0.72 mm` (pre-KKT), peak torque dropped `38%` to `0.328 N·m`.
- **`v4.1.12`**: Thin `3 mm` blade + sandfish hull (`0°` in-phase) — `-2.47 mm`, `0.324 N·m`.
- **`v4.1.13`**: Thin `3 mm` blade + sandfish hull (`180°` gait) — `+1.94 mm`, peak torque `0.193 N·m`.
- **Takeaway:** A `3 mm` beveled blade boosts open-to-folded drag ratio from `2.7:1` to `~18:1` and slashes crank torque by `~35–40%`.

### Phase 5 — Shielding `BE_Base` & Symmetric Arrowhead Hull (`v4.1.14` – `v4.1.16`)
Force inspection showed the exposed `BE_Base` bar sweeping outside the fairing generated `-2.75 N` of recovery drag:
- **`v4.1.14`**: Enclosed `BE_Base` inside fairing side slots (`4×16×2 mm` clevis stub), `58×40×3 mm` flap, `~22°` arrowhead nose + flared blunt rear anchor (`X = -58 mm`), `0°` in-phase — `+1.40 mm`, `0.291 N·m`, `1.79 J`.
- **`v4.1.15`**: Same concept geometry with `180°` alternating gait — `+5.36 mm`, `0.190 N·m`, `1.69 J`.
- **`v4.1.16`**: Removed downward nose bevel for strict vertical symmetry (`180°` gait) — `+5.89 mm`, `0.191 N·m`.

### Phase 6 — The KKT Physics Breakthrough (`v4.1.17` – `v4.1.19`)
Auditing [`granular_engine.py`](granular_mujoco/granular_engine.py) revealed `_stabilize_wrenches` omitted MuJoCo's equality-constraint Jacobians (`efc_J`), causing closed-loop 4-bar + gear constraints to absorb `~88%` of paddle thrust. Adding the exact **KKT saddle-point constraint solve** and re-running the frozen models with zero geometry edits revealed the true physics:
- **`v4.1.19`** (Original `v4.1` CAD post-KKT, `+60 RPM`): **`+14.66 mm`** (`+3.67 mm/s`), `ΔY = -7.23 mm`, `0.577 N·m`, `2.43 J`.
- **`v4.1.18`** (`v4.2` concept `180°` crawl post-KKT): **`+23.73 mm`** (`+5.93 mm/s`), severe **`ΔY = -22.13 mm`** yaw drift, `0.332 N·m`, `2.08 J`.
- **`v4.1.17`** (**Design Winner — `0°` in-phase breaststroke post-KKT**): **`+60.77 mm`** (`+15.19 mm/s` — `4.1×` faster than `v4.1`), dead-straight **`ΔY = +2.25 mm`**, `0.409 N·m`, `1.98 J`, `COT = 4.64`.

### Phase 7 — Verified Final Fusion 360 `v4.2` CAD (`v4.2.0` – `v4.2.1`)
Exported all 18 real `*_v4.2.stl` parts incorporating the `v4.1.17` takeaways (thin `3 mm` beveled `Paddle_Flap_v4.2.stl`, slim `Paddle_Base_v4.2.stl` clevis + O-ring spring notches, symmetric arrowhead `Fairing_Top/Base_v4.2.stl` with shielded `BE_Base` slots, and `0°` in-phase gear train):
- **`v4.2.0`** (Raw split hollow fairing STLs in RFT): Real paddles produced **`+1.092 N`** net forward thrust (+62% over `v4.1.17`), but hollow interior cavity bulkheads (`10,509` patches) created `-1.086 N` of phantom internal drag (`-0.88 mm` net).
- **`v4.2.1`** (**Verified Final `v4.2` CAD Winner**): Visual split fairings + watertight outer-skin [`v4.2.1_fairing_outer_hull.stl`](models/v4_2/v4.2.1_cad_outer_hull_60rpm/v4.2.1_fairing_outer_hull.stl) (`0.32 kg` shell, `0.552 kg` total) — **`+96.94 mm` forward in 4.0 s (`+24.23 mm/s`, `127 mm/s` thrust bursts, `COT = 4.05`, `0.573 N·m` peak torque) — `6.6×` faster than `v4.1`!**

---

## Quickstart

### Inspect Any Model Before Simulating

```bash
python run_granular_sim.py --model models/articulated_swimmer.xml --inspect
python run_granular_sim.py --model models/v4_2/v4.2.1_cad_outer_hull_60rpm/v4.2.1_cad_outer_hull_60rpm.xml --inspect --ignore-noncolliding
```

### Interactive 3D Viewer (with Live Force Arrows & Manual Sliders)

```bash
# Generic articulated swimmer (manual sliders)
python run_granular_sim.py --model models/articulated_swimmer.xml --view --depth 0.10 --show-forces

# Verified v4.2 burrowing robot at +60 RPM (0.06 m burial depth)
python run_granular_sim.py --model models/v4_2/v4.2.1_cad_outer_hull_60rpm/v4.2.1_cad_outer_hull_60rpm.xml --view --depth 0.06 --ignore-noncolliding --ctrl-mode ramp --rpm 60 --ramp-time 0.3 --actuators crank_motor --show-forces
```

### Headless Benchmarking, Plotting & Video Recording

```bash
python run_granular_sim.py --model models/v4_2/v4.2.1_cad_outer_hull_60rpm/v4.2.1_cad_outer_hull_60rpm.xml --headless --depth 0.06 --duration 4.0 --ignore-noncolliding --ctrl-mode ramp --rpm 60 --ramp-time 0.3 --actuators crank_motor --show-forces --output sim_log.npz --plot sim_report.png --record sim.mp4
```

### Validation Tests & Ablation Scripts

```bash
pytest -v
python tests/test_granular_primitives.py --plot
python tests/test_literature_sanity_checks.py
python experiments/test_v4_2_fixes.py
```

---

## Literature Validation & Sanity Checks

Beyond qualitative unit tests, [`tests/test_literature_sanity_checks.py`](tests/test_literature_sanity_checks.py) verifies `granular_mujoco` quantitatively against published granular terramechanics benchmarks and small-timestep reference integration:

| Benchmark | Published Reference | Measured Simulator Output | Status |
|---|---|---|---|
| **1. Vertical & Horizontal Stress Gradients** (`3.8 × 2.5 cm` plate at `5 cm` depth) | [Li, Zhang, & Goldman (*Science*, 2013)](https://arxiv.org/pdf/1303.7065) / Goldman Lab: glass beads $\alpha_z \approx 250\ \text{kN/m}^3$ | `glass_beads`: $\alpha_z = 268.3\ \text{kN/m}^3$ (`+7%`), $\alpha_x = 83.8\ \text{kN/m}^3$<br>`dry_sand`: $\alpha_z = 423.8\ \text{kN/m}^3$, $\alpha_x = 132.4\ \text{kN/m}^3$<br>`dense_sand`: $\alpha_z = 899.8\ \text{kN/m}^3$, $\alpha_x = 281.2\ \text{kN/m}^3$ | **PASS** |
| **2. Vertical Cylinder $H^2$ Drag Law** ($F_D = \eta \rho g d H^2$, $H = 3\text{–}12\ \text{cm}$) | [Albert et al. (*PRL*, 1999)](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.82.205): quadratic in $H$, depth-invariant $\eta$ | $R^2 = 1.00000$ vs. $H^2$<br>$\eta = 2.97$ (`glass_beads`), $\eta = 4.06$ (`dry_sand`) | **PASS** |
| **3. Drag-Induced Lift on Horizontal Cylinder** | [Ding, Gravish, & Goldman (*PRL*, 2011)](https://arxiv.org/pdf/1011.3861): symmetric cylinder produces net upward lift ($F_L > 0$) | `glass_beads`: `Lift/Drag = +0.174`<br>`dry_sand`: `Lift/Drag = +0.230` | **PASS** |
| **4. Rotating `20 mm` Plate Speed Independence** ($\omega \in \{0.5, 1.0, 2.0\}\ \text{rad/s}$) | [RFT-SiM (arXiv:2606.19504, 2026)](https://arxiv.org/html/2606.19504): quasi-static torque independent of speed | `0.5039 / 0.5039 / 0.5039 N·m` (strictly velocity-independent) | **PASS** |
| **5. Implicit (`dt = 2 ms`) vs. Explicit Ref (`dt = 0.05 ms`)** | Numerical convergence & static bearing check on buried multi-body mechanisms | `mean_Fz` matches total weight (`mg` = `2.60 N`) with zero upward ejection; eliminates explicit force spikes (`5.2 N` vs. `222.8 N` on buried plate+flap, `18.5 N` vs. `70.1 N` at `0.2 ms` on `v4.1.0_baseline.xml`) | **PASS** |

### Known Modeling Caveats

- **Hollow 3D-printed STL meshes:** `SurfaceDiscretizer` discretizes all triangles in a mesh geom; hollow printed shells therefore include interior cavity faces (~35–40% extra area on hollow fairings) unless a watertight outer-shell proxy mesh is used for RFT (as in `v4.2.1`).
- **MuJoCo convex-hull mesh inertia:** MuJoCo computes default mesh mass from each STL's solid convex hull. Overlapping hollow shells (e.g., fairing + internal gearbox case) should specify explicit `mass` attributes from CAD/slicer weights rather than relying on default `density`.
- **Constraint coupling in semi-implicit damping (Resolved):** `_stabilize_wrenches` now solves the equality-constrained KKT saddle-point system with MuJoCo's `efc_J` Jacobians (`data.ne`), preserving closed-loop 4-bar linkage and gear thrust instead of artificially damping coupled joints.
