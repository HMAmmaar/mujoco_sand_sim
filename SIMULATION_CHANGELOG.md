# Burrowing Robot — Simulation Changelog & Version Index

This document records **every** MuJoCo granular simulation iteration in strict chronological order, labeled sequentially so each model XML, video (`.mp4`), 4-panel telemetry plot (`_report.png`), telemetry log (`_log.npz`), and `notes.txt` live together in one self-contained iteration folder under [`models/`](models/), tracing cleanly from the original `v4.1` baseline (`v4.1.0`) to the verified `v4.2` Fusion 360 CAD build (`v4.2.1`).

---

## Standing Simulation Naming & Folder Convention

For **all** simulation runs (historical and future):

1. **Pre-CAD / baseline & design-iteration sims on `v4.1`:** [`models/v4_1/`](models/v4_1/)`v4.1.<n>_<short_desc>/`
2. **Real-CAD & post-release sims on `v4.2` (and later `v<major>.<minor>.<n>`):** [`models/v4_2/`](models/v4_2/)`v4.2.<n>_<short_desc>/`
3. Every iteration folder bundles identically prefixed artifacts:
   - `<tag>.xml` — exact MuJoCo MJCF model (plus any custom `.stl` meshes introduced in that iteration)
   - `<tag>.mp4` — rendered 3D simulation video (when recorded)
   - `<tag>_report.png` — 4-panel engineering telemetry summary plot (when recorded)
   - `<tag>_log.npz` — raw MuJoCo/RFT time-series log (`time`, `qpos`, `qvel`, `body_xpos`, `body_xfrc`, `actuator_force`, `actuator_power`, `ctrl`, `num_submerged`)
   - `notes.txt` — concise change summary from the previous iteration and engineering thought process
4. Every new entry must explicitly record **changes relative to the baseline (`v4.1.0`)** as well as the incremental hypothesis tested.

---

## Master Chronological Summary (`v4.1.0` → `v4.2.1`)

All 4.0 s benchmarks run at **60 mm burial depth**, `patch_size = 0.02 m`, `--ignore-noncolliding`, ramped crank speed (`0 → ±60 RPM` over `0.3 s`) unless noted (`v4.1.0` ran `2.0 s`).

> **Simulator Milestone (`v4.1.16` → `v4.1.17`):**  
> Runs `v4.1.0`–`v4.1.16` used an early `_stabilize_wrenches` semi-implicit damper without MuJoCo's equality-constraint Jacobians (`efc_J`), which artificially damped coupled 4-bar + gear linkages and suppressed ~88% of paddle thrust. Fixing `_stabilize_wrenches` with the exact **KKT saddle-point constraint solve** in [`granular_engine.py`](granular_mujoco/granular_engine.py) resolved closed-loop constraint coupling from `v4.1.17` onward.

| Version | Engine | Changes vs. `v4.1.0` Baseline | T (s) | RPM | ΔX (mm) | ΔY (mm) | ΔZ (mm) | Avg Speed (mm/s) | Peak Torque (N·m) | Work (J) | Iteration Folder |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`v4.1.0`** | Pre-KKT | **Baseline:** Untouched `v4.1` Fusion STLs (`14.8 mm` thick `Paddle_Flap`, bulky `Paddle_Base`, blunt fairing), `0°` in-phase gait, `-60 RPM` | 2.0 | -60 | +1.95 | -0.09 | +0.31 | +0.98 | 1.257 | 1.67 | [`v4.1.0_baseline`](models/v4_1/v4.1.0_baseline/) |
| **`v4.1.1`** | Pre-KKT | Switched crank spin from `-60` to **`+60 RPM`** (power stroke during longer slow `~197°` inner sweep); `4.0 s` | 4.0 | +60 | +1.45 | +0.77 | +3.37 | +0.36 | 0.531 | 3.01 | [`v4.1.1_fwd_60rpm`](models/v4_1/v4.1.1_fwd_60rpm/) |
| **`v4.1.2`** | Pre-KKT | Extended `4.0 s` run at **`-60 RPM`** matching original baseline spin direction | 4.0 | -60 | -1.42 | -0.14 | +2.57 | -0.35 | 0.532 | 3.03 | [`v4.1.2_rev_60rpm`](models/v4_1/v4.1.2_rev_60rpm/) |
| **`v4.1.3`** | Pre-KKT | Flipped flap stop to `[0.0, +1.45] rad` (lock open on fast outer `-60 RPM` stroke); `k=0` passive | 4.0 | -60 | -1.14 | -0.20 | +3.93 | -0.29 | 0.564 | 3.33 | [`v4.1.3_flipped_stop`](models/v4_1/v4.1.3_flipped_stop/) |
| **`v4.1.4`** | Pre-KKT | `v4.1.3` + slim `6 mm` `Paddle_Base` box clevis + `1.25×` scaled `Paddle_Flap` X-span | 4.0 | -60 | -1.65 | -0.17 | +3.45 | -0.41 | 0.510 | 3.12 | [`v4.1.4_slim_clevis_flap`](models/v4_1/v4.1.4_slim_clevis_flap/) |
| **`v4.1.5`** | Pre-KKT | `v4.1.4` + asymmetric sandfish wedge fairing (`30°` downward snout + blunt rear anchor STL) | 4.0 | -60 | -9.62 | +1.25 | +24.68 | -2.41 | 0.468 | 2.70 | [`v4.1.5_full_sandfish`](models/v4_1/v4.1.5_full_sandfish/) |
| **`v4.1.6`** | Pre-KKT | Reverted flap stop to `v4.1` `[-1.45, 0] rad` + **`+60 RPM`** + slim clevis + `1.25×` flap + sandfish hull (`ρ=1100`) | 4.0 | +60 | +1.31 | +0.66 | +12.82 | +0.33 | 0.437 | 2.51 | [`v4.1.6_fwd60_passive`](models/v4_1/v4.1.6_fwd60_passive/) |
| **`v4.1.7`** | Pre-KKT | `v4.1.6` + light **return spring** (`stiffness=0.05`, range `[-1.10, 0] rad`) biasing flap open | 4.0 | +60 | +3.41 | +1.63 | +14.22 | +0.85 | 0.464 | 2.58 | [`v4.1.7_fwd60_spring`](models/v4_1/v4.1.7_fwd60_spring/) |
| **`v4.1.8`** | Pre-KKT | Same geometry & spring bias as `v4.1.7` driven at **`-60 RPM`** | 4.0 | -60 | +0.32 | +1.20 | +12.93 | +0.08 | 0.490 | 2.78 | [`v4.1.8_rev60_spring`](models/v4_1/v4.1.8_rev60_spring/) |
| **`v4.1.9`** | Pre-KKT | `v4.1.7` paddles (`1.25×` flap + slim clevis + spring) back on **original `v4.1` fairing** | 4.0 | +60 | +1.23 | +0.73 | +3.32 | +0.31 | 0.478 | 2.74 | [`v4.1.9_fwd60_v41hull`](models/v4_1/v4.1.9_fwd60_v41hull/) |
| **`v4.1.10`** | Pre-KKT | Original `v4.1` hardware with bottom crank **`180°` out of phase** (alternating crawl gait) | 4.0 | +60 | +1.44 | +0.27 | +6.56 | +0.36 | 0.337 | 3.00 | [`v4.1.10_180gait_v41`](models/v4_1/v4.1.10_180gait_v41/) |
| **`v4.1.11`** | Pre-KKT | Replaced `14.8 mm` flap with **thin `3 mm` folding plate** (`50×36×3 mm`) + slim clevis + spring on `v4.1` fairing | 4.0 | +60 | -0.72 | +0.41 | +2.04 | -0.18 | 0.328 | 2.11 | [`v4.1.11_thin3mm_v41hull`](models/v4_1/v4.1.11_thin3mm_v41hull/) |
| **`v4.1.12`** | Pre-KKT | Thin `50×36×3 mm` flap + slim clevis + spring (`stiffness=0.03`) + **sandfish hull** (`0°` in-phase) | 4.0 | +60 | -2.47 | +0.75 | +11.47 | -0.62 | 0.324 | 2.03 | [`v4.1.12_thin3mm_inphase`](models/v4_1/v4.1.12_thin3mm_inphase/) |
| **`v4.1.13`** | Pre-KKT | `v4.1.12` geometry + **`180°` alternating crawl gait** | 4.0 | +60 | +1.94 | -0.83 | +20.55 | +0.49 | 0.193 | 1.89 | [`v4.1.13_thin3mm_180gait`](models/v4_1/v4.1.13_thin3mm_180gait/) |
| **`v4.1.14`** | Pre-KKT | `58×40×3 mm` flap (`stiffness=0.03`) + **shielded `BE_Base`** + `4×16×2` clevis + **arrowhead fairing** (`0°` in-phase) | 4.0 | +60 | +1.40 | +0.07 | +4.81 | +0.35 | 0.291 | 1.79 | [`v4.1.14_winner_inphase`](models/v4_1/v4.1.14_winner_inphase/) |
| **`v4.1.15`** | Pre-KKT | Same `v4.2` concept geometry as `v4.1.14` + **`180°` alternating crawl gait** | 4.0 | +60 | +5.36 | -0.57 | +16.20 | +1.34 | 0.190 | 1.69 | [`v4.1.15_winner_180gait`](models/v4_1/v4.1.15_winner_180gait/) |
| **`v4.1.16`** | Pre-KKT | `v4.1.15` with vertically **symmetric** nose wedge (removed downward bevel) | 4.0 | +60 | +5.89 | -0.54 | +14.17 | +1.47 | 0.191 | 1.70 | [`v4.1.16_sym_arrowhead_180`](models/v4_1/v4.1.16_sym_arrowhead_180/) |
| **`v4.1.17`** | **Post-KKT** | **True Physics Winner (`0°` Breaststroke):** Identical model to `v4.1.14` re-run after KKT constraint solve fix (`COT = 4.64`) | 4.0 | +60 | **+60.77** | +2.25 | +59.50 | **+15.19** | 0.409 | 1.98 | [`v4.1.17_TRUE_inphase_post_kkt`](models/v4_1/v4.1.17_TRUE_inphase_post_kkt/) |
| **`v4.1.18`** | **Post-KKT** | **`180°` Alternating Post-KKT:** Identical model to `v4.1.15` re-run after KKT fix — exposes severe yaw drift | 4.0 | +60 | +23.73 | -22.13 | +52.61 | +5.93 | 0.332 | 2.08 | [`v4.1.18_TRUE_180gait_post_kkt`](models/v4_1/v4.1.18_TRUE_180gait_post_kkt/) |
| **`v4.1.19`** | **Post-KKT** | **True `v4.1` Reference Post-KKT:** Original `v4.1` CAD STLs at `+60 RPM` after KKT fix | 4.0 | +60 | +14.66 | -7.23 | +61.34 | +3.67 | 0.577 | 2.43 | [`v4.1.19_v41_60rpm_post_kkt`](models/v4_1/v4.1.19_v41_60rpm_post_kkt/) |
| **`v4.2.0`** | **Post-KKT** | **First Real Fusion 360 `v4.2` CAD Test (Raw Hollow Fairing):** All 18 exported `*_v4.2.stl` files; raw split hollow fairing STLs left exposed to RFT | 4.0 | +60 | -0.88 | +3.13 | +62.74 | -0.22 | 0.533 | 2.36 | [`v4.2.0_cad_60rpm`](models/v4_2/v4.2.0_cad_60rpm/) |
| **`v4.2.1`** | **Post-KKT** | **Verified Final Fusion 360 `v4.2` CAD (`COT = 4.05`):** Exact exported `Paddle_Flap_v4.2.stl` + `Paddle_Base_v4.2.stl` + shielded `BE_Base` + watertight outer-skin `v4.2.1_fairing_outer_hull.stl` (`0.552 kg`) | 4.0 | +60 | **+96.94** | -14.32 | +57.20 | **+24.23** | 0.573 | 2.48 | [`v4.2.1_cad_outer_hull_60rpm`](models/v4_2/v4.2.1_cad_outer_hull_60rpm/) |

---

## Detailed Iteration Phases & Design Findings

1. **Phase 1 — Establishing the Baseline & Crank Direction (`v4.1.0` – `v4.1.2`):** Because Hoeken's 4-bar linkage has an asymmetric cycle (`~197°` slow inner sweep vs. `~163°` fast outer sweep), spinning `+60 RPM` puts the power stroke on the slow inner sweep (`+1.45 mm` vs. `-1.42 mm` at `-60 RPM`).
2. **Phase 2 — Flipping the Flap Stop & Testing a Sandfish Snout (`v4.1.3` – `v4.1.5`):** Locking the flap open on the fast outer stroke (`-60 RPM`) failed because passive flaps take `~0.35 s` to swing open in dense sand (the stroke ended before opening), while a `30°` downward-sloping snout plowed the robot backwards (`-9.62 mm`) and upwards (`+24.68 mm`).
3. **Phase 3 — Reverting to `+60 RPM` + Adding a Spring Return Bias (`v4.1.6` – `v4.1.9`):** Keeping `v4.1`'s original hinge stop direction at `+60 RPM` while adding a light elastic return spring (`k=0.05`) more than doubled pre-KKT forward progress (`+3.41 mm` vs. `+1.31 mm` passive).
4. **Phase 4 — Thin `3 mm` Blade & `180°` Alternating Gait Ablation (`v4.1.10` – `v4.1.13`):** Replacing the `14.8 mm`-thick `v4.1` flap with a `3 mm` folding plate jumped the open-to-folded drag ratio from `2.7:1` to `~18:1` and slashed crank torque by `~35–40%` (`0.53 → 0.32 N·m`).
5. **Phase 5 — Shielding `BE_Base` & Symmetric Arrowhead Hull (`v4.1.14` – `v4.1.16`):** Enclosing the `BE_Base` coupler bar inside fairing side slots eliminated `-2.75 N` of exposed recovery drag; scaling the thin blade to `58×40×3 mm` and removing nose vertical asymmetry (`v4.1.16`) prevented pitching instability.
6. **Phase 6 — The KKT Physics Breakthrough (`v4.1.17` – `v4.1.19`):** Adding MuJoCo equality-constraint Jacobians (`efc_J`) to [`granular_engine.py`](granular_mujoco/granular_engine.py) eliminated spurious constraint damping (~88% thrust loss). Re-running the frozen designs showed `0°` in-phase breaststroke (`+60.77 mm`, `ΔY = +2.25 mm`, `COT = 4.64`) beats `180°` alternating crawl (`+23.73 mm`, `ΔY = -22.13 mm` yaw drift) by `2.6×`, and beats original `v4.1` (`+14.66 mm`) by `4.1×`.
7. **Phase 7 — Real Fusion 360 `v4.2` CAD Validation & Outer-Hull Fix (`v4.2.0` – `v4.2.1`):** Exporting all 18 real `*_v4.2.stl` parts proved the real CAD paddles generate **`+1.092 N` net forward thrust** (+62% over `v4.1.17`). Filtering out sealed internal cavity drag (`v4.2.0`: `-1.086 N` phantom interior drag across `10,509` patches) via [`v4.2.1_fairing_outer_hull.stl`](models/v4_2/v4.2.1_cad_outer_hull_60rpm/v4.2.1_fairing_outer_hull.stl) (`0.32 kg` shell, `0.552 kg` total robot mass) yielded **`+96.94 mm` forward in 4.0 s (`+24.23 mm/s`, `127 mm/s` thrust bursts, `COT = 4.05`, `peak torque = 0.573 N·m`) — 6.6× faster than `v4.1`!**
