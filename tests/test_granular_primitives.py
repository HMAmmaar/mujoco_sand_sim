#!/usr/bin/env python3
"""Terramechanics & RFT validation suite on generic primitives and STL meshes.

Run via pytest:
    pytest test_granular_primitives.py -v

Or run directly to print benchmark tables and optionally generate plots:
    python test_granular_primitives.py --plot
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import struct
import sys
import tempfile
from typing import Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import mujoco
import numpy as np

from granular_mujoco import (
    GranularEngine,
    GranularMedium,
    GranularRFTModel,
    SurfaceDiscretizer,
)


MODELS_DIR = ROOT_DIR / "models"


def _linear_fit_r2(x: Sequence[float], y: Sequence[float]) -> tuple[float, float, float]:
    """Return (slope, intercept, r_squared) for y ~ slope * x + intercept."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    slope, intercept = np.polyfit(xa, ya, 1)
    y_pred = slope * xa + intercept
    ss_res = float(np.sum((ya - y_pred) ** 2))
    ss_tot = float(np.sum((ya - np.mean(ya)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-18)
    return float(slope), float(intercept), float(r2)


def _write_binary_stl_wedge(
    filepath: Path, length: float, width: float, height: float
) -> float:
    """Write a watertight binary STL 3D wedge pointing in +X and return exact area.

    Front apex edge lies at x = +length/2, y = 0, z in [-height/2, +height/2].
    Back rectangular base lies at x = -length/2, y in [-width/2, +width/2].
    """
    x_front = 0.5 * length
    x_back = -0.5 * length
    hw = 0.5 * width
    hh = 0.5 * height

    # 6 vertices of the triangular prism
    f_b = np.array([x_front, 0.0, -hh])
    f_t = np.array([x_front, 0.0, hh])
    bl_b = np.array([x_back, -hw, -hh])
    br_b = np.array([x_back, hw, -hh])
    bl_t = np.array([x_back, -hw, hh])
    br_t = np.array([x_back, hw, hh])

    # 8 outward-oriented CCW triangles
    tris = [
        # Left slanted face (-Y side)
        (f_b, bl_t, bl_b),
        (f_b, f_t, bl_t),
        # Right slanted face (+Y side)
        (f_b, br_b, br_t),
        (f_b, br_t, f_t),
        # Back face (-X)
        (bl_b, bl_t, br_t),
        (bl_b, br_t, br_b),
        # Bottom cap (-Z)
        (f_b, bl_b, br_b),
        # Top cap (+Z)
        (f_t, br_t, bl_t),
    ]

    exact_area = 0.0
    header = b"granular_mujoco_wedge_stl".ljust(80, b"\0")
    with open(filepath, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", len(tris)))
        for v0, v1, v2 in tris:
            cross = np.cross(v1 - v0, v2 - v0)
            norm_len = float(np.linalg.norm(cross))
            exact_area += 0.5 * norm_len
            nrm = cross / max(norm_len, 1e-15)
            f.write(struct.pack("<3f", *nrm.astype(np.float32)))
            f.write(struct.pack("<3f", *v0.astype(np.float32)))
            f.write(struct.pack("<3f", *v1.astype(np.float32)))
            f.write(struct.pack("<3f", *v2.astype(np.float32)))
            f.write(struct.pack("<H", 0))
    return exact_area


def _eval_plate_attack_angles(
    angles_deg: Sequence[float],
    depth: float = 0.08,
    speed: float = 0.10,
    dynamic: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate drag (-Fx) and lift (+Fz) on flat_plate.xml across attack angles.

    Positive attack angle alpha pitches the leading (+X) edge UPWARD, which
    corresponds to qpos[pitch] = -radians(alpha) around +Y in right-handed XYZ.
    """
    model = mujoco.MjModel.from_xml_path(str(MODELS_DIR / "flat_plate.xml"))
    data = mujoco.MjData(model)
    medium = GranularMedium.dry_sand(surface_z=depth)
    engine = GranularEngine(model, medium=medium, target_patch_size=0.01)

    drags = []
    lifts = []
    try:
        for alpha_deg in angles_deg:
            mujoco.mj_resetData(model, data)
            pitch_rad = -math.radians(alpha_deg)
            data.qpos[0] = 0.0
            data.qpos[1] = pitch_rad
            data.qvel[0] = speed
            data.qvel[1] = 0.0

            if not dynamic:
                mujoco.mj_forward(model, data)
                _, _, stats = engine.compute_forces(data)
                nf = stats["net_force"]
            else:
                with engine.attached():
                    data.ctrl[0] = speed
                    data.ctrl[1] = pitch_rad
                    for _ in range(150):  # 0.30 s to reach steady sliding
                        mujoco.mj_step(model, data)
                    nf = engine.last_stats["net_force"].copy()

            drags.append(float(-nf[0]))
            lifts.append(float(nf[2]))
    finally:
        engine.detach()

    return np.asarray(drags), np.asarray(lifts)


def test_flat_plate_angle_of_attack() -> None:
    """Test A: Flat plate Lift and Drag vs angle of attack (0 to 90 deg)."""
    angles = [0, 5, 10, 15, 20, 30, 40, 45, 50, 60, 70, 80, 90]
    drags_stat, lifts_stat = _eval_plate_attack_angles(angles, dynamic=False)
    drags_dyn, lifts_dyn = _eval_plate_attack_angles(angles, dynamic=True)

    # 1. Drag increases monotonically from 0 deg to 90 deg
    assert np.all(np.diff(drags_stat) > 0.0), f"Non-monotonic drag: {drags_stat}"
    assert np.all(np.diff(drags_dyn) > 0.0), f"Non-monotonic dynamic drag: {drags_dyn}"
    assert drags_stat[-1] > 10.0 * drags_stat[0]

    # 2. Near-zero lift at 0 deg compared to peak lift; strong positive lift peak in [15, 45] deg
    peak_idx = int(np.argmax(lifts_stat))
    peak_angle = angles[peak_idx]
    assert 15 <= peak_angle <= 45, f"Unexpected lift peak angle: {peak_angle} deg"
    assert lifts_stat[peak_idx] > 0.0
    assert lifts_stat[0] < 0.05 * lifts_stat[peak_idx]

    # 3. At 90 deg (vertical plate), upward slip-wedge shear yields small positive lift
    assert 0.0 < lifts_stat[-1] < 0.5 * lifts_stat[peak_idx]

    # 4. Dynamic MuJoCo stepping matches direct kinematic evaluation closely
    rel_drag_diff = np.max(np.abs(drags_dyn - drags_stat) / np.maximum(drags_stat, 1e-6))
    assert rel_drag_diff < 0.03, f"Dynamic vs kinematic drag mismatch: {rel_drag_diff:.4f}"

    # 5. Rising vs diving asymmetry: |Lift(+30 deg)| > |Lift(-30 deg)|
    _, lift_pos = _eval_plate_attack_angles([30.0], dynamic=False)
    _, lift_neg = _eval_plate_attack_angles([-30.0], dynamic=False)
    assert lift_pos[0] > 0.0
    assert lift_neg[0] < 0.0
    assert abs(lift_pos[0]) > 2.0 * abs(lift_neg[0])


def _drag_cylinder(radius: float, half_h: float, depth: float, speed: float = 0.10) -> float:
    xml = f"""
    <mujoco>
      <compiler angle="radian"/>
      <option timestep="0.002" gravity="0 0 0" integrator="RK4"/>
      <worldbody>
        <body name="cyl" pos="0 0 0">
          <joint name="sx" type="slide" axis="1 0 0"/>
          <geom type="cylinder" size="{radius} {half_h}" mass="1.0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qvel[0] = speed
    mujoco.mj_forward(model, data)
    engine = GranularEngine(
        model,
        medium=GranularMedium.dry_sand(surface_z=depth),
        target_patch_size=0.008,
    )
    _, _, stats = engine.compute_forces(data)
    return float(-stats["net_force"][0])


def test_cylinder_and_wedge_depth_and_area_scaling() -> None:
    """Test B: Cylinder & real binary STL wedge drag scaling with depth and frontal area."""
    depths = [0.05, 0.10, 0.15, 0.20, 0.25]

    # 1. Cylinder linear depth scaling
    cyl_drags = [_drag_cylinder(radius=0.025, half_h=0.04, depth=d) for d in depths]
    slope_c, intercept_c, r2_c = _linear_fit_r2(depths, cyl_drags)
    assert r2_c > 0.9999, f"Cylinder R^2={r2_c}"
    assert slope_c > 0.0
    assert abs(intercept_c) < 0.05 * cyl_drags[0]

    # 2. Cylinder frontal area proportionality (doubling radius or height doubles drag)
    d_base = _drag_cylinder(radius=0.025, half_h=0.04, depth=0.15)
    d_2r = _drag_cylinder(radius=0.050, half_h=0.04, depth=0.15)
    d_2h = _drag_cylinder(radius=0.025, half_h=0.08, depth=0.15)
    assert abs(d_2r / d_base - 2.0) < 0.02, f"2x radius ratio={d_2r / d_base:.4f}"
    assert abs(d_2h / d_base - 2.0) < 0.02, f"2x height ratio={d_2h / d_base:.4f}"

    # 3. Dynamic binary STL wedge file loading, area conservation, depth & angle scaling
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        width = 0.08
        height = 0.08

        def run_stl_wedge(half_angle_deg: float, depth: float) -> tuple[float, float, float]:
            length = (0.5 * width) / math.tan(math.radians(half_angle_deg))
            stl_path = tmp / f"wedge_{half_angle_deg:.0f}.stl"
            exact_area = _write_binary_stl_wedge(stl_path, length, width, height)
            xml = f"""
            <mujoco>
              <compiler angle="radian"/>
              <option timestep="0.002" gravity="0 0 0"/>
              <asset>
                <mesh name="wmesh" file="{stl_path.as_posix()}"/>
              </asset>
              <worldbody>
                <body name="wedge" pos="0 0 0">
                  <joint name="sx" type="slide" axis="1 0 0"/>
                  <geom type="mesh" mesh="wmesh" mass="1.0"/>
                </body>
              </worldbody>
            </mujoco>
            """
            model = mujoco.MjModel.from_xml_string(xml)
            data = mujoco.MjData(model)
            data.qvel[0] = 0.10
            mujoco.mj_forward(model, data)
            engine = GranularEngine(
                model,
                medium=GranularMedium.dry_sand(surface_z=depth),
                target_patch_size=0.01,
            )
            _, _, stats = engine.compute_forces(data)
            return float(-stats["net_force"][0]), engine.patches.total_area, exact_area

        wedge_drags = []
        for d in depths:
            drag, disc_area, exact_area = run_stl_wedge(30.0, d)
            assert abs(disc_area - exact_area) / exact_area < 0.01
            wedge_drags.append(drag)

        slope_w, intercept_w, r2_w = _linear_fit_r2(depths, wedge_drags)
        assert r2_w > 0.9999, f"Wedge R^2={r2_w}"
        assert slope_w > 0.0
        assert abs(intercept_w) < 0.05 * wedge_drags[0]

        # Sharp wedge (20 deg half-angle) vs blunt wedge (60 deg) of identical frontal area
        drag_sharp, _, _ = run_stl_wedge(20.0, 0.15)
        drag_blunt, _, _ = run_stl_wedge(60.0, 0.15)
        assert drag_sharp < drag_blunt


def test_zero_tension_free_surface_and_passivity() -> None:
    """Test C: Zero tension on receding faces, zero above surface, strict passivity."""
    rng = np.random.default_rng(42)
    rft = GranularRFTModel()
    medium = GranularMedium.dry_sand(surface_z=0.0)

    n = 1000
    normals = rng.normal(size=(n, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    vels = rng.normal(size=(n, 3)) * 0.5
    areas = rng.uniform(1e-5, 1e-3, size=n)

    # Above surface (z > 0) must yield zero force
    pos_above = np.column_stack([rng.normal(size=(n, 2)), rng.uniform(1e-4, 0.5, size=n)])
    f_above, _ = rft.compute_patch_forces(pos_above, normals, vels, areas, medium)
    assert np.all(f_above == 0.0)

    # Below surface: verify receding (v.n <= 0) => zero force, and passivity (f.v <= 0) everywhere
    pos_below = np.column_stack([rng.normal(size=(n, 2)), -rng.uniform(0.01, 0.3, size=n)])
    f_below, _ = rft.compute_patch_forces(pos_below, normals, vels, areas, medium)
    vn = np.einsum("ij,ij->i", vels, normals)
    assert np.all(f_below[vn <= 0.0] == 0.0)
    power = np.einsum("ij,ij->i", f_below, vels)
    assert np.all(power <= 1e-12), f"Passivity violated: max(f.v)={np.max(power)}"


def test_regularization_and_dynamic_settling() -> None:
    """Test D: Smooth v->0 regularization and stable free-body settling in MuJoCo."""
    rft = GranularRFTModel()
    medium = GranularMedium.dry_sand(surface_z=0.0, v_reg=0.01)
    pos = np.array([[0.0, 0.0, -0.10]])
    nrm = np.array([[0.0, 0.0, -1.0]])
    area = np.array([0.01])

    speeds = [0.2, 0.05, 0.01, 0.001, 1e-5, 0.0]
    mags = []
    for s in speeds:
        f, _ = rft.compute_patch_forces(pos, nrm, np.array([[0.0, 0.0, -s]]), area, medium)
        mags.append(float(np.linalg.norm(f)))
    assert np.all(np.diff(mags) <= 0.0)
    assert mags[-1] == 0.0
    assert mags[-2] < 0.01 * mags[0]

    # Free-falling sphere settling cleanly in sand under RK4 and implicitfast
    for integrator in ("RK4", "implicitfast"):
        xml = f"""
        <mujoco>
          <option timestep="0.002" gravity="0 0 -9.81" integrator="{integrator}"/>
          <worldbody>
            <body name="ball" pos="0 0 0.04">
              <freejoint/>
              <geom type="sphere" size="0.04" mass="0.5"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        engine = GranularEngine(
            model,
            medium=GranularMedium.dry_sand(surface_z=0.0, v_reg=0.01),
            target_patch_size=0.01,
        )
        with engine.attached():
            for _ in range(1250):  # 2.5 s
                mujoco.mj_step(model, data)
        assert np.all(np.isfinite(data.qpos))
        assert np.all(np.isfinite(data.qvel))
        # Sphere radius is 0.04 m; bottom pole penetrates below surface_z = 0.0
        bottom_z = float(data.xpos[1, 2]) - 0.04
        assert -0.06 < bottom_z < 0.0
        assert np.linalg.norm(data.qvel[:3]) < 0.02
        assert np.linalg.norm(data.qvel) < 0.05


def test_all_primitives_area_and_articulated_swimmer() -> None:
    """Test E: Area conservation across all primitive types + articulated multi-body chain."""
    # Exact surface areas for box, cylinder, sphere, capsule, ellipsoid
    r, hh = 0.03, 0.05
    a, b, c = 0.04, 0.03, 0.02
    # Knud Thomsen approximation for ellipsoid area (~0.01% accuracy)
    p = 1.6075
    ell_area_approx = (
        4.0 * math.pi * (((a * b) ** p + (a * c) ** p + (b * c) ** p) / 3.0) ** (1.0 / p)
    )

    xml = f"""
    <mujoco>
      <worldbody>
        <body name="b_box"><geom type="box" size="0.04 0.03 0.02"/></body>
        <body name="b_cyl"><geom type="cylinder" size="{r} {hh}"/></body>
        <body name="b_sph"><geom type="sphere" size="{r}"/></body>
        <body name="b_cap"><geom type="capsule" size="{r} {hh}"/></body>
        <body name="b_ell"><geom type="ellipsoid" size="{a} {b} {c}"/></body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    disc = SurfaceDiscretizer(target_patch_size=0.008)
    patches = disc.discretize(model)

    expected = {
        0: 8.0 * (0.04 * 0.03 + 0.04 * 0.02 + 0.03 * 0.02),
        1: 2.0 * math.pi * r * (2.0 * hh) + 2.0 * math.pi * r**2,
        2: 4.0 * math.pi * r**2,
        3: 2.0 * math.pi * r * (2.0 * hh) + 4.0 * math.pi * r**2,
        4: ell_area_approx,
    }
    for gid, exp_area in expected.items():
        got = patches.geom_summary[gid]["total_area"]
        rel_err = abs(got - exp_area) / exp_area
        assert rel_err < 0.015, f"Geom {gid} area error {rel_err:.4%}"

    # Generic 4-link articulated swimmer with sinusoidal gait
    swimmer_model = mujoco.MjModel.from_xml_path(
        str(MODELS_DIR / "articulated_swimmer.xml")
    )
    swimmer_data = mujoco.MjData(swimmer_model)
    engine = GranularEngine(
        swimmer_model,
        medium=GranularMedium.dry_sand(surface_z=0.08),
        target_patch_size=0.015,
    )

    def gait_cb(m: mujoco.MjModel, d: mujoco.MjData) -> None:
        idx = np.arange(m.nu, dtype=np.float64)
        d.ctrl[:] = 0.55 * np.sin(2.0 * math.pi * 1.5 * d.time - 0.9 * idx)

    total_diss_power = 0.0
    with engine.attached(user_control_callback=gait_cb):
        for _ in range(500):  # 1.0 s
            mujoco.mj_step(swimmer_model, swimmer_data)
            total_diss_power += engine.last_stats["dissipated_power"]

    assert np.all(np.isfinite(swimmer_data.qpos))
    assert np.all(np.isfinite(swimmer_data.xfrc_applied))
    # Every link body (1..4) must receive nonzero granular wrenches during swimming
    for bid in range(1, swimmer_model.nbody):
        assert np.linalg.norm(swimmer_data.xfrc_applied[bid]) > 0.0
    assert total_diss_power > 0.0


def test_soil_parameter_scaling() -> None:
    """Test F: Scaling with bulk density, friction angle, and cohesion."""
    rft = GranularRFTModel()
    pos = np.array([[0.0, 0.0, -0.10], [0.0, 0.0, -0.20]])
    nrm = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    vel = np.array([[0.10, 0.0, 0.0], [0.10, 0.0, 0.0]])
    area = np.array([0.01, 0.01])

    f1, _ = rft.compute_patch_forces(
        pos, nrm, vel, area, GranularMedium.dry_sand(density=1500.0)
    )
    f2, _ = rft.compute_patch_forces(
        pos, nrm, vel, area, GranularMedium.dry_sand(density=3000.0)
    )
    assert np.allclose(f2, 2.0 * f1, rtol=1e-12)

    # Monotonic increase with internal friction angle phi
    phi_drags = []
    for phi in (20.0, 28.0, 35.0, 42.0):
        f_phi, _ = rft.compute_patch_forces(
            pos, nrm, vel, area, GranularMedium.dry_sand(friction_angle_deg=phi)
        )
        phi_drags.append(float(-np.sum(f_phi[:, 0])))
    assert np.all(np.diff(phi_drags) > 0.0)

    # Cohesion adds a positive depth-independent intercept
    depths = [0.05, 0.10, 0.15, 0.20]
    coh_drags = []
    for d in depths:
        f_c, _ = rft.compute_patch_forces(
            np.array([[0.0, 0.0, -d]]),
            np.array([[1.0, 0.0, 0.0]]),
            np.array([[0.10, 0.0, 0.0]]),
            np.array([0.01]),
            GranularMedium.cohesive_soil(surface_z=0.0, cohesion=500.0),
        )
        coh_drags.append(float(-f_c[0, 0]))
    _, intercept, r2 = _linear_fit_r2(depths, coh_drags)
    assert r2 > 0.9999
    assert intercept > 5.0


def test_stiff_buried_body_implicit_stability() -> None:
    """Test G: Stiff deeply-buried lightweight body remains stable without bouncing up."""
    xml = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
      <worldbody>
        <body name="light_plate" pos="0 0 0">
          <freejoint/>
          <geom type="box" size="0.08 0.06 0.01" mass="0.25"/>
          <body name="light_flap" pos="0.08 0 0">
            <joint name="flap_hinge" type="hinge" axis="0 1 0" damping="0.001"/>
            <geom type="box" size="0.02 0.05 0.005" mass="0.015"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    engine = GranularEngine(
        model,
        medium=GranularMedium.dry_sand(surface_z=0.10, v_reg=0.01),
        target_patch_size=0.015,
    )
    max_fz = 0.0
    max_vz = -1e9
    with engine.attached():
        for _ in range(250):  # 0.5 s
            mujoco.mj_step(model, data)
            max_fz = max(max_fz, float(abs(engine.last_stats["net_force"][2])))
            max_vz = max(max_vz, float(data.qvel[2]))
    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))
    # Must NOT suffer explicit Euler velocity-reversal launch upward out of sand
    assert max_vz < 0.05, f"Unphysical upward bounce velocity: {max_vz:.4f} m/s"
    assert data.xpos[1, 2] <= 0.005, f"Body ejected upward: z={data.xpos[1, 2]:.4f} m"
    assert max_fz < 50.0, f"Explicit force spike detected: max |Fz|={max_fz:.1f} N"


def run_all_and_report(make_plot: bool = False) -> None:
    """Run all validation benchmarks, print summary tables, and optionally plot."""
    print("=== Test A: Flat Plate Drag & Lift vs Angle of Attack ===")
    angles = [0, 5, 10, 15, 20, 30, 40, 45, 50, 60, 70, 80, 90]
    drags_stat, lifts_stat = _eval_plate_attack_angles(angles, dynamic=False)
    drags_dyn, lifts_dyn = _eval_plate_attack_angles(angles, dynamic=True)
    for a, ds, ls, dd, ld in zip(angles, drags_stat, lifts_stat, drags_dyn, lifts_dyn):
        print(
            f"  alpha={a:2d} deg | Drag(kin/dyn)={ds:6.3f}/{dd:6.3f} N "
            f"| Lift(kin/dyn)={ls:6.3f}/{ld:6.3f} N"
        )

    print("\n=== Test B: Cylinder & STL Wedge Drag vs Burial Depth ===")
    depths = [0.05, 0.10, 0.15, 0.20, 0.25]
    cyl_drags = [_drag_cylinder(0.025, 0.04, d) for d in depths]
    _, _, r2_cyl = _linear_fit_r2(depths, cyl_drags)
    print(f"  Cylinder drags (N): {[round(v, 3) for v in cyl_drags]} | R^2 = {r2_cyl:.6f}")

    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = Path(tmpdir) / "bench_wedge.stl"
        _write_binary_stl_wedge(stl_path, length=0.0693, width=0.08, height=0.08)
        xml = f"""
        <mujoco>
          <compiler angle="radian"/>
          <option timestep="0.002" gravity="0 0 0"/>
          <asset><mesh name="wm" file="{stl_path.as_posix()}"/></asset>
          <worldbody>
            <body name="w"><joint type="slide" axis="1 0 0"/><geom type="mesh" mesh="wm"/></body>
          </worldbody>
        </mujoco>
        """
        m = mujoco.MjModel.from_xml_string(xml)
        d_mj = mujoco.MjData(m)
        wedge_drags = []
        for dep in depths:
            d_mj.qvel[0] = 0.10
            mujoco.mj_forward(m, d_mj)
            eng = GranularEngine(
                m, medium=GranularMedium.dry_sand(surface_z=dep), target_patch_size=0.01
            )
            _, _, st = eng.compute_forces(d_mj)
            wedge_drags.append(float(-st["net_force"][0]))
    _, _, r2_wedge = _linear_fit_r2(depths, wedge_drags)
    print(f"  STL Wedge drags (N): {[round(v, 3) for v in wedge_drags]} | R^2 = {r2_wedge:.6f}")

    # Run all pytest assertions
    test_flat_plate_angle_of_attack()
    test_cylinder_and_wedge_depth_and_area_scaling()
    test_zero_tension_free_surface_and_passivity()
    test_regularization_and_dynamic_settling()
    test_all_primitives_area_and_articulated_swimmer()
    test_soil_parameter_scaling()
    print("\nAll 6 terramechanics validation tests PASSED.")

    if make_plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        ax0, ax1 = axes
        ax0.plot(angles, drags_stat, "o-", label="Drag (kinematic)")
        ax0.plot(angles, drags_dyn, "s--", alpha=0.75, label="Drag (MuJoCo step)")
        ax0.plot(angles, lifts_stat, "^-", label="Lift (kinematic)")
        ax0.plot(angles, lifts_dyn, "v--", alpha=0.75, label="Lift (MuJoCo step)")
        ax0.set_xlabel("Angle of attack (deg)")
        ax0.set_ylabel("Force (N)")
        ax0.set_title("Test A: Flat Plate RFT Lift & Drag")
        ax0.grid(True, alpha=0.3)
        ax0.legend(fontsize=8)

        ax1.plot(depths, cyl_drags, "o-", label=f"Cylinder (R^2={r2_cyl:.5f})")
        ax1.plot(depths, wedge_drags, "s-", label=f"STL Wedge (R^2={r2_wedge:.5f})")
        ax1.set_xlabel("Burial depth (m)")
        ax1.set_ylabel("Horizontal Drag Force (N)")
        ax1.set_title("Test B: Depth Scaling (Cylinder & STL Wedge)")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=9)

        fig.tight_layout()
        out_img = ROOT_DIR / "reports" / "validation" / "validation_rft_benchmarks.png"
        out_img.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_img, dpi=150)
        print(f"Saved benchmark plot to {out_img}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Granular RFT validation suite")
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save benchmark curves to validation_rft_benchmarks.png",
    )
    args = parser.parse_args()
    run_all_and_report(make_plot=args.plot)
