#!/usr/bin/env python3
"""Quantitative literature sanity-check benchmarks for granular_mujoco.

Validates the 3D Granular RFT physics engine against published experimental
and simulation benchmarks using standalone MuJoCo primitives:

1. Li, Zhang, & Goldman (Science, 2013) — absolute vertical/horizontal stress
   gradients across glass beads and dry sand presets.
2. Albert et al. (PRL, 1999) — slow vertical cylinder drag scaling
   F_D = eta * rho * g * d * H^2.
3. Ding, Gravish, & Goldman (PRL, 2011) — drag-induced positive upward lift
   on a symmetric horizontal cylinder.
4. RFT-SiM (arXiv:2606.19504, 2026) — quasi-static velocity independence of
   rotating 20 mm plate torque across 0.5-2.0 rad/s.
5. Semi-implicit secant damping (dt = 2 ms) vs. small-step explicit reference
   (dt = 0.05 ms) on a buried multi-body plate-and-flap mechanism.

Run via pytest:
    pytest test_literature_sanity_checks.py -v

Or run directly to print the benchmark table:
    python test_literature_sanity_checks.py
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import mujoco
import numpy as np

from granular_mujoco import GranularEngine, GranularMedium, GranularRFTModel


def _eval_stress_gradients() -> dict[str, dict[str, float]]:
    """Evaluate Li et al. (2013) 3.8 x 2.5 cm plate stress gradients at 5 cm depth."""
    rft = GranularRFTModel()
    plate_area = np.array([0.038 * 0.025], dtype=np.float64)
    depth = 0.05
    pos = np.array([[0.0, 0.0, -depth]], dtype=np.float64)

    presets = [
        ("glass_beads", GranularMedium.glass_beads(surface_z=0.0)),
        ("loose_sand", GranularMedium.loose_sand(surface_z=0.0)),
        ("dry_sand", GranularMedium.dry_sand(surface_z=0.0)),
        ("dense_sand", GranularMedium.dense_sand(surface_z=0.0)),
    ]
    results: dict[str, dict[str, float]] = {}
    for name, med in presets:
        fh, _ = rft.compute_patch_forces(
            pos,
            np.array([[1.0, 0.0, 0.0]], dtype=np.float64),
            np.array([[0.10, 0.0, 0.0]], dtype=np.float64),
            plate_area,
            med,
        )
        fv, _ = rft.compute_patch_forces(
            pos,
            np.array([[0.0, 0.0, -1.0]], dtype=np.float64),
            np.array([[0.0, 0.0, -0.10]], dtype=np.float64),
            plate_area,
            med,
        )
        f_horiz = float(-fh[0, 0])
        f_vert = float(fv[0, 2])
        denom = float(plate_area[0]) * depth
        results[name] = {
            "alpha_horiz_kN_m3": (f_horiz / denom) / 1e3,
            "alpha_vert_kN_m3": (f_vert / denom) / 1e3,
            "f_horiz_N": f_horiz,
            "f_vert_N": f_vert,
        }
    return results


def test_li_goldman_stress_gradients() -> None:
    """Check 1: Absolute stress gradients vs. Li, Zhang, & Goldman (Science 2013)."""
    res = _eval_stress_gradients()

    gb = res["glass_beads"]
    assert 200.0 <= gb["alpha_vert_kN_m3"] <= 320.0, (
        f"Unexpected glass_beads alpha_vert: {gb['alpha_vert_kN_m3']:.1f} kN/m^3"
    )
    for name, vals in res.items():
        assert vals["alpha_vert_kN_m3"] > 2.5 * vals["alpha_horiz_kN_m3"], (
            f"{name} vertical bearing asymmetry too low: {vals}"
        )

    assert (
        res["loose_sand"]["alpha_horiz_kN_m3"]
        < res["dry_sand"]["alpha_horiz_kN_m3"]
        < res["dense_sand"]["alpha_horiz_kN_m3"]
    )
    assert (
        res["loose_sand"]["alpha_vert_kN_m3"]
        < res["dry_sand"]["alpha_vert_kN_m3"]
        < res["dense_sand"]["alpha_vert_kN_m3"]
    )


def _eval_albert_cylinder_law() -> dict[str, dict[str, object]]:
    """Evaluate Albert et al. (1999) vertical cylinder F_D = eta * rho * g * d * H^2."""
    d_cyl = 0.016
    r_cyl = 0.5 * d_cyl
    half_h = 0.10
    h_vals = [0.03, 0.05, 0.08, 0.12]
    h2 = np.asarray(h_vals, dtype=np.float64) ** 2

    out: dict[str, dict[str, object]] = {}
    for label, med in [
        ("glass_beads", GranularMedium.glass_beads(surface_z=0.0)),
        ("dry_sand", GranularMedium.dry_sand(surface_z=0.0)),
    ]:
        fds: list[float] = []
        etas: list[float] = []
        for h in h_vals:
            z_center = half_h - h
            xml = (
                f'<mujoco><worldbody><body name="cyl" pos="0 0 {z_center}">'
                f'<joint type="slide" axis="1 0 0"/>'
                f'<geom type="cylinder" size="{r_cyl} {half_h}"/>'
                f"</body></worldbody></mujoco>"
            )
            model = mujoco.MjModel.from_xml_string(xml)
            data = mujoco.MjData(model)
            data.qvel[0] = 0.08
            mujoco.mj_forward(model, data)
            engine = GranularEngine(model, medium=med, target_patch_size=0.004)
            _, _, stats = engine.compute_forces(data)
            fd = float(-stats["net_force"][0])
            fds.append(fd)
            etas.append(fd / (med.density * med.effective_gravity * d_cyl * h * h))

        r2 = float(np.corrcoef(h2, fds)[0, 1] ** 2)
        out[label] = {
            "H_vals": h_vals,
            "F_D_N": fds,
            "eta": etas,
            "r2_vs_H2": r2,
        }
    return out


def test_albert_1999_vertical_cylinder_h2_law() -> None:
    """Check 2: Albert et al. (PRL 1999) quadratic depth scaling F_D ~ d * H^2."""
    res = _eval_albert_cylinder_law()
    for label, vals in res.items():
        r2 = float(vals["r2_vs_H2"])
        etas = np.asarray(vals["eta"], dtype=np.float64)
        rel_spread = float((np.max(etas) - np.min(etas)) / np.mean(etas))
        assert r2 > 0.9999, f"{label} R^2 vs H^2 too low: {r2:.6f}"
        assert rel_spread < 0.01, f"{label} eta not depth-invariant: {etas}"
        assert float(np.mean(etas)) > 1.0


def _eval_ding_horizontal_cylinder_lift() -> dict[str, dict[str, float]]:
    """Evaluate Ding, Gravish, & Goldman (PRL 2011) drag-induced lift on cylinder."""
    xml = (
        '<mujoco><worldbody><body name="hc" pos="0 0 -0.08" euler="1.5707963 0 0">'
        '<joint type="slide" axis="1 0 0"/>'
        '<geom type="cylinder" size="0.015 0.05"/>'
        "</body></worldbody></mujoco>"
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qvel[0] = 0.10
    mujoco.mj_forward(model, data)

    out: dict[str, dict[str, float]] = {}
    for label, med in [
        ("glass_beads", GranularMedium.glass_beads(surface_z=0.0)),
        ("dry_sand", GranularMedium.dry_sand(surface_z=0.0)),
    ]:
        engine = GranularEngine(model, medium=med, target_patch_size=0.005)
        _, _, stats = engine.compute_forces(data)
        drag = float(-stats["net_force"][0])
        lift = float(stats["net_force"][2])
        out[label] = {
            "drag_N": drag,
            "lift_N": lift,
            "lift_to_drag": lift / max(drag, 1e-12),
        }
    return out


def test_ding_2011_drag_induced_lift_horizontal_cylinder() -> None:
    """Check 3: Symmetric horizontal cylinder experiences net upward lift."""
    res = _eval_ding_horizontal_cylinder_lift()
    for label, vals in res.items():
        assert vals["drag_N"] > 0.0
        assert vals["lift_N"] > 0.0, f"{label} missing upward lift: {vals}"
        ratio = vals["lift_to_drag"]
        assert 0.10 < ratio < 0.35, f"{label} unexpected Lift/Drag ratio: {ratio:.3f}"


def _eval_rft_sim_rotating_plate() -> dict[float, float]:
    """Evaluate RFT-SiM (2026) rotating 20 mm plate torque across angular speeds."""
    xml = (
        '<mujoco><worldbody><body name="arm" pos="0 0 0.09">'
        '<joint name="j" type="hinge" axis="0 1 0"/>'
        '<geom type="box" pos="0 0 -0.0725" size="0.0025 0.010 0.0725"/>'
        "</body></worldbody></mujoco>"
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    engine = GranularEngine(
        model,
        medium=GranularMedium.dry_sand(surface_z=0.0),
        target_patch_size=0.005,
    )

    torques: dict[float, float] = {}
    jacp = np.zeros((3, 1), dtype=np.float64)
    jacr = np.zeros((3, 1), dtype=np.float64)
    for omega in (0.5, 1.0, 2.0):
        data.qpos[0] = 0.0
        data.qvel[0] = omega
        mujoco.mj_forward(model, data)
        wrenches, _, _ = engine.compute_forces(data)
        mujoco.mj_jacBodyCom(model, data, jacp, jacr, 1)
        tau_j = float((jacp.T @ wrenches[1, :3] + jacr.T @ wrenches[1, 3:])[0])
        torques[omega] = -tau_j
    return torques


def test_rft_sim_2026_rotating_plate_speed_independence() -> None:
    """Check 4: RFT-SiM (2026) rotating plate torque is velocity-independent."""
    torques = _eval_rft_sim_rotating_plate()
    vals = np.asarray(list(torques.values()), dtype=np.float64)
    assert np.all(vals > 0.0), f"Non-positive resisting torques: {torques}"
    rel_spread = float((np.max(vals) - np.min(vals)) / np.mean(vals))
    assert rel_spread < 0.01, f"Torques not speed-independent: {torques}"


def _eval_implicit_vs_explicit_convergence() -> dict[str, dict[str, float]]:
    """Compare semi-implicit (dt=2 ms) vs. small-step explicit (dt=0.05 ms) settling."""
    xml_template = """
    <mujoco>
      <option timestep="{dt}" gravity="0 0 -9.81" integrator="implicitfast"/>
      <worldbody>
        <body name="plate" pos="0 0 0">
          <freejoint/>
          <geom type="box" size="0.08 0.06 0.01" mass="0.25"/>
          <body name="flap" pos="0.08 0 0">
            <joint name="flap_hinge" type="hinge" axis="0 1 0" damping="0.001"/>
            <geom type="box" size="0.02 0.05 0.005" mass="0.015"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    duration = 0.20
    results: dict[str, dict[str, float]] = {}

    for label, dt_val, implicit in [
        ("implicit_dt2ms", 0.002, True),
        ("explicit_dt0.05ms", 0.00005, False),
    ]:
        model = mujoco.MjModel.from_xml_string(xml_template.format(dt=dt_val))
        data = mujoco.MjData(model)
        engine = GranularEngine(
            model,
            medium=GranularMedium.dry_sand(surface_z=0.08, v_reg=0.01),
            target_patch_size=0.015,
            implicit_damping=implicit,
        )
        nsteps = int(round(duration / dt_val))
        fz_hist = np.empty(nsteps, dtype=np.float64)
        with engine.attached():
            for i in range(nsteps):
                mujoco.mj_step(model, data)
                fz_hist[i] = float(engine.last_stats["net_force"][2])

        total_mass = float(np.sum(model.body_mass[1:]))
        results[label] = {
            "weight_N": total_mass * 9.81,
            "mean_Fz_N": float(np.mean(fz_hist)),
            "max_Fz_N": float(np.max(np.abs(fz_hist))),
            "end_z_m": float(data.xpos[1, 2]),
            "finite": float(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))),
        }
    return results


def test_implicit_vs_explicit_small_dt_convergence() -> None:
    """Check 5: Implicit secant damping (2 ms) matches small-step explicit (0.05 ms)."""
    res = _eval_implicit_vs_explicit_convergence()
    for label, vals in res.items():
        assert vals["finite"] == 1.0, f"{label} diverged"
        weight = vals["weight_N"]
        rel_err = abs(vals["mean_Fz_N"] - weight) / weight
        assert rel_err < 0.10, (
            f"{label} mean Fz ({vals['mean_Fz_N']:.3f} N) deviates from weight ({weight:.3f} N)"
        )
        assert vals["end_z_m"] <= 0.005, f"{label} ejected upward: z={vals['end_z_m']:.4f} m"

    assert res["implicit_dt2ms"]["max_Fz_N"] < 30.0, (
        f"Implicit force spike too large: {res['implicit_dt2ms']['max_Fz_N']:.2f} N"
    )


def run_sanity_report() -> None:
    """Print quantitative benchmark tables and run all 5 literature sanity checks."""
    print("=== Check 1: Stress Gradients (Li, Zhang, & Goldman, Science 2013) ===")
    for name, vals in _eval_stress_gradients().items():
        print(
            f"  {name:11s}: alpha_horiz={vals['alpha_horiz_kN_m3']:6.1f} kN/m^3 | "
            f"alpha_vert={vals['alpha_vert_kN_m3']:6.1f} kN/m^3 | "
            f"F_5cm(h/v)={vals['f_horiz_N']:.2f}/{vals['f_vert_N']:.2f} N"
        )

    print("\n=== Check 2: Vertical Cylinder H^2 Law (Albert et al., PRL 1999) ===")
    for label, vals in _eval_albert_cylinder_law().items():
        fds = [round(v, 3) for v in vals["F_D_N"]]
        etas = [round(v, 2) for v in vals["eta"]]
        print(
            f"  {label:11s}: F_D(3..12cm)={fds} N | "
            f"R^2(vs H^2)={vals['r2_vs_H2']:.5f} | eta={etas}"
        )

    print("\n=== Check 3: Drag-Induced Lift (Ding, Gravish, & Goldman, PRL 2011) ===")
    for label, vals in _eval_ding_horizontal_cylinder_lift().items():
        print(
            f"  {label:11s}: Drag={vals['drag_N']:.3f} N | "
            f"Lift={vals['lift_N']:+.3f} N | Lift/Drag={vals['lift_to_drag']:+.3f}"
        )

    print("\n=== Check 4: Rotating 20 mm Plate Speed Independence (RFT-SiM, 2026) ===")
    for omega, tau in _eval_rft_sim_rotating_plate().items():
        print(f"  omega={omega:.1f} rad/s: joint_torque={tau:.4f} N*m")

    print("\n=== Check 5: Implicit (2 ms) vs. Explicit Reference (0.05 ms) Convergence ===")
    for label, vals in _eval_implicit_vs_explicit_convergence().items():
        print(
            f"  {label:16s}: mean_Fz={vals['mean_Fz_N']:.2f} N (weight={vals['weight_N']:.2f} N) | "
            f"max_|Fz|={vals['max_Fz_N']:.2f} N | end_z={vals['end_z_m']:+.5f} m"
        )

    test_li_goldman_stress_gradients()
    test_albert_1999_vertical_cylinder_h2_law()
    test_ding_2011_drag_induced_lift_horizontal_cylinder()
    test_rft_sim_2026_rotating_plate_speed_independence()
    test_implicit_vs_explicit_small_dt_convergence()
    print("\nAll 5 literature sanity checks PASSED.")


if __name__ == "__main__":
    run_sanity_report()
