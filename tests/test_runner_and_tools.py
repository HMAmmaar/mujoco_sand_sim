#!/usr/bin/env python3
"""Unit tests for flexible controllers, model inspector, filtering, telemetry, plotting, and video."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile

import mujoco
import numpy as np
import pytest

from granular_mujoco import (
    GranularEngine,
    GranularMedium,
    SimulationConfig,
    SurfaceDiscretizer,
    format_inspection_report,
    inspect_model,
    make_control_callback,
    rpm_to_rad_s,
    run_simulation,
)
from granular_mujoco.runner import _MotionTracker, _update_scene_overlays
import run_granular_sim


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def test_control_modes_and_actuator_subset() -> None:
    """Verify manual, const (+/- RPM), sine, ramp, and --actuators subsetting."""
    model = mujoco.MjModel.from_xml_path(str(MODELS_DIR / "articulated_swimmer.xml"))
    data = mujoco.MjData(model)

    # 1. manual mode returns None and never overwrites user/slider ctrl
    assert make_control_callback(model, ctrl_mode="manual") is None
    data.ctrl[:] = [0.25, -0.35, 0.45]
    assert np.allclose(data.ctrl, [0.25, -0.35, 0.45])

    # 2. const mode with positive and negative RPM + actuator subsetting
    data.ctrl[:] = 0.0
    cb_rpm = make_control_callback(
        model,
        ctrl_mode="const",
        ctrl_rpm=-60.0,
        actuator_names=["act_1", "act_3"],
    )
    assert cb_rpm is not None
    cb_rpm(model, data)
    expected_rad_s = rpm_to_rad_s(-60.0)
    assert math.isclose(expected_rad_s, -2.0 * math.pi, rel_tol=1e-12)
    assert math.isclose(data.ctrl[0], expected_rad_s, rel_tol=1e-12)
    assert data.ctrl[1] == 0.0  # untouched
    assert math.isclose(data.ctrl[2], expected_rad_s, rel_tol=1e-12)

    # 3. sine mode with phase offset
    cb_sine = make_control_callback(
        model,
        ctrl_mode="sine",
        sin_amp=0.8,
        sin_freq=2.0,
        sin_phase=0.5,
        actuator_names=["act_2", "act_3"],
    )
    assert cb_sine is not None
    data.time = 0.125  # quarter period at 2 Hz => sin(pi/2) = 1
    data.ctrl[:] = 0.0
    cb_sine(model, data)
    assert data.ctrl[0] == 0.0
    assert math.isclose(data.ctrl[1], 0.8 * math.sin(math.pi / 2.0), rel_tol=1e-9)
    assert math.isclose(data.ctrl[2], 0.8 * math.sin(math.pi / 2.0 - 0.5), rel_tol=1e-9)

    # 4. ramp mode linearly scales from 0 to target over ramp_time
    cb_ramp = make_control_callback(
        model, ctrl_mode="ramp", ctrl_value=2.0, ramp_time=1.0
    )
    assert cb_ramp is not None
    for t_val, exp_val in [(0.0, 0.0), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 2.0)]:
        data.time = t_val
        cb_ramp(model, data)
        assert np.allclose(data.ctrl, exp_val)

    # 5. Unknown actuator name raises clear ValueError
    with pytest.raises(ValueError, match="Unknown actuator"):
        make_control_callback(model, ctrl_mode="const", actuator_names=["nonexistent"])


def test_model_inspector_and_warnings(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify inspect_model structure, warnings (<6 patches & large patch_size), and CLI."""
    swimmer = mujoco.MjModel.from_xml_path(str(MODELS_DIR / "articulated_swimmer.xml"))
    rep = inspect_model(swimmer, target_patch_size=0.015)
    assert rep["overview"]["nbodies"] == 4
    assert rep["overview"]["nactuators"] == 3
    assert rep["overview"]["total_rft_patches"] > 100
    assert rep["overview"]["total_mass_kg"] > 0.0
    text = format_inspection_report(rep)
    assert "=== Model Overview ===" in text
    assert "link_0" in text
    assert "act_1" in text

    # Oversized patch_size + tiny tetrahedron mesh triggers patch-size & <6 patches warnings
    tiny_xml = """
    <mujoco>
      <asset>
        <mesh name="tet" vertex="0 0 0  0.01 0 0  0 0.01 0  0 0 0.01"/>
      </asset>
      <worldbody>
        <body name="tiny_tet" pos="0 0 0">
          <freejoint/>
          <geom name="tet_geom" type="mesh" mesh="tet" mass="0.05"/>
        </body>
      </worldbody>
    </mujoco>
    """
    tiny_model = mujoco.MjModel.from_xml_string(tiny_xml)
    disc_coarse = SurfaceDiscretizer(target_patch_size=0.05)
    rep_tiny = inspect_model(tiny_model, discretizer=disc_coarse)
    assert any("large relative to body" in w for w in rep_tiny["warnings"])
    assert any("< 6" in w for w in rep_tiny["warnings"])

    # CLI --inspect returns 0 and prints tables
    rc = run_granular_sim.main(
        ["--model", str(MODELS_DIR / "articulated_swimmer.xml"), "--inspect"]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "=== Bodies ===" in captured.out
    assert "=== Actuators ===" in captured.out


def test_geom_filtering_and_ignore_noncolliding() -> None:
    """Verify include_geoms, exclude_geoms, and ignore_noncolliding."""
    xml = """
    <mujoco>
      <worldbody>
        <body name="probe" pos="0 0 0">
          <freejoint/>
          <geom name="main_shell" type="box" size="0.05 0.05 0.05" mass="1.0" contype="1" conaffinity="1"/>
          <geom name="visual_fin" type="box" size="0.04 0.01 0.04" mass="0.1" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)

    eng_all = GranularEngine(model, target_patch_size=0.025)
    assert set(eng_all.patches.geom_summary.keys()) == {0, 1}

    eng_coll_only = GranularEngine(
        model, target_patch_size=0.025, ignore_noncolliding=True
    )
    assert list(eng_coll_only.patches.geom_summary.keys()) == [0]

    eng_excl = GranularEngine(
        model, target_patch_size=0.025, exclude_geoms=["visual_fin"]
    )
    assert list(eng_excl.patches.geom_summary.keys()) == [0]

    eng_incl = GranularEngine(
        model, target_patch_size=0.025, include_geoms=["visual_fin"]
    )
    assert list(eng_incl.patches.geom_summary.keys()) == [1]


def test_locomotion_benchmark_gravity_plot_and_video() -> None:
    """Verify locomotion telemetry, COT, gravity=0 override, overlays, PNG plot, and MP4."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        plot_file = tmp / "summary.png"
        csv_file = tmp / "telemetry.csv"
        video_file = tmp / "swimmer.mp4"

        cfg = SimulationConfig(
            model_path=str(MODELS_DIR / "articulated_swimmer.xml"),
            surface_z=0.10,
            duration=0.6,
            headless=True,
            ctrl_mode="sine",
            sin_ctrl_amp=0.55,
            sin_ctrl_freq=2.0,
            gravity=0.0,  # Neutral-buoyancy planar test
            show_forces=True,
            show_patches=True,
            track_body="link_0",
            output_path=str(csv_file),
            plot_path=str(plot_file),
            record_path=str(video_file),
            video_fps=15,
            video_width=320,
            video_height=240,
        )
        logger, summary = run_simulation(cfg)

        # Under gravity=0 there is no downward gravitational sinking (free-surface
        # slip-wedge lift may gently raise the oscillating swimmer, dz >= 0),
        # while RFT drag/propulsion and COT remain active via 9.81 sand overburden.
        arr = logger.to_arrays()
        assert summary["displacement_m"][2] >= -1e-4
        assert summary["tracked_body"] == "link_0"
        assert summary["path_length_m"] > 0.0
        assert summary["total_mechanical_work_J"] > 0.0
        assert summary["total_granular_work_J"] > 0.0
        assert summary["cost_of_transport"] is not None
        assert summary["cost_of_transport"] > 0.0
        assert set(summary["per_actuator"].keys()) == {"act_1", "act_2", "act_3"}
        for astats in summary["per_actuator"].values():
            assert astats["peak_force_or_torque"] > 0.0
            assert astats["rms_force_or_torque"] > 0.0
            assert astats["mechanical_work_J"] > 0.0
        assert arr["tracked_vel"].shape == (len(arr["time"]), 3)

        # Outputs created and non-empty
        assert csv_file.exists() and csv_file.stat().st_size > 100
        assert plot_file.exists() and plot_file.stat().st_size > 5000
        assert video_file.exists() and video_file.stat().st_size > 2000

        # Verify neutral-buoyancy planar drag under gravity=0 vs falling/settling under 9.81
        ball_xml = tmp / "ball.xml"
        ball_xml.write_text(
            """
            <mujoco>
              <option timestep="0.002" integrator="implicitfast"/>
              <worldbody>
                <body name="ball" pos="0 0 0.06">
                  <freejoint/>
                  <geom type="sphere" size="0.03" mass="0.5"/>
                </body>
              </worldbody>
            </mujoco>
            """,
            encoding="utf-8",
        )
        _, sum_g0 = run_simulation(
            SimulationConfig(model_path=str(ball_xml), surface_z=0.0, duration=0.3, gravity=0.0)
        )
        _, sum_g9 = run_simulation(
            SimulationConfig(model_path=str(ball_xml), surface_z=0.0, duration=0.3, gravity=9.81)
        )
        assert abs(sum_g0["displacement_m"][2]) < 1e-6
        assert sum_g9["displacement_m"][2] < -0.02

    # Also verify _MotionTracker + _update_scene_overlays with grid, trail, forces, and patches
    model = mujoco.MjModel.from_xml_path(str(MODELS_DIR / "articulated_swimmer.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    eng = GranularEngine(
        model,
        medium=GranularMedium.dry_sand(surface_z=0.10),
        cache_patch_vis=True,
    )
    tracker = _MotionTracker(model, data, tracked_body_id=1, tracked_body_name="link_0")
    data.qpos[0] = 0.15
    data.qvel[0] = 0.2
    data.time = 1.0
    mujoco.mj_forward(model, data)
    eng.apply_forces(data)
    left_txt, right_txt = tracker.viewer_texts(data, eng)
    assert "Net Dist / Path" in left_txt
    assert "0.150 m" in right_txt
    assert "0.200 m/s" in right_txt

    scn = mujoco.MjvScene(model, maxgeom=500)
    n_added = _update_scene_overlays(
        scn,
        data,
        eng,
        surface_z=0.10,
        tracked_body_id=1,
        show_forces=True,
        force_scale=0.01,
        show_patches=True,
        show_grid=True,
        show_trail=True,
        grid_spacing=0.10,
        tracker=tracker,
        reset_scene=True,
    )
    assert n_added > 20  # sand slab + stationary grid + START pin + trail + force arrows + patches
