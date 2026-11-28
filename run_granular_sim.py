#!/usr/bin/env python3
"""Generic CLI runner & benchmarking suite for 3D Granular Physics in MuJoCo."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

import mujoco

from granular_mujoco import (
    SimulationConfig,
    VALID_CTRL_MODES,
    format_inspection_report,
    inspect_model,
    run_simulation,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run or inspect any MuJoCo MJCF/XML model inside a general-purpose 3D "
            "Granular Resistive Force Theory (RFT) environment."
        )
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to any MuJoCo MJCF (.xml) model file.",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Print model bodies, geoms, joints, actuators, bounding boxes, and RFT patch counts then exit.",
    )

    # Granular media parameters
    media_grp = parser.add_argument_group("Granular Medium")
    media_grp.add_argument(
        "--depth",
        type=float,
        default=0.10,
        help=(
            "Burial depth (m) of world origin Z=0 below the granular free surface "
            "(sets surface_z = depth unless --surface-z is given). Default: 0.10"
        ),
    )
    media_grp.add_argument(
        "--surface-z",
        type=float,
        default=None,
        help="Explicit world Z coordinate (m) of the granular free surface.",
    )
    media_grp.add_argument(
        "--sand-density",
        type=float,
        default=1500.0,
        help="Granular bulk density rho in kg/m^3. Default: 1500.0",
    )
    media_grp.add_argument(
        "--friction-angle",
        type=float,
        default=30.0,
        help="Internal friction angle phi in degrees. Default: 30.0",
    )
    media_grp.add_argument(
        "--cohesion",
        type=float,
        default=0.0,
        help="Soil cohesion c in Pascals. Default: 0.0",
    )
    media_grp.add_argument(
        "--v-reg",
        type=float,
        default=0.01,
        help="Regularization speed v_reg (m/s) near rest. Default: 0.01",
    )
    media_grp.add_argument(
        "--gravity",
        type=float,
        default=None,
        help="Override world gravity magnitude (m/s^2), e.g. 0 for neutral-buoyancy planar tests.",
    )

    # Discretization & filtering
    filt_grp = parser.add_argument_group("Discretization & Filtering")
    filt_grp.add_argument(
        "--patch-size",
        type=float,
        default=0.015,
        help="Target surface discretization patch size in meters. Default: 0.015",
    )
    filt_grp.add_argument(
        "--bodies",
        nargs="+",
        default=None,
        help="Optional subset of body names to couple with granular physics.",
    )
    filt_grp.add_argument(
        "--exclude-bodies",
        nargs="+",
        default=None,
        help="Optional body names to exclude from granular physics.",
    )
    filt_grp.add_argument(
        "--include-geoms",
        nargs="+",
        default=None,
        help="Optional subset of geom names to couple with granular physics.",
    )
    filt_grp.add_argument(
        "--exclude-geoms",
        nargs="+",
        default=None,
        help="Optional geom names to exclude from granular physics.",
    )
    filt_grp.add_argument(
        "--ignore-noncolliding",
        action="store_true",
        help="Skip geoms with contype=0 and conaffinity=0 (visual-only / internal geoms).",
    )

    # Actuator control
    ctrl_grp = parser.add_argument_group("Actuator Control")
    ctrl_grp.add_argument(
        "--ctrl-mode",
        choices=VALID_CTRL_MODES,
        default=None,
        help=(
            "Actuator control mode: manual (default, leaves data.ctrl untouched for live viewer sliders), "
            "const, sine, or ramp."
        ),
    )
    ctrl_grp.add_argument(
        "--ctrl-value",
        type=float,
        default=None,
        help="Target actuator value for const/ramp modes.",
    )
    ctrl_grp.add_argument(
        "--rpm",
        type=float,
        default=None,
        help="Target rotary speed in RPM (converted to rad/s, +/- supported) for const/ramp velocity drives.",
    )
    ctrl_grp.add_argument(
        "--sin-amp",
        type=float,
        default=0.0,
        help="Sinusoidal amplitude for sine mode.",
    )
    ctrl_grp.add_argument(
        "--sin-freq",
        type=float,
        default=1.5,
        help="Sinusoidal frequency in Hz for sine mode. Default: 1.5",
    )
    ctrl_grp.add_argument(
        "--sin-phase",
        type=float,
        default=0.8,
        help="Phase lag (rad) between consecutive actuators in sine mode. Default: 0.8",
    )
    ctrl_grp.add_argument(
        "--ramp-time",
        type=float,
        default=1.0,
        help="Ramp duration (s) from 0 to target in ramp mode. Default: 1.0",
    )
    ctrl_grp.add_argument(
        "--actuators",
        nargs="+",
        default=None,
        help="Apply controller only to these named actuators.",
    )

    # Execution, visualization & outputs
    run_grp = parser.add_argument_group("Simulation, Visualization & Benchmarking")
    run_grp.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help="Simulation duration in seconds. Default: 3.0",
    )
    run_grp.add_argument(
        "--substeps",
        type=int,
        default=1,
        help="Physics substeps per loop iteration. Default: 1",
    )
    mode_group = run_grp.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--view",
        action="store_true",
        help="Launch interactive 3D MuJoCo viewer.",
    )
    mode_group.add_argument(
        "--headless",
        action="store_true",
        help="Run headless batch evaluation without GUI (default).",
    )
    run_grp.add_argument(
        "--no-realtime",
        action="store_true",
        help="Run viewer as fast as possible without real-time pacing.",
    )
    run_grp.add_argument(
        "--show-forces",
        action="store_true",
        help="Render live 3D arrows for each body's net granular force vector.",
    )
    run_grp.add_argument(
        "--force-scale",
        type=float,
        default=0.005,
        help="Arrow length scale in m/N when --show-forces is enabled. Default: 0.005",
    )
    run_grp.add_argument(
        "--show-patches",
        action="store_true",
        help="Render markers on submerged active RFT patches.",
    )
    run_grp.add_argument(
        "--grid-spacing",
        type=float,
        default=0.10,
        help="Stationary world reference grid spacing on the sand bed in meters. Default: 0.10",
    )
    run_grp.add_argument(
        "--no-grid",
        action="store_true",
        help="Disable the stationary world distance grid on the sand surface.",
    )
    run_grp.add_argument(
        "--no-trail",
        action="store_true",
        help="Disable the live trajectory trail behind the tracked body.",
    )
    run_grp.add_argument(
        "--no-hud",
        action="store_true",
        help="Disable the live distance/speed HUD overlay in --view and --record.",
    )
    run_grp.add_argument(
        "--track-body",
        default=None,
        help="Body name to track for displacement, speed, and COT (defaults to first mobile body).",
    )
    run_grp.add_argument(
        "--output",
        default=None,
        help="Optional output telemetry file (.npz or .csv).",
    )
    run_grp.add_argument(
        "--plot",
        default=None,
        help="Save a 4-panel engineering summary plot (.png).",
    )
    run_grp.add_argument(
        "--record",
        default=None,
        help="Record offscreen video (.mp4 or .gif) during simulation.",
    )
    run_grp.add_argument(
        "--video-fps",
        type=int,
        default=30,
        help="Video framerate for --record. Default: 30",
    )
    run_grp.add_argument(
        "--video-width",
        type=int,
        default=640,
        help="Video width in pixels for --record. Default: 640",
    )
    run_grp.add_argument(
        "--video-height",
        type=int,
        default=480,
        help="Video height in pixels for --record. Default: 480",
    )
    run_grp.add_argument(
        "--camera",
        default=None,
        help="Optional named MJCF camera to use for --record.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.ctrl_value is not None and args.rpm is not None:
        parser.error("Specify either --ctrl-value or --rpm, not both.")

    if args.inspect:
        model = mujoco.MjModel.from_xml_path(args.model)
        report = inspect_model(
            model,
            target_patch_size=args.patch_size,
            include_bodies=args.bodies,
            exclude_bodies=args.exclude_bodies,
            include_geoms=args.include_geoms,
            exclude_geoms=args.exclude_geoms,
            ignore_noncolliding=args.ignore_noncolliding,
        )
        print(format_inspection_report(report))
        return 0

    ctrl_mode = args.ctrl_mode
    if ctrl_mode is None:
        if args.sin_amp != 0.0:
            ctrl_mode = "sine"
        elif args.ctrl_value is not None or args.rpm is not None:
            ctrl_mode = "const"
        else:
            ctrl_mode = "manual"

    surface_z = args.surface_z if args.surface_z is not None else args.depth
    headless = not args.view

    config = SimulationConfig(
        model_path=args.model,
        surface_z=surface_z,
        density=args.sand_density,
        friction_angle_deg=args.friction_angle,
        cohesion=args.cohesion,
        v_reg=args.v_reg,
        target_patch_size=args.patch_size,
        duration=args.duration,
        substeps=args.substeps,
        headless=headless,
        realtime=not args.no_realtime,
        include_bodies=args.bodies,
        exclude_bodies=args.exclude_bodies,
        include_geoms=args.include_geoms,
        exclude_geoms=args.exclude_geoms,
        ignore_noncolliding=args.ignore_noncolliding,
        ctrl_mode=ctrl_mode,
        ctrl_value=0.0 if args.ctrl_value is None else args.ctrl_value,
        ctrl_rpm=args.rpm,
        sin_ctrl_amp=args.sin_amp,
        sin_ctrl_freq=args.sin_freq,
        sin_ctrl_phase=args.sin_phase,
        ramp_time=args.ramp_time,
        actuators=args.actuators,
        gravity=args.gravity,
        track_body=args.track_body,
        show_forces=args.show_forces,
        force_scale=args.force_scale,
        show_patches=args.show_patches,
        show_hud=not args.no_hud,
        show_grid=not args.no_grid,
        show_trail=not args.no_trail,
        grid_spacing=args.grid_spacing,
        output_path=args.output,
        plot_path=args.plot,
        record_path=args.record,
        video_fps=args.video_fps,
        video_width=args.video_width,
        video_height=args.video_height,
        camera=args.camera,
    )

    _, summary = run_simulation(config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
