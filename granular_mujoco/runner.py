"""Batch and interactive MuJoCo simulation runner, telemetry logger, plotting, and video capture."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Optional, Sequence

import mujoco
import numpy as np

from .controllers import make_control_callback, make_sinusoidal_callback
from .discretizer import SurfaceDiscretizer
from .granular_engine import ControlCallback, GranularEngine
from .media import GranularMedium


@dataclass
class SimulationConfig:
    """Configuration for running any MuJoCo model inside a granular medium."""

    model_path: str
    surface_z: float = 0.0
    density: float = 1500.0
    friction_angle_deg: float = 30.0
    cohesion: float = 0.0
    v_reg: float = 0.01
    target_patch_size: float = 0.015
    duration: float = 5.0
    substeps: int = 1
    headless: bool = True
    realtime: bool = True
    log_interval: int = 1

    # Filtering
    include_bodies: Optional[Sequence[str]] = None
    exclude_bodies: Optional[Sequence[str]] = None
    include_geoms: Optional[Sequence[str]] = None
    exclude_geoms: Optional[Sequence[str]] = None
    ignore_noncolliding: bool = False

    # Control
    ctrl_mode: str = "manual"
    ctrl_value: float = 0.0
    ctrl_rpm: Optional[float] = None
    sin_ctrl_amp: float = 0.0
    sin_ctrl_freq: float = 1.5
    sin_ctrl_phase: float = 0.8
    ramp_time: float = 1.0
    actuators: Optional[Sequence[str]] = None

    # Environment & tracking
    gravity: Optional[float] = None
    track_body: Optional[str] = None

    # 3D Visualization overlays
    show_forces: bool = False
    force_scale: float = 0.005
    show_patches: bool = False
    show_hud: bool = True
    show_grid: bool = True
    show_trail: bool = True
    grid_spacing: float = 0.10

    # Outputs
    output_path: Optional[str] = None
    plot_path: Optional[str] = None
    record_path: Optional[str] = None
    video_fps: int = 30
    video_width: int = 640
    video_height: int = 480
    camera: Optional[str] = None


def resolve_tracked_body(
    model: mujoco.MjModel, track_body: Optional[str] = None
) -> tuple[int, str]:
    """Resolve the body ID and name to track for locomotion benchmarking."""
    if track_body is not None:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(track_body))
        if bid < 0:
            available = [
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or f"body_{i}"
                for i in range(1, model.nbody)
            ]
            raise ValueError(
                f"Unknown track_body {track_body!r}. Available bodies: {available}"
            )
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
        return int(bid), name

    for bid in range(1, model.nbody):
        if int(model.body_dofnum[bid]) > 0:
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
            return int(bid), name

    if model.nbody > 1:
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, 1) or "body_1"
        return 1, name
    return 0, "world"


def _body_com_velocity(
    model: mujoco.MjModel, data: mujoco.MjData, body_id: int
) -> np.ndarray:
    """Compute world-frame linear velocity of ``body_id`` COM from ``data.cvel``."""
    if body_id <= 0:
        return np.zeros(3, dtype=np.float64)
    omega = data.cvel[body_id, :3]
    v_sub = data.cvel[body_id, 3:]
    sub_com = data.subtree_com[int(model.body_rootid[body_id])]
    b_com = data.xipos[body_id]
    return v_sub + np.cross(omega, b_com - sub_com)


class SimulationLogger:
    """Telemetry recorder for kinematics, wrenches, actuator work, and COT."""

    def __init__(
        self, model: mujoco.MjModel, track_body: Optional[str] = None
    ) -> None:
        self.model = model
        self.tracked_body_id, self.tracked_body_name = resolve_tracked_body(
            model, track_body
        )
        self.time: list[float] = []
        self.qpos: list[np.ndarray] = []
        self.qvel: list[np.ndarray] = []
        self.body_xpos: list[np.ndarray] = []
        self.body_xfrc: list[np.ndarray] = []
        self.tracked_vel: list[np.ndarray] = []
        self.net_force: list[np.ndarray] = []
        self.net_torque: list[np.ndarray] = []
        self.granular_power: list[float] = []
        self.actuator_power: list[float] = []
        self.actuator_force: list[np.ndarray] = []
        self.actuator_velocity: list[np.ndarray] = []
        self.ctrl: list[np.ndarray] = []
        self.num_submerged: list[int] = []

    def record(self, data: mujoco.MjData, stats: dict[str, Any]) -> None:
        self.time.append(float(data.time))
        self.qpos.append(data.qpos.copy())
        self.qvel.append(data.qvel.copy())
        self.body_xpos.append(data.xpos.copy())
        self.body_xfrc.append(data.xfrc_applied.copy())
        self.tracked_vel.append(_body_com_velocity(self.model, data, self.tracked_body_id))
        self.net_force.append(np.asarray(stats["net_force"], dtype=np.float64).copy())
        self.net_torque.append(np.asarray(stats["net_torque"], dtype=np.float64).copy())
        self.granular_power.append(float(stats["dissipated_power"]))

        if self.model.nu > 0:
            af = data.actuator_force.copy()
            av = data.actuator_velocity.copy()
            ct = data.ctrl.copy()
            act_pwr = float(np.sum(np.abs(af * av)))
        else:
            af = np.zeros((0,), dtype=np.float64)
            av = np.zeros((0,), dtype=np.float64)
            ct = np.zeros((0,), dtype=np.float64)
            act_pwr = 0.0

        self.actuator_force.append(af)
        self.actuator_velocity.append(av)
        self.ctrl.append(ct)
        self.actuator_power.append(act_pwr)
        self.num_submerged.append(int(stats["num_submerged"]))

    def to_arrays(self) -> dict[str, np.ndarray]:
        if not self.time:
            return {"time": np.zeros((0,), dtype=np.float64)}
        return {
            "time": np.asarray(self.time, dtype=np.float64),
            "qpos": np.asarray(self.qpos, dtype=np.float64),
            "qvel": np.asarray(self.qvel, dtype=np.float64),
            "body_xpos": np.asarray(self.body_xpos, dtype=np.float64),
            "body_xfrc": np.asarray(self.body_xfrc, dtype=np.float64),
            "tracked_vel": np.asarray(self.tracked_vel, dtype=np.float64),
            "net_force": np.asarray(self.net_force, dtype=np.float64),
            "net_torque": np.asarray(self.net_torque, dtype=np.float64),
            "granular_power": np.asarray(self.granular_power, dtype=np.float64),
            "actuator_power": np.asarray(self.actuator_power, dtype=np.float64),
            "actuator_force": np.asarray(self.actuator_force, dtype=np.float64),
            "actuator_velocity": np.asarray(self.actuator_velocity, dtype=np.float64),
            "ctrl": np.asarray(self.ctrl, dtype=np.float64),
            "num_submerged": np.asarray(self.num_submerged, dtype=np.int32),
        }

    def summary(self, reference_gravity: float = 9.81) -> dict[str, Any]:
        arr = self.to_arrays()
        t = arr["time"]
        if t.size == 0:
            return {"samples": 0}

        nf = arr["net_force"]
        nt = arr["net_torque"]
        pos = arr["body_xpos"][:, self.tracked_body_id, :]
        disp = pos[-1] - pos[0]
        net_dist = float(np.linalg.norm(disp))
        horiz_dist = float(np.hypot(disp[0], disp[1]))
        if pos.shape[0] > 1:
            path_len = float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)))
        else:
            path_len = 0.0

        sim_dt = float(t[-1] - t[0]) if t.size > 1 else float(t[-1])
        denom_t = max(sim_dt, 1e-12)
        avg_fwd_speed = float(disp[0] / denom_t)
        avg_net_speed = float(net_dist / denom_t)
        avg_path_speed = float(path_len / denom_t)

        if t.size > 1:
            mech_work = float(np.trapezoid(arr["actuator_power"], t))
            gran_work = float(np.trapezoid(arr["granular_power"], t))
        else:
            mech_work = 0.0
            gran_work = 0.0

        total_mass = (
            float(np.sum(self.model.body_mass[1:])) if self.model.nbody > 1 else 0.0
        )
        g_ref = float(reference_gravity) if reference_gravity > 0.0 else 9.81
        cot_net = (
            float(mech_work / (total_mass * g_ref * net_dist))
            if total_mass > 0.0 and net_dist > 1e-6
            else None
        )
        cot_path = (
            float(mech_work / (total_mass * g_ref * path_len))
            if total_mass > 0.0 and path_len > 1e-6
            else None
        )

        per_actuator: dict[str, dict[str, float]] = {}
        if self.model.nu > 0:
            af = arr["actuator_force"]
            av = arr["actuator_velocity"]
            for i in range(self.model.nu):
                aname = (
                    mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                    or f"actuator_{i}"
                )
                fi = af[:, i]
                pi = np.abs(fi * av[:, i])
                work_i = float(np.trapezoid(pi, t)) if t.size > 1 else 0.0
                per_actuator[aname] = {
                    "peak_force_or_torque": float(np.max(np.abs(fi))),
                    "rms_force_or_torque": float(np.sqrt(np.mean(fi * fi))),
                    "mechanical_work_J": work_i,
                }

        return {
            "samples": int(t.size),
            "sim_time_s": float(t[-1]),
            "tracked_body": self.tracked_body_name,
            "total_mass_kg": total_mass,
            "displacement_m": [float(v) for v in disp],
            "net_distance_m": net_dist,
            "horizontal_distance_m": horiz_dist,
            "path_length_m": path_len,
            "avg_forward_speed_mps": avg_fwd_speed,
            "avg_net_speed_mps": avg_net_speed,
            "avg_path_speed_mps": avg_path_speed,
            "mean_net_force_N": np.mean(nf, axis=0).tolist(),
            "max_net_force_N": float(np.max(np.linalg.norm(nf, axis=1))),
            "mean_net_torque_Nm": np.mean(nt, axis=0).tolist(),
            "mean_granular_power_W": float(np.mean(arr["granular_power"])),
            "mean_actuator_power_W": float(np.mean(arr["actuator_power"])),
            "total_granular_work_J": gran_work,
            "total_mechanical_work_J": mech_work,
            "cost_of_transport": cot_net,
            "cost_of_transport_path": cot_path,
            "per_actuator": per_actuator,
            "mean_submerged_patches": float(np.mean(arr["num_submerged"])),
        }

    def save_npz(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **self.to_arrays())
        return out

    def save_csv(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        arr = self.to_arrays()
        if arr["time"].size == 0:
            out.write_text("time\n", encoding="utf-8")
            return out
        pos = arr["body_xpos"][:, self.tracked_body_id, :]
        vel = arr["tracked_vel"]
        table = np.column_stack(
            [
                arr["time"],
                pos,
                vel,
                arr["net_force"],
                arr["net_torque"],
                arr["granular_power"],
                arr["actuator_power"],
                arr["num_submerged"],
            ]
        )
        header = (
            "time,track_x,track_y,track_z,track_vx,track_vy,track_vz,"
            "fx,fy,fz,tx,ty,tz,granular_power_W,actuator_power_W,num_submerged"
        )
        np.savetxt(out, table, delimiter=",", header=header, comments="")
        return out


class _MotionTracker:
    """Tracks live displacement, path length, speed, and trajectory trail."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        tracked_body_id: int,
        tracked_body_name: str,
        max_trail_points: int = 240,
    ) -> None:
        self.model = model
        self.body_id = int(tracked_body_id)
        self.body_name = str(tracked_body_name)
        self.max_trail_points = max(10, int(max_trail_points))

        p0 = (
            data.xpos[self.body_id].copy()
            if 0 < self.body_id < data.xpos.shape[0]
            else np.zeros(3, dtype=np.float64)
        )
        self.start_pos = p0.copy()
        self.prev_pos = p0.copy()
        self.last_pos = p0.copy()
        self.last_vel = np.zeros(3, dtype=np.float64)
        self.path_length = 0.0
        self.trail: list[np.ndarray] = [p0.copy()]
        self.last_time = float(data.time)
        self.last_force_mag = 0.0

    def update(self, data: mujoco.MjData, engine: GranularEngine) -> dict[str, Any]:
        pos = (
            data.xpos[self.body_id].copy()
            if 0 < self.body_id < data.xpos.shape[0]
            else np.zeros(3, dtype=np.float64)
        )
        vel = _body_com_velocity(self.model, data, self.body_id)
        step_dist = float(np.linalg.norm(pos - self.prev_pos))
        self.path_length += step_dist
        self.prev_pos = pos.copy()
        self.last_pos = pos
        self.last_vel = vel
        self.last_time = float(data.time)
        nf = engine.last_stats.get("net_force")
        self.last_force_mag = float(np.linalg.norm(nf)) if nf is not None else 0.0

        if float(np.linalg.norm(pos - self.trail[-1])) >= 0.008:
            self.trail.append(pos.copy())
            if len(self.trail) > self.max_trail_points:
                # Keep start point + decimate older trail uniformly
                self.trail = [self.trail[0]] + self.trail[1::2]

        disp = pos - self.start_pos
        net_dist = float(np.linalg.norm(disp))
        horiz_dist = float(math.hypot(disp[0], disp[1]))
        speed = float(np.linalg.norm(vel))
        t_el = max(self.last_time, 1e-9) if self.last_time > 1e-6 else 0.0
        avg_speed = net_dist / t_el if t_el > 0.0 else 0.0
        avg_fwd = float(disp[0]) / t_el if t_el > 0.0 else 0.0
        return {
            "time": self.last_time,
            "pos": pos,
            "disp": disp,
            "net_dist": net_dist,
            "horiz_dist": horiz_dist,
            "path_len": self.path_length,
            "vel": vel,
            "speed": speed,
            "avg_speed": avg_speed,
            "avg_fwd": avg_fwd,
            "force_mag": self.last_force_mag,
        }

    def viewer_texts(self, data: mujoco.MjData, engine: GranularEngine) -> tuple[str, str]:
        m = self.update(data, engine)
        dx, dy, dz = m["disp"]
        vx = float(m["vel"][0])
        left = "\n".join(
            [
                f"Body ({self.body_name})",
                "Time",
                "Disp (X, Y, Z)",
                "Net Dist / Path",
                "Speed |v| (vx)",
                "Avg Speed (fwd)",
                "Granular |F|",
            ]
        )
        right = "\n".join(
            [
                f"x={m['pos'][0]:+.3f}, y={m['pos'][1]:+.3f}, z={m['pos'][2]:+.3f} m",
                f"{m['time']:.2f} s",
                f"{dx:+.3f}, {dy:+.3f}, {dz:+.3f} m",
                f"{m['net_dist']:.3f} m / {m['path_len']:.3f} m",
                f"{m['speed']:.3f} m/s ({vx:+.3f})",
                f"{m['avg_speed']:.3f} m/s ({m['avg_fwd']:+.3f})",
                f"{m['force_mag']:.1f} N",
            ]
        )
        return left, right

    def hud_lines(self) -> list[str]:
        disp = self.last_pos - self.start_pos
        net_dist = float(np.linalg.norm(disp))
        speed = float(np.linalg.norm(self.last_vel))
        t_el = max(self.last_time, 1e-9) if self.last_time > 1e-6 else 0.0
        avg_spd = net_dist / t_el if t_el > 0.0 else 0.0
        return [
            f"t={self.last_time:.2f}s | body={self.body_name}",
            f"disp=({disp[0]:+.3f}, {disp[1]:+.3f}, {disp[2]:+.3f})m | dist={net_dist:.3f}m (path {self.path_length:.3f}m)",
            f"speed={speed:.3f} m/s (vx={self.last_vel[0]:+.3f}, avg={avg_spd:.3f}) | |F|={self.last_force_mag:.1f}N",
        ]


def _add_line(
    scene: Any,
    idx: int,
    p_from: np.ndarray,
    p_to: np.ndarray,
    width_px: float,
    rgba: np.ndarray,
) -> int:
    if idx >= int(scene.maxgeom):
        return idx
    if float(np.linalg.norm(p_to - p_from)) < 1e-6:
        return idx
    mujoco.mjv_initGeom(
        scene.geoms[idx],
        int(mujoco.mjtGeom.mjGEOM_LINE),
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        rgba,
    )
    mujoco.mjv_connector(
        scene.geoms[idx],
        int(mujoco.mjtGeom.mjGEOM_LINE),
        float(width_px),
        np.asarray(p_from, dtype=np.float64),
        np.asarray(p_to, dtype=np.float64),
    )
    return idx + 1


def _update_scene_overlays(
    scene: Any,
    data: mujoco.MjData,
    engine: GranularEngine,
    surface_z: float,
    tracked_body_id: int = 1,
    show_forces: bool = False,
    force_scale: float = 0.005,
    show_patches: bool = False,
    show_grid: bool = True,
    show_trail: bool = True,
    grid_spacing: float = 0.10,
    tracker: Optional[_MotionTracker] = None,
    reset_scene: bool = True,
) -> int:
    """Append sand slab, stationary world grid, start marker, trail, force arrows, and patches."""
    idx = 0 if reset_scene else int(scene.ngeom)
    maxgeom = int(scene.maxgeom)
    eye3 = np.eye(3, dtype=np.float64).ravel()

    cx, cy = (
        (float(data.xpos[tracked_body_id, 0]), float(data.xpos[tracked_body_id, 1]))
        if 0 < tracked_body_id < data.xpos.shape[0]
        else (0.0, 0.0)
    )
    gs = max(0.02, float(grid_spacing))
    # Snap sand slab & grid window to multiples of gs so grid lines stay stationary in world space
    gx0 = round(cx / gs) * gs
    gy0 = round(cy / gs) * gs
    n_cells = 10
    half_span = n_cells * gs

    if idx < maxgeom:
        mujoco.mjv_initGeom(
            scene.geoms[idx],
            int(mujoco.mjtGeom.mjGEOM_BOX),
            np.array([half_span, half_span, 0.002], dtype=np.float64),
            np.array([gx0, gy0, surface_z - 0.002], dtype=np.float64),
            eye3,
            np.array([0.76, 0.65, 0.42, 0.30], dtype=np.float32),
        )
        idx += 1

    if show_grid:
        z_line = surface_z + 0.0008
        minor_rgba = np.array([0.45, 0.38, 0.25, 0.55], dtype=np.float32)
        major_rgba = np.array([0.25, 0.20, 0.12, 0.85], dtype=np.float32)
        axis_rgba = np.array([0.90, 0.85, 0.70, 0.90], dtype=np.float32)
        label_rgba = np.array([0.95, 0.92, 0.80, 0.95], dtype=np.float32)
        ix_base = round(cx / gs)
        iy_base = round(cy / gs)

        for k in range(-n_cells, n_cells + 1):
            ix = ix_base + k
            x_val = ix * gs
            is_zero = ix == 0
            is_major = ix % 5 == 0
            col = axis_rgba if is_zero else (major_rgba if is_major else minor_rgba)
            w = 2.5 if is_zero else (1.8 if is_major else 1.0)
            idx = _add_line(
                scene,
                idx,
                np.array([x_val, gy0 - half_span, z_line]),
                np.array([x_val, gy0 + half_span, z_line]),
                w,
                col,
            )
            if is_major and idx < maxgeom:
                mujoco.mjv_initGeom(
                    scene.geoms[idx],
                    int(mujoco.mjtGeom.mjGEOM_LABEL),
                    np.zeros(3, dtype=np.float64),
                    np.array([x_val, gy0 - half_span + 0.04, z_line + 0.015], dtype=np.float64),
                    eye3,
                    label_rgba,
                )
                scene.geoms[idx].label = f"x={x_val:+.2f}m"
                idx += 1

        for k in range(-n_cells, n_cells + 1):
            iy = iy_base + k
            y_val = iy * gs
            is_zero = iy == 0
            is_major = iy % 5 == 0
            col = axis_rgba if is_zero else (major_rgba if is_major else minor_rgba)
            w = 2.5 if is_zero else (1.8 if is_major else 1.0)
            idx = _add_line(
                scene,
                idx,
                np.array([gx0 - half_span, y_val, z_line]),
                np.array([gx0 + half_span, y_val, z_line]),
                w,
                col,
            )

    if tracker is not None:
        # Stationary green START pin at initial position
        if idx < maxgeom:
            mujoco.mjv_initGeom(
                scene.geoms[idx],
                int(mujoco.mjtGeom.mjGEOM_SPHERE),
                np.array([0.012, 0.012, 0.012], dtype=np.float64),
                tracker.start_pos,
                eye3,
                np.array([0.20, 0.90, 0.35, 0.90], dtype=np.float32),
            )
            idx += 1
        if idx < maxgeom:
            mujoco.mjv_initGeom(
                scene.geoms[idx],
                int(mujoco.mjtGeom.mjGEOM_LABEL),
                np.zeros(3, dtype=np.float64),
                tracker.start_pos + np.array([0.0, 0.0, 0.035], dtype=np.float64),
                eye3,
                np.array([0.30, 0.95, 0.45, 0.95], dtype=np.float32),
            )
            scene.geoms[idx].label = "START"
            idx += 1

        # Live trajectory trail behind tracked body
        if show_trail and len(tracker.trail) >= 1:
            trail_pts = list(tracker.trail)
            if float(np.linalg.norm(tracker.last_pos - trail_pts[-1])) > 1e-4:
                trail_pts.append(tracker.last_pos)
            trail_rgba = np.array([0.10, 0.85, 1.00, 0.95], dtype=np.float32)
            for p_a, p_b in zip(trail_pts[:-1], trail_pts[1:]):
                if idx >= maxgeom:
                    break
                idx = _add_line(scene, idx, p_a, p_b, 3.0, trail_rgba)

    if show_forces and engine._managed_bodies.size > 0:
        wrenches = engine.last_body_wrenches
        for bid in engine._managed_bodies:
            if idx >= maxgeom:
                break
            f = wrenches[int(bid), :3]
            f_mag = float(np.linalg.norm(f))
            if f_mag < 1e-4:
                continue
            length = min(f_mag * float(force_scale), 2.0)
            if length < 1e-4:
                continue
            p_from = np.asarray(data.xipos[int(bid)], dtype=np.float64)
            p_to = p_from + (f / f_mag) * length
            mujoco.mjv_initGeom(
                scene.geoms[idx],
                int(mujoco.mjtGeom.mjGEOM_ARROW),
                np.zeros(3, dtype=np.float64),
                np.zeros(3, dtype=np.float64),
                eye3,
                np.array([0.95, 0.25, 0.15, 0.90], dtype=np.float32),
            )
            mujoco.mjv_connector(
                scene.geoms[idx],
                int(mujoco.mjtGeom.mjGEOM_ARROW),
                0.007,
                p_from,
                p_to,
            )
            idx += 1

    if show_patches and engine.last_active_patch_pos.shape[0] > 0:
        pts = engine.last_active_patch_pos
        max_pts = min(200, maxgeom - idx)
        if max_pts > 0:
            if pts.shape[0] > max_pts:
                sel = np.linspace(0, pts.shape[0] - 1, max_pts, dtype=np.int32)
                pts = pts[sel]
            sphere_size = np.array([0.004, 0.004, 0.004], dtype=np.float64)
            rgba = np.array([0.15, 0.75, 0.95, 0.85], dtype=np.float32)
            for p in pts:
                if idx >= maxgeom:
                    break
                mujoco.mjv_initGeom(
                    scene.geoms[idx],
                    int(mujoco.mjtGeom.mjGEOM_SPHERE),
                    sphere_size,
                    np.asarray(p, dtype=np.float64),
                    eye3,
                    rgba,
                )
                idx += 1

    scene.ngeom = idx
    return idx


def plot_simulation_summary(
    logger: SimulationLogger,
    summary: dict[str, Any],
    output_path: str | Path,
    surface_z: float = 0.0,
) -> Path:
    """Render a 4-panel engineering summary PNG using a headless Matplotlib canvas."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = logger.to_arrays()
    t = arr["time"]

    fig = Figure(figsize=(12.0, 8.0), dpi=150)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    ax_traj, ax_vel, ax_force, ax_act = axes.ravel()

    if t.size > 0:
        pos = arr["body_xpos"][:, logger.tracked_body_id, :]
        vel = arr["tracked_vel"]
        nf = arr["net_force"]

        # Panel 1: Trajectory X-Y & X-Z
        ax_traj.plot(pos[:, 0], pos[:, 1], label="Y vs X (plan)", color="tab:blue")
        ax_traj.plot(pos[:, 0], pos[:, 2], label="Z vs X (depth)", color="tab:orange")
        ax_traj.axhline(
            surface_z, color="peru", linestyle="--", linewidth=1.0, label="Sand surface Z"
        )
        ax_traj.scatter([pos[0, 0]], [pos[0, 1]], color="green", s=30, zorder=5, label="Start")
        ax_traj.scatter([pos[-1, 0]], [pos[-1, 1]], color="red", s=30, zorder=5, label="End")
        ax_traj.set_xlabel("X position (m)")
        ax_traj.set_ylabel("Y / Z position (m)")
        cot = summary.get("cost_of_transport")
        cot_str = f"COT={cot:.2f}" if cot is not None else "COT=N/A"
        ax_traj.set_title(
            f"Trajectory ({logger.tracked_body_name}, dist={summary.get('net_distance_m', 0.0):.3f} m, {cot_str})"
        )
        ax_traj.grid(True, alpha=0.3)
        ax_traj.legend(fontsize=8)

        # Panel 2: Tracked body velocity
        spd = np.linalg.norm(vel, axis=1)
        ax_vel.plot(t, vel[:, 0], label="vx")
        ax_vel.plot(t, vel[:, 1], label="vy")
        ax_vel.plot(t, vel[:, 2], label="vz")
        ax_vel.plot(t, spd, "k--", linewidth=1.2, label="|v|")
        ax_vel.set_xlabel("Time (s)")
        ax_vel.set_ylabel("Velocity (m/s)")
        ax_vel.set_title(
            f"Velocity (avg fwd={summary.get('avg_forward_speed_mps', 0.0):.3f} m/s)"
        )
        ax_vel.grid(True, alpha=0.3)
        ax_vel.legend(fontsize=8)

        # Panel 3: Net granular forces
        fmag = np.linalg.norm(nf, axis=1)
        ax_force.plot(t, nf[:, 0], label="Fx")
        ax_force.plot(t, nf[:, 1], label="Fy")
        ax_force.plot(t, nf[:, 2], label="Fz")
        ax_force.plot(t, fmag, "k--", linewidth=1.2, label="|F|")
        ax_force.set_xlabel("Time (s)")
        ax_force.set_ylabel("Granular Force (N)")
        ax_force.set_title("Net Granular Reaction Forces")
        ax_force.grid(True, alpha=0.3)
        ax_force.legend(fontsize=8)

        # Panel 4: Actuator forces/torques & power
        af = arr["actuator_force"]
        if af.ndim == 2 and af.shape[1] > 0:
            max_lines = min(af.shape[1], 6)
            for i in range(max_lines):
                aname = (
                    mujoco.mj_id2name(logger.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                    or f"act_{i}"
                )
                ax_act.plot(t, af[:, i], alpha=0.85, label=aname)
            ax_act.set_ylabel("Actuator Force / Torque")
            ax_act.legend(loc="upper left", fontsize=7)
        else:
            ax_act.set_ylabel("Actuator Force (none)")
        ax_pwr = ax_act.twinx()
        ax_pwr.plot(
            t, arr["actuator_power"], "k:", linewidth=1.2, label="Actuator Power (W)"
        )
        ax_pwr.plot(
            t, arr["granular_power"], "r--", linewidth=1.0, alpha=0.75, label="Granular Diss. (W)"
        )
        ax_pwr.set_ylabel("Power (W)")
        ax_pwr.legend(loc="upper right", fontsize=7)
        ax_act.set_xlabel("Time (s)")
        ax_act.set_title(
            f"Actuation & Power (Work={summary.get('total_mechanical_work_J', 0.0):.2f} J)"
        )
        ax_act.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out)
    return out


class _OffscreenRecorder:
    """Offscreen MuJoCo Renderer + OpenCV/imageio MP4 video writer."""

    def __init__(
        self,
        model: mujoco.MjModel,
        output_path: str | Path,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        camera: Optional[str] = None,
        tracked_body_id: int = 1,
        bbox_size: float = 0.5,
    ) -> None:
        self.model = model
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = max(1, int(fps))
        self.renderer = mujoco.Renderer(model, height=self.height, width=self.width)

        self.cam = mujoco.MjvCamera()
        if camera is not None:
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
            if cid < 0:
                self.renderer.close()
                raise ValueError(f"Unknown MuJoCo camera: {camera!r}")
            self.cam.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
            self.cam.fixedcamid = int(cid)
        elif tracked_body_id > 0:
            self.cam.type = int(mujoco.mjtCamera.mjCAMERA_TRACKING)
            self.cam.trackbodyid = int(tracked_body_id)
            self.cam.distance = max(0.45, 2.2 * float(bbox_size))
            self.cam.azimuth = 135.0
            self.cam.elevation = -25.0
        else:
            mujoco.mjv_defaultFreeCamera(model, self.cam)

        self._cv2 = None
        self._writer = None
        self._gif_frames: list[np.ndarray] = []
        suffix = self.output_path.suffix.lower()

        if suffix == ".gif":
            self._mode = "gif"
        else:
            import cv2

            self._cv2 = cv2
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(self.output_path), fourcc, float(self.fps), (self.width, self.height)
            )
            if not writer.isOpened():
                self.renderer.close()
                raise RuntimeError(f"Failed to open VideoWriter for {self.output_path}")
            self._writer = writer
            self._mode = "mp4"

    def capture(
        self,
        data: mujoco.MjData,
        engine: GranularEngine,
        surface_z: float,
        tracked_body_id: int,
        show_forces: bool,
        force_scale: float,
        show_patches: bool,
        show_grid: bool = True,
        show_trail: bool = True,
        grid_spacing: float = 0.10,
        tracker: Optional[_MotionTracker] = None,
        show_hud: bool = True,
    ) -> None:
        self.renderer.update_scene(data, camera=self.cam)
        _update_scene_overlays(
            self.renderer.scene,
            data,
            engine,
            surface_z=surface_z,
            tracked_body_id=tracked_body_id,
            show_forces=show_forces,
            force_scale=force_scale,
            show_patches=show_patches,
            show_grid=show_grid,
            show_trail=show_trail,
            grid_spacing=grid_spacing,
            tracker=tracker,
            reset_scene=False,
        )
        rgb = self.renderer.render()
        if show_hud and tracker is not None:
            rgb = self._draw_hud(rgb, tracker.hud_lines())
        if self._mode == "mp4" and self._writer is not None and self._cv2 is not None:
            bgr = self._cv2.cvtColor(rgb, self._cv2.COLOR_RGB2BGR)
            self._writer.write(bgr)
        elif self._mode == "gif":
            self._gif_frames.append(rgb.copy())

    def _draw_hud(self, rgb: np.ndarray, lines: list[str]) -> np.ndarray:
        if self._cv2 is not None:
            out = rgb.copy()
            cv2 = self._cv2
            box_h = 16 + 18 * len(lines)
            box_w = min(self.width - 12, 520)
            overlay = out.copy()
            cv2.rectangle(overlay, (8, 8), (8 + box_w, 8 + box_h), (15, 18, 24), -1)
            cv2.addWeighted(overlay, 0.65, out, 0.35, 0, out)
            for idx, line in enumerate(lines):
                cv2.putText(
                    out,
                    line,
                    (14, 26 + idx * 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (240, 245, 250),
                    1,
                    cv2.LINE_AA,
                )
            return out
        return rgb

    def close(self) -> None:
        try:
            if self._writer is not None:
                self._writer.release()
                self._writer = None
            if self._mode == "gif" and self._gif_frames:
                from PIL import Image

                imgs = [Image.fromarray(f) for f in self._gif_frames]
                imgs[0].save(
                    self.output_path,
                    save_all=True,
                    append_images=imgs[1:],
                    duration=max(1, int(round(1000.0 / self.fps))),
                    loop=0,
                )
        finally:
            self.renderer.close()


def run_simulation(
    config: SimulationConfig,
    control_callback: Optional[ControlCallback] = None,
) -> tuple[SimulationLogger, dict[str, Any]]:
    """Load any MJCF/XML model and run it in the 3D granular physics engine."""
    model = mujoco.MjModel.from_xml_path(str(config.model_path))

    # Optional gravity override (keep 9.81 m/s^2 sand overburden when model g == 0)
    if config.gravity is not None:
        g_val = float(config.gravity)
        model.opt.gravity[:] = [0.0, 0.0, -g_val if g_val > 0.0 else g_val]

    data = mujoco.MjData(model)
    gz = abs(float(model.opt.gravity[2]))
    sand_gravity = gz if gz > 0.0 else 9.81

    medium = GranularMedium(
        density=config.density,
        friction_angle_deg=config.friction_angle_deg,
        cohesion=config.cohesion,
        surface_z=config.surface_z,
        gravity=sand_gravity,
        v_reg=config.v_reg,
    )
    discretizer = SurfaceDiscretizer(
        target_patch_size=config.target_patch_size,
        include_bodies=config.include_bodies,
        exclude_bodies=config.exclude_bodies,
        include_geoms=config.include_geoms,
        exclude_geoms=config.exclude_geoms,
        ignore_noncolliding=config.ignore_noncolliding,
    )
    engine = GranularEngine(
        model,
        medium=medium,
        discretizer=discretizer,
        cache_patch_vis=bool(config.show_patches),
    )

    if control_callback is None:
        # Preserve legacy SimulationConfig(sin_ctrl_amp=...) callers if ctrl_mode left default
        if config.ctrl_mode == "manual" and config.sin_ctrl_amp != 0.0:
            control_callback = make_sinusoidal_callback(
                amplitude=config.sin_ctrl_amp,
                frequency_hz=config.sin_ctrl_freq,
                phase_step=config.sin_ctrl_phase,
            )
        else:
            control_callback = make_control_callback(
                model,
                ctrl_mode=config.ctrl_mode,
                ctrl_value=config.ctrl_value,
                ctrl_rpm=config.ctrl_rpm,
                sin_amp=config.sin_ctrl_amp,
                sin_freq=config.sin_ctrl_freq,
                sin_phase=config.sin_ctrl_phase,
                ramp_time=config.ramp_time,
                actuator_names=config.actuators,
            )

    logger = SimulationLogger(model, track_body=config.track_body)
    dt = float(model.opt.timestep)
    total_steps = max(1, int(round(config.duration / dt)))
    substeps = max(1, int(config.substeps))
    log_every = max(1, int(config.log_interval))

    recorder: Optional[_OffscreenRecorder] = None
    if config.record_path:
        mujoco.mj_forward(model, data)
        bbox_est = 0.5
        if model.nbody > 1:
            span = np.ptp(data.xpos[1:], axis=0)
            bbox_est = max(0.25, float(np.linalg.norm(span)))
        recorder = _OffscreenRecorder(
            model,
            output_path=config.record_path,
            width=config.video_width,
            height=config.video_height,
            fps=config.video_fps,
            camera=config.camera,
            tracked_body_id=logger.tracked_body_id,
            bbox_size=bbox_est,
        )

    next_frame_t = 0.0
    frame_dt = 1.0 / max(1, int(config.video_fps))
    mujoco.mj_forward(model, data)
    tracker = _MotionTracker(
        model, data, logger.tracked_body_id, logger.tracked_body_name
    )

    wall_start = time.perf_counter()
    try:
        if config.headless:
            with engine.attached(user_control_callback=control_callback):
                mujoco.mj_forward(model, data)
                for step_idx in range(total_steps):
                    mujoco.mj_step(model, data, nstep=substeps)
                    if step_idx % log_every == 0:
                        logger.record(data, engine.last_stats)
                    if recorder is not None:
                        tracker.update(data, engine)
                        if data.time + 1e-9 >= next_frame_t:
                            recorder.capture(
                                data,
                                engine,
                                surface_z=config.surface_z,
                                tracked_body_id=logger.tracked_body_id,
                                show_forces=config.show_forces,
                                force_scale=config.force_scale,
                                show_patches=config.show_patches,
                                show_grid=config.show_grid,
                                show_trail=config.show_trail,
                                grid_spacing=config.grid_spacing,
                                tracker=tracker,
                                show_hud=config.show_hud,
                            )
                            next_frame_t += frame_dt
                    if data.time >= config.duration:
                        break
        else:
            from mujoco import viewer as mj_viewer

            # Do NOT register global mjcb_control while launch_passive is open:
            # MuJoCo's viewer thread holds its internal mutex during UI/sync
            # calls and invoking a Python mjcb_control callback from that thread
            # causes an ABBA GIL deadlock on Windows ("Not Responding").
            mujoco.set_mjcb_control(None)
            mujoco.mj_step1(model, data)
            if control_callback is not None:
                control_callback(model, data)
            engine.apply_forces(data, mode="replace")
            mujoco.mj_forward(model, data)

            render_interval = 1.0 / 30.0
            last_render = time.perf_counter()
            with mj_viewer.launch_passive(model, data) as viewer:
                left_txt, right_txt = tracker.viewer_texts(data, engine)
                with viewer.lock():
                    _update_scene_overlays(
                        viewer.user_scn,
                        data,
                        engine,
                        surface_z=config.surface_z,
                        tracked_body_id=logger.tracked_body_id,
                        show_forces=config.show_forces,
                        force_scale=config.force_scale,
                        show_patches=config.show_patches,
                        show_grid=config.show_grid,
                        show_trail=config.show_trail,
                        grid_spacing=config.grid_spacing,
                        tracker=tracker,
                        reset_scene=True,
                    )
                if config.show_hud:
                    viewer.set_texts(
                        (
                            int(mujoco.mjtFontScale.mjFONTSCALE_150),
                            int(mujoco.mjtGridPos.mjGRID_TOPLEFT),
                            left_txt,
                            right_txt,
                        )
                    )
                viewer.sync()
                step_idx = 0
                while viewer.is_running() and data.time < config.duration:
                    for _ in range(substeps):
                        mujoco.mj_step1(model, data)
                        if control_callback is not None:
                            control_callback(model, data)
                        engine.apply_forces(data, mode="replace")
                        mujoco.mj_step2(model, data)

                    if step_idx % log_every == 0:
                        logger.record(data, engine.last_stats)
                    step_idx += 1

                    if recorder is not None and data.time + 1e-9 >= next_frame_t:
                        tracker.update(data, engine)
                        recorder.capture(
                            data,
                            engine,
                            surface_z=config.surface_z,
                            tracked_body_id=logger.tracked_body_id,
                            show_forces=config.show_forces,
                            force_scale=config.force_scale,
                            show_patches=config.show_patches,
                            show_grid=config.show_grid,
                            show_trail=config.show_trail,
                            grid_spacing=config.grid_spacing,
                            tracker=tracker,
                            show_hud=config.show_hud,
                        )
                        next_frame_t += frame_dt

                    now = time.perf_counter()
                    if now - last_render >= render_interval:
                        left_txt, right_txt = tracker.viewer_texts(data, engine)
                        with viewer.lock():
                            _update_scene_overlays(
                                viewer.user_scn,
                                data,
                                engine,
                                surface_z=config.surface_z,
                                tracked_body_id=logger.tracked_body_id,
                                show_forces=config.show_forces,
                                force_scale=config.force_scale,
                                show_patches=config.show_patches,
                                show_grid=config.show_grid,
                                show_trail=config.show_trail,
                                grid_spacing=config.grid_spacing,
                                tracker=tracker,
                                reset_scene=True,
                            )
                        if config.show_hud:
                            viewer.set_texts(
                                (
                                    int(mujoco.mjtFontScale.mjFONTSCALE_150),
                                    int(mujoco.mjtGridPos.mjGRID_TOPLEFT),
                                    left_txt,
                                    right_txt,
                                )
                            )
                        viewer.sync()
                        last_render = now
                        time.sleep(0.001)

                    if config.realtime:
                        target_wall = data.time
                        elapsed_wall = time.perf_counter() - wall_start
                        if target_wall > elapsed_wall:
                            time.sleep(min(target_wall - elapsed_wall, 0.02))
    finally:
        if recorder is not None:
            recorder.close()

    wall_elapsed = max(time.perf_counter() - wall_start, 1e-9)
    summary = logger.summary(reference_gravity=sand_gravity)
    summary["wall_time_s"] = wall_elapsed
    summary["realtime_factor"] = float(data.time / wall_elapsed)
    summary["num_patches"] = engine.patches.num_patches
    summary["total_area_m2"] = engine.patches.total_area

    if config.output_path:
        out_path = Path(config.output_path)
        if out_path.suffix.lower() == ".csv":
            logger.save_csv(out_path)
        else:
            logger.save_npz(out_path)
        summary["output_path"] = str(out_path)

    if config.plot_path:
        plot_out = plot_simulation_summary(
            logger, summary, config.plot_path, surface_z=config.surface_z
        )
        summary["plot_path"] = str(plot_out)

    if config.record_path:
        summary["record_path"] = str(config.record_path)

    return logger, summary
