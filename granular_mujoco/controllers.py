"""Flexible, robot-agnostic actuator control modes for MuJoCo simulations."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import mujoco
import numpy as np

from .granular_engine import ControlCallback


VALID_CTRL_MODES = ("manual", "const", "sine", "ramp")


def rpm_to_rad_s(rpm: float) -> float:
    """Convert revolutions per minute to radians per second."""
    return float(rpm) * (2.0 * math.pi / 60.0)


def resolve_actuator_indices(
    model: mujoco.MjModel,
    actuator_names: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Resolve actuator indices from names, or return all ``0..nu-1`` if ``None``."""
    if actuator_names is None:
        return np.arange(model.nu, dtype=np.int32)

    available = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"actuator_{i}"
        for i in range(model.nu)
    ]
    indices: list[int] = []
    for name in actuator_names:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, str(name))
        if aid < 0:
            raise ValueError(
                f"Unknown actuator {name!r}. Available actuators: {available}"
            )
        indices.append(int(aid))
    return np.asarray(indices, dtype=np.int32)


def make_sinusoidal_callback(
    amplitude: float,
    frequency_hz: float,
    phase_step: float = 0.8,
    actuator_indices: Optional[np.ndarray] = None,
) -> ControlCallback:
    """Create a generic sinusoidal traveling-wave actuator callback."""
    omega = 2.0 * math.pi * float(frequency_hz)
    amp = float(amplitude)
    pstep = float(phase_step)

    def _cb(model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if model.nu == 0:
            return
        idx = (
            np.arange(model.nu, dtype=np.int32)
            if actuator_indices is None
            else actuator_indices
        )
        if idx.size == 0:
            return
        phase_idx = np.arange(idx.size, dtype=np.float64)
        data.ctrl[idx] = amp * np.sin(omega * data.time - pstep * phase_idx)

    return _cb


def make_control_callback(
    model: mujoco.MjModel,
    ctrl_mode: str = "manual",
    ctrl_value: float = 0.0,
    ctrl_rpm: Optional[float] = None,
    sin_amp: float = 0.0,
    sin_freq: float = 1.5,
    sin_phase: float = 0.8,
    ramp_time: float = 1.0,
    actuator_names: Optional[Sequence[str]] = None,
) -> Optional[ControlCallback]:
    """Build a control callback for ``manual``, ``const``, ``sine``, or ``ramp`` mode.

    In ``manual`` mode, returns ``None`` so ``data.ctrl`` is never overwritten
    (allowing interactive MuJoCo viewer Control sliders to drive actuators live).
    """
    mode = str(ctrl_mode).lower()
    if mode not in VALID_CTRL_MODES:
        raise ValueError(
            f"Unsupported ctrl_mode {ctrl_mode!r}; expected one of {VALID_CTRL_MODES}"
        )

    if mode == "manual":
        return None

    act_idx = resolve_actuator_indices(model, actuator_names)
    if act_idx.size == 0 or model.nu == 0:
        return None

    if mode == "sine":
        return make_sinusoidal_callback(
            amplitude=sin_amp,
            frequency_hz=sin_freq,
            phase_step=sin_phase,
            actuator_indices=act_idx,
        )

    target = rpm_to_rad_s(ctrl_rpm) if ctrl_rpm is not None else float(ctrl_value)

    if mode == "const":

        def _const_cb(_m: mujoco.MjModel, data: mujoco.MjData) -> None:
            data.ctrl[act_idx] = target

        return _const_cb

    # mode == "ramp"
    t_ramp = float(ramp_time)

    def _ramp_cb(_m: mujoco.MjModel, data: mujoco.MjData) -> None:
        frac = 1.0 if t_ramp <= 0.0 else min(1.0, max(0.0, float(data.time) / t_ramp))
        data.ctrl[act_idx] = frac * target

    return _ramp_cb
