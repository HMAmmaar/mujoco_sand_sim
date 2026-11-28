"""
A/B/C/D ablation test of v4.2 burrowing fixes on burrowing_robot_v4_1.xml:
  - Test A (Fix #1): Flip Paddle_Flap hinge stop so flaps lock open on the FAST outer
                     power stroke (-60 RPM) and fold flat on the slow inner return stroke.
  - Test B (Fix #1 + #2): Also slim the rigid Paddle_Base block into a thin 6mm clevis
                          and move that blade area onto the folding Paddle_Flap (1.25x span).
  - Test C (Fix #1 + #2 + #3/#4): Also replace the symmetric blunt fairing with an
                          asymmetric sandfish-wedge fairing (sharp 30 deg downward-sloping
                          nose + blunt/stepped anchoring tail) sized to fit Case_Base/Top.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from granular_mujoco import SimulationConfig, run_simulation

MODELS = ROOT / "models"
V41_MODELS = MODELS / "v4_1"
BASE_V41_XML = V41_MODELS / "v4.1.0_baseline" / "v4.1.0_baseline.xml"


def write_binary_stl(path: Path, triangles: np.ndarray) -> None:
    """Write (N, 3, 3) float32 triangles to a binary STL file (in mm)."""
    tris = np.asarray(triangles, dtype=np.float32)
    n = tris.shape[0]
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    normals = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(lens > 1e-12, normals / np.maximum(lens, 1e-12), 0.0).astype(np.float32)

    with open(path, "wb") as f:
        f.write(b"v4.2 asymmetric sandfish fairing STL".ljust(80, b"\x00"))
        f.write(struct.pack("<I", n))
        dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
        buf = np.zeros(n, dtype=dt)
        buf["n"] = normals
        buf["v"] = tris
        f.write(buf.tobytes())


def build_sandfish_fairing_stl(path: Path) -> None:
    """Build a watertight asymmetric sandfish-wedge fairing STL (in native STL mm frame).

    Native STL frame:
      X: longitudinal (-X rear, +X nose). Case_Base/Top sits in X in [-50, +26.5].
      Y: vertical thickness. Case + linkages sit in Y in [-16, +16].
      Z: lateral width. Case sits in Z in [1, 63] (centered at Z = 32.0).

    Design features:
      - Sharp 28 deg horizontal wedge nose extending to X = +78 mm (cuts forward drag).
      - Downward-sloping top nose bevel (sandfish snout: nose tip at Y = -10 mm instead of 0)
        to generate downward granular lift and counter free-surface surfacing!
      - Blunt/flared rear tail at X = -58 mm (resists backward slip during recovery stroke).
    """
    zc = 32.0
    # Cross-section stations along X: (x, y_bot, y_top, half_z)
    # Ordered from tail (-X) to nose (+X)
    stations = [
        (-58.0, -17.0,  17.0, 34.0),  # Blunt/flared anchoring tail (high -X drag!)
        (-52.0, -16.5,  16.5, 33.0),  # Rear gearbox envelope
        ( 26.0, -16.5,  16.5, 33.0),  # Front of gearbox (fits Case X=[-50, 26.5], Z=[1, 63])
        ( 52.0, -15.5,   4.0, 18.0),  # Top slopes down steeply (sandfish snout!)
        ( 76.0, -13.0,  -8.0,  4.0),  # Sharp horizontal + downward-angled nose tip
    ]

    # Build 8-point chamfered octagon rings per station for smooth closed watertight mesh
    def ring_pts(x, yb, yt, hz):
        # 8 vertices CCW when viewed from +X (so outward normals point out!)
        # Wait: verify orientation by signed volume after building!
        cz = zc
        cy = 0.5 * (yb + yt)
        hy = 0.5 * (yt - yb)
        ch_y = 0.30 * hy
        ch_z = 0.25 * hz
        return np.array([
            [x, yb,        cz - hz + ch_z],
            [x, yb,        cz + hz - ch_z],
            [x, yb + ch_y, cz + hz       ],
            [x, yt - ch_y, cz + hz       ],
            [x, yt,        cz + hz - ch_z],
            [x, yt,        cz - hz + ch_z],
            [x, yt - ch_y, cz - hz       ],
            [x, yb + ch_y, cz - hz       ],
        ], dtype=np.float64)

    rings = [ring_pts(*s) for s in stations]
    tris = []

    # Side quads between consecutive rings
    for r0, r1 in zip(rings[:-1], rings[1:]):
        m = len(r0)
        for i in range(m):
            j = (i + 1) % m
            tris.append([r0[i], r0[j], r1[j]])
            tris.append([r0[i], r1[j], r1[i]])

    # Tail cap (at rings[0], normal pointing -X)
    c_tail = rings[0].mean(axis=0)
    m = len(rings[0])
    for i in range(m):
        j = (i + 1) % m
        tris.append([c_tail, rings[0][j], rings[0][i]])

    # Nose cap (at rings[-1], normal pointing +X)
    c_nose = rings[-1].mean(axis=0)
    for i in range(m):
        j = (i + 1) % m
        tris.append([c_nose, rings[-1][i], rings[-1][j]])

    tris_arr = np.asarray(tris, dtype=np.float64)
    # Check signed volume and flip winding if negative so all normals point strictly outward
    vol = np.sum(np.einsum("ij,ij->i", tris_arr[:, 0], np.cross(tris_arr[:, 1], tris_arr[:, 2]))) / 6.0
    if vol < 0:
        tris_arr = tris_arr[:, [0, 2, 1], :]
        vol = -vol
    print(f"Built sandfish fairing STL: {len(tris_arr)} tris, volume={vol/1000.0:.1f} cm^3")
    write_binary_stl(path, tris_arr)


def make_variant_xml(
    base_xml: str,
    flip_stop: bool = False,
    slim_paddle_base: bool = False,
    flap_scale_x: float = 1.0,
    use_sandfish_fairing: bool = False,
) -> str:
    xml = base_xml
    if flip_stop:
        # Lock open at 0 rad against fast outer (-X) stroke; fold to +1.45 rad on slow inner (+X) recovery
        xml = xml.replace(
            'range="-1.45 0.0" damping="0.001" stiffness="0.0005"',
            'range="0.0 1.45" damping="0.0005" stiffness="0.0"',
        )
    if slim_paddle_base:
        # Replace bulky 27.3 x 41.8mm rigid Paddle_Base wall with a slim 6mm-wide hinge clevis
        xml = xml.replace(
            '<geom name="g_paddle_base_top" type="mesh" mesh="m_paddle_base" pos="0 0.0 0" euler="3.14159265 0 0" rgba="0.95 0.55 0.15 1"/>',
            '<geom name="g_paddle_base_top" type="box" pos="0.078 -0.018 0" size="0.005 0.018 0.003" rgba="0.95 0.55 0.15 1"/>',
        )
        xml = xml.replace(
            '<geom name="g_paddle_base_bot" type="mesh" mesh="m_paddle_base" pos="0 0.0 0" euler="3.14159265 0 0" rgba="0.95 0.55 0.15 1"/>',
            '<geom name="g_paddle_base_bot" type="box" pos="0.078 -0.018 0" size="0.005 0.018 0.003" rgba="0.95 0.55 0.15 1"/>',
        )
    if flap_scale_x != 1.0:
        sx = 0.001 * flap_scale_x
        xml = xml.replace(
            '<mesh name="m_paddle_flap"  file="Paddle_Flap_v4.1.stl"      scale="0.001 0.001 0.001"/>',
            f'<mesh name="m_paddle_flap"  file="Paddle_Flap_v4.1.stl"      scale="{sx:.6f} 0.001 0.001"/>',
        )
    if use_sandfish_fairing:
        xml = xml.replace(
            '<mesh name="m_fairing_top"  file="Fairing_Top_v4.1.stl"      scale="0.001 0.001 0.001"/>',
            '<mesh name="m_fairing_v4_2" file="../../mujoco_sand_sim/models/v4_1/v4.1.5_full_sandfish/v4.1.5_fairing_sandfish.stl" scale="0.001 0.001 0.001"/>',
        )
        xml = xml.replace(
            '<geom name="g_fairing_top"  type="mesh" mesh="m_fairing_top"  rgba="0.22 0.55 0.78 0.90"/>\n      <geom name="g_fairing_base" type="mesh" mesh="m_fairing_base" rgba="0.18 0.45 0.68 0.90"/>',
            '<geom name="g_fairing_v4_2" type="mesh" mesh="m_fairing_v4_2" density="450" rgba="0.20 0.62 0.85 0.90"/>',
        )
    return xml


def run_case(name: str, xml_path: Path, rpm: float, record: bool = False):
    run_dir = xml_path.parent
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = SimulationConfig(
        model_path=str(xml_path),
        surface_z=0.06,
        target_patch_size=0.02,
        duration=4.0,
        headless=True,
        ignore_noncolliding=True,
        ctrl_mode="ramp",
        ctrl_rpm=rpm,
        ramp_time=0.3,
        actuators=["crank_motor"],
        show_forces=True,
        grid_spacing=0.05,
        video_width=960,
        video_height=720,
        video_fps=30,
        plot_path=str(run_dir / f"{name}_report.png") if record else None,
        record_path=str(run_dir / f"{name}.mp4") if record else None,
        output_path=str(run_dir / f"{name}_log.npz"),
    )
    _, s = run_simulation(cfg)
    dx, dy, dz = [v * 1000.0 for v in s["displacement_m"]]
    pk_tq = s["per_actuator"]["crank_motor"]["peak_force_or_torque"]
    cot = s["cost_of_transport"]
    print(
        f"{name:28s} | dX={dx:+6.2f}mm | dZ={dz:+6.2f}mm | "
        f"path={s['path_length_m']*1000:5.1f}mm | fwd_spd={s['avg_forward_speed_mps']*1000:+5.2f}mm/s | "
        f"peakTq={pk_tq:.3f}Nm | COT={cot if cot else -1:6.1f}"
    )
    return s


def main() -> None:
    base_xml = BASE_V41_XML.read_text(encoding="utf-8")
    sandfish_stl = V41_MODELS / "v4.1.5_full_sandfish" / "v4.1.5_fairing_sandfish.stl"
    sandfish_stl.parent.mkdir(parents=True, exist_ok=True)
    build_sandfish_fairing_stl(sandfish_stl)

    def make_cfg(rng: str, stiff: str, sandfish: bool, flap_scale: float = 1.25, density: int = 1100) -> str:
        txt = make_variant_xml(
            base_xml,
            flip_stop=False,
            slim_paddle_base=True,
            flap_scale_x=flap_scale,
            use_sandfish_fairing=sandfish,
        )
        txt = txt.replace('density="450"', f'density="{density}"')
        txt = txt.replace(
            'range="-1.45 0.0" damping="0.001" stiffness="0.0005"',
            f'range="{rng}" damping="0.0005" stiffness="{stiff}"',
        )
        return txt

    cases = [
        ("v4.1.6_fwd60_passive", make_cfg("-1.45 0.0", "0.0005", sandfish=True), +60.0),
        ("v4.1.7_fwd60_spring",  make_cfg("-1.10 0.0", "0.05",   sandfish=True), +60.0),
        ("v4.1.8_rev60_spring",  make_cfg("-1.10 0.0", "0.05",   sandfish=True), -60.0),
        ("v4.1.9_fwd60_v41hull", make_cfg("-1.10 0.0", "0.05",   sandfish=False), +60.0),
    ]

    print("\n=== RUNNING 4.0s PHASE-FIXED ABLATION (depth=60mm) ===")
    for name, txt, rpm in cases:
        run_dir = V41_MODELS / name
        run_dir.mkdir(parents=True, exist_ok=True)
        p = run_dir / f"{name}.xml"
        p.write_text(txt, encoding="utf-8")
        run_case(name, p, rpm=rpm, record=False)


if __name__ == "__main__":
    main()
