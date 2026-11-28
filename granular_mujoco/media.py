"""Granular medium definitions and soil mechanics parameterizations."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Optional


@dataclass(frozen=True)
class GranularMedium:
    """Physical and empirical RFT parameters for a granular medium.

    Depth is measured downward from ``surface_z`` in world coordinates:
    ``depth = max(0.0, surface_z - z_world)``.

    Attributes:
        density: Bulk density ``rho`` in kg/m^3.
        friction_angle_deg: Internal friction angle ``phi`` in degrees.
        cohesion: Soil cohesion ``c`` in Pa (0 for dry cohesionless sand).
        surface_z: World Z coordinate of the free granular surface in meters.
        gravity: Gravitational acceleration ``g`` in m/s^2. If ``None``, the
            engine infers ``abs(model.opt.gravity[2])`` (falling back to 9.81).
        scaling_factor: Dimensionless Goldman/Li empirical RFT scaling factor ``zeta``.
        surface_friction_ratio: Ratio ``delta / phi`` determining geom-grain wall
            friction ``mu_w = tan(delta)``.
        gamma0_deg: Characteristic intrusion wedge angle ``gamma_0`` in degrees
            (Maladen / Li et al. empirical RFT angular curve).
        downward_asymmetry: Bearing stress multiplier for downward-facing surfaces
            (``n_z = -1``) relative to horizontal intrusion (``n_z = 0``).
        upward_asymmetry: Overburden relief multiplier for upward-facing surfaces
            (``n_z = +1``) relative to horizontal intrusion (``n_z = 0``).
        free_surface_lift_coeff: Upward slip-wedge shear deflection coefficient on
            horizontally pushing faces near a free surface.
        v_reg: Regularization speed ``v_0`` (m/s) for smooth ``tanh(|v| / v_0)``
            transition near zero velocity.
        cohesion_ramp_depth: Depth scale (m) over which cohesion stress ramps
            smoothly from 0 at the free surface.
        max_stress: Optional upper clamp on normal stress (Pa) for extreme impacts.
    """

    density: float = 1500.0
    friction_angle_deg: float = 30.0
    cohesion: float = 0.0
    surface_z: float = 0.0
    gravity: Optional[float] = 9.81
    scaling_factor: float = 1.0
    surface_friction_ratio: float = 0.5
    gamma0_deg: float = 65.0
    downward_asymmetry: float = 3.2
    upward_asymmetry: float = 0.35
    free_surface_lift_coeff: float = 0.20
    v_reg: float = 0.01
    cohesion_ramp_depth: float = 0.005
    max_stress: Optional[float] = None

    def __post_init__(self) -> None:
        if self.density <= 0.0:
            raise ValueError(f"density must be positive, got {self.density}")
        if not (0.0 < self.friction_angle_deg < 60.0):
            raise ValueError(
                f"friction_angle_deg must be in (0, 60), got {self.friction_angle_deg}"
            )
        if self.cohesion < 0.0:
            raise ValueError(f"cohesion must be non-negative, got {self.cohesion}")
        if self.gravity is not None and self.gravity < 0.0:
            raise ValueError(f"gravity must be non-negative, got {self.gravity}")
        if self.scaling_factor <= 0.0:
            raise ValueError(
                f"scaling_factor must be positive, got {self.scaling_factor}"
            )
        if not (0.0 <= self.surface_friction_ratio <= 1.5):
            raise ValueError(
                "surface_friction_ratio must be in [0, 1.5], "
                f"got {self.surface_friction_ratio}"
            )
        if not (0.0 < self.gamma0_deg < 90.0):
            raise ValueError(
                f"gamma0_deg must be in (0, 90), got {self.gamma0_deg}"
            )
        if self.downward_asymmetry <= 0.0 or self.upward_asymmetry < 0.0:
            raise ValueError("asymmetry multipliers must be positive/non-negative")
        if self.free_surface_lift_coeff < 0.0:
            raise ValueError("free_surface_lift_coeff must be non-negative")
        if self.v_reg <= 0.0:
            raise ValueError(f"v_reg must be positive, got {self.v_reg}")
        if self.cohesion_ramp_depth <= 0.0:
            raise ValueError(
                f"cohesion_ramp_depth must be positive, got {self.cohesion_ramp_depth}"
            )
        if self.max_stress is not None and self.max_stress <= 0.0:
            raise ValueError(f"max_stress must be positive, got {self.max_stress}")

    @property
    def friction_angle_rad(self) -> float:
        """Internal friction angle in radians."""
        return math.radians(self.friction_angle_deg)

    @property
    def gamma0_rad(self) -> float:
        """Characteristic RFT wedge angle in radians."""
        return math.radians(self.gamma0_deg)

    @property
    def passive_earth_pressure_coeff(self) -> float:
        """Rankine passive earth pressure coefficient ``K_p = (1 + sin(phi)) / (1 - sin(phi))``."""
        sin_phi = math.sin(self.friction_angle_rad)
        return (1.0 + sin_phi) / (1.0 - sin_phi)

    @property
    def wall_friction_coeff(self) -> float:
        """Geom-grain Coulomb friction coefficient ``mu_w = tan(delta)``."""
        delta = self.surface_friction_ratio * self.friction_angle_rad
        return math.tan(delta)

    @property
    def effective_gravity(self) -> float:
        """Resolved gravitational acceleration in m/s^2."""
        return 9.81 if self.gravity is None else float(self.gravity)

    @property
    def stress_gradient(self) -> float:
        """Hydrostatic-like RFT stress gradient ``alpha_0`` in N/m^3."""
        kp = self.passive_earth_pressure_coeff
        return self.scaling_factor * self.density * self.effective_gravity * (kp ** 2)

    @property
    def cohesive_stress_scale(self) -> float:
        """Rankine passive cohesive stress scale ``2 * c * K_p^1.5 * zeta`` in Pa."""
        if self.cohesion == 0.0:
            return 0.0
        kp = self.passive_earth_pressure_coeff
        return self.scaling_factor * 2.0 * self.cohesion * (kp ** 1.5)

    def with_updates(self, **kwargs) -> "GranularMedium":
        """Return a copy of this medium with selected parameters updated."""
        return replace(self, **kwargs)

    @classmethod
    def dry_sand(
        cls,
        surface_z: float = 0.0,
        density: float = 1500.0,
        friction_angle_deg: float = 30.0,
        **kwargs,
    ) -> "GranularMedium":
        """Preset for standard dry quartz sand."""
        return cls(
            density=density,
            friction_angle_deg=friction_angle_deg,
            cohesion=0.0,
            surface_z=surface_z,
            **kwargs,
        )

    @classmethod
    def loose_sand(cls, surface_z: float = 0.0, **kwargs) -> "GranularMedium":
        """Preset for loosely packed dry sand."""
        return cls(
            density=1380.0,
            friction_angle_deg=27.0,
            cohesion=0.0,
            surface_z=surface_z,
            scaling_factor=0.85,
            **kwargs,
        )

    @classmethod
    def dense_sand(cls, surface_z: float = 0.0, **kwargs) -> "GranularMedium":
        """Preset for densely packed dry sand."""
        return cls(
            density=1680.0,
            friction_angle_deg=36.0,
            cohesion=0.0,
            surface_z=surface_z,
            scaling_factor=1.15,
            **kwargs,
        )

    @classmethod
    def glass_beads(cls, surface_z: float = 0.0, **kwargs) -> "GranularMedium":
        """Preset for monodisperse glass beads (Goldman Lab benchmark)."""
        return cls(
            density=1520.0,
            friction_angle_deg=24.0,
            cohesion=0.0,
            surface_z=surface_z,
            surface_friction_ratio=0.4,
            gamma0_deg=16.0,
            **kwargs,
        )

    @classmethod
    def cohesive_soil(
        cls,
        surface_z: float = 0.0,
        cohesion: float = 500.0,
        **kwargs,
    ) -> "GranularMedium":
        """Preset for lightly cohesive sandy loam."""
        return cls(
            density=1650.0,
            friction_angle_deg=28.0,
            cohesion=cohesion,
            surface_z=surface_z,
            **kwargs,
        )
