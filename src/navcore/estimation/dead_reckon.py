"""Pure inertial dead-reckoning fallback estimator."""

from __future__ import annotations

import math

import numpy as np

from navcore.config import NoiseParams
from navcore.math_utils import GRAVITY_NED, wrap_angle


class DeadReckon:
    """Inertial-only integration used as a baseline and fallback estimator."""

    def __init__(self, noise: NoiseParams | None = None) -> None:
        self.noise = noise or NoiseParams()
        self.pos = np.zeros(3, dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.euler = np.zeros(3, dtype=np.float64)

    def update(self, accel: np.ndarray, gyro: np.ndarray, dt: float) -> None:
        """Advance position, velocity, and Euler attitude by one step dt."""
        if dt <= 0.0:
            return
        phi, theta, psi = self.euler
        cp, sp = math.cos(phi), math.sin(phi)
        ct, st = math.cos(theta), math.sin(theta)
        cy, sy = math.cos(psi), math.sin(psi)

        r_bn = np.array(
            [
                [ct * cy, sp * st * cy - cp * sy, cp * st * cy + sp * sy],
                [ct * sy, sp * st * sy + cp * cy, cp * st * sy - sp * cy],
                [-st, sp * ct, cp * ct],
            ],
            dtype=np.float64,
        )

        acc_ned = r_bn @ accel + GRAVITY_NED
        self.pos += self.vel * dt + 0.5 * acc_ned * (dt**2)
        self.vel += acc_ned * dt

        if abs(ct) < 1e-6:
            ct = 1e-6 if ct >= 0.0 else -1e-6
        t_inv = np.array(
            [
                [1.0, sp * st / ct, cp * st / ct],
                [0.0, cp, -sp],
                [0.0, sp / ct, cp / ct],
            ],
            dtype=np.float64,
        )
        self.euler = self.euler + (t_inv @ gyro) * dt
        self.euler = np.array([wrap_angle(float(a)) for a in self.euler], dtype=np.float64)

    def reset(self) -> None:
        """Reset dead-reckoning state to origin."""
        self.pos.fill(0.0)
        self.vel.fill(0.0)
        self.euler.fill(0.0)
