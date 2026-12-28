"""Core mathematical utilities for attitude kinematics, frames, and evaluation."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

GRAVITY_NED = np.array([0.0, 0.0, 9.80665], dtype=np.float64)
R_EARTH = 6371000.0


def wrap_angle(angle_rad: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def skew(v: np.ndarray) -> np.ndarray:
    """Return 3x3 skew-symmetric matrix [v]_x."""
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Return unit quaternion [w, x, y, z] with positive scalar convention optional."""
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return np.asarray(q, dtype=np.float64) / norm


def quat_mult(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 * q2 for [w, x, y, z] quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_inv(q: np.ndarray) -> np.ndarray:
    """Conjugate/inverse of unit quaternion [w, x, y, z]."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_to_dcm(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to rotation matrix R_bn (body -> NED)."""
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_to_euler(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [w, x, y, z] to ZYX Euler angles [roll, pitch, yaw] (rad)."""
    w, x, y, z = quat_normalize(q)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return np.array([roll, pitch, yaw], dtype=np.float64)


def euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert ZYX Euler angles [roll, pitch, yaw] (rad) to unit quaternion [w, x, y, z]."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def wgs84_to_ned(
    lat_deg: float,
    lon_deg: float,
    alt_m: float,
    origin_lat_deg: float,
    origin_lon_deg: float,
    origin_alt_m: float,
) -> np.ndarray:
    """Convert WGS-84 geodetic coordinates to local tangent NED (meters)."""
    d_lat = math.radians(lat_deg - origin_lat_deg)
    d_lon = math.radians(lon_deg - origin_lon_deg)
    lat_ref = math.radians(origin_lat_deg)
    north = d_lat * R_EARTH
    east = d_lon * R_EARTH * math.cos(lat_ref)
    down = -(alt_m - origin_alt_m)
    return np.array([north, east, down], dtype=np.float64)


def ned_to_wgs84(
    pos_ned: np.ndarray,
    origin_lat_deg: float,
    origin_lon_deg: float,
    origin_alt_m: float,
) -> Tuple[float, float, float]:
    """Convert local tangent NED (meters) back to WGS-84 (lat_deg, lon_deg, alt_m)."""
    lat_ref = math.radians(origin_lat_deg)
    d_lat = float(pos_ned[0]) / R_EARTH
    cos_lat = max(abs(math.cos(lat_ref)), 1e-6)
    d_lon = float(pos_ned[1]) / (R_EARTH * cos_lat)
    lat_deg = origin_lat_deg + math.degrees(d_lat)
    lon_deg = origin_lon_deg + math.degrees(d_lon)
    alt_m = origin_alt_m - float(pos_ned[2])
    return lat_deg, lon_deg, alt_m


def umeyama_alignment(
    src: np.ndarray,
    dst: np.ndarray,
    with_scale: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Find optimal R, t, s minimizing ||dst - (s * R @ src + t)||."""
    if src.shape != dst.shape:
        raise ValueError(f"Shape mismatch: {src.shape} vs {dst.shape}")
    n, m = src.shape
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_d = src - mu_src
    dst_d = dst - mu_dst

    sigma_src = max(float(np.sum(src_d**2)) / n, 1e-12)
    cov = (dst_d.T @ src_d) / n
    u_mat, d_vec, vt_mat = np.linalg.svd(cov)

    s_mat = np.eye(m)
    if np.linalg.det(u_mat) * np.linalg.det(vt_mat) < 0.0:
        s_mat[m - 1, m - 1] = -1.0

    rot = u_mat @ s_mat @ vt_mat
    scale = float(np.trace(np.diag(d_vec) @ s_mat) / sigma_src) if with_scale else 1.0
    trans = mu_dst - scale * rot @ mu_src
    return rot, trans, scale


def compute_ape(
    est_pos: np.ndarray,
    gt_pos: np.ndarray,
    align: bool = False,
) -> Dict[str, float]:
    """Compute Absolute Pose Error summary statistics."""
    if align and len(est_pos) >= 3:
        rot, trans, _ = umeyama_alignment(est_pos, gt_pos, with_scale=False)
        aligned = (rot @ est_pos.T).T + trans
    else:
        aligned = est_pos
    errs = np.linalg.norm(aligned - gt_pos, axis=1)
    return {
        "rmse": float(np.sqrt(np.mean(errs**2))),
        "mean": float(np.mean(errs)),
        "median": float(np.median(errs)),
        "max": float(np.max(errs)),
        "std": float(np.std(errs)),
    }


def compute_rpe(
    est_pos: np.ndarray,
    gt_pos: np.ndarray,
    delta: int = 10,
) -> Dict[str, float]:
    """Compute Relative Pose Error over fixed step delta."""
    if len(est_pos) <= delta:
        return {"rmse": 0.0, "mean": 0.0, "median": 0.0, "max": 0.0, "std": 0.0}
    est_rel = est_pos[delta:] - est_pos[:-delta]
    gt_rel = gt_pos[delta:] - gt_pos[:-delta]
    errs = np.linalg.norm(est_rel - gt_rel, axis=1)
    return {
        "rmse": float(np.sqrt(np.mean(errs**2))),
        "mean": float(np.mean(errs)),
        "median": float(np.median(errs)),
        "max": float(np.max(errs)),
        "std": float(np.std(errs)),
    }


def compute_nees(dx: np.ndarray, cov: np.ndarray) -> float:
    """Compute Normalized Estimation Error Squared dx^T P^{-1} dx."""
    try:
        sol = np.linalg.solve(cov + np.eye(cov.shape[0]) * 1e-12, dx)
        return float(dx @ sol)
    except np.linalg.LinAlgError:
        return float("nan")


def compute_allan_variance(
    data: np.ndarray,
    dt: float,
    max_clusters: int = 80,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute overlapping Allan variance for stationary sensor series."""
    n = len(data)
    if n < 10:
        raise ValueError(f"Need at least 10 samples for Allan variance, got {n}")
    max_m = max(1, n // 3)
    ms = np.unique(np.logspace(0, np.log10(max_m), min(max_clusters, max_m)).astype(int))
    ms = ms[ms >= 1]
    taus = ms * dt
    avars = np.zeros(len(ms), dtype=np.float64)

    cumsum = np.concatenate([[0.0], np.cumsum(data, dtype=np.float64)])
    for idx, m in enumerate(ms):
        n_overlaps = n - 2 * int(m)
        if n_overlaps <= 0:
            avars[idx] = np.nan
            continue
        diffs = (
            cumsum[2 * m : 2 * m + n_overlaps]
            - 2.0 * cumsum[m : m + n_overlaps]
            + cumsum[:n_overlaps]
        )
        avars[idx] = float(np.mean(diffs**2)) / (2.0 * (m * dt) ** 2)

    valid = ~np.isnan(avars)
    return taus[valid], avars[valid]


def fit_allan_noise(taus: np.ndarray, avars: np.ndarray) -> Dict[str, float]:
    """Extract white noise (angle/velocity random walk) and bias instability."""
    adevs = np.sqrt(np.maximum(avars, 1e-24))
    log_t = np.log10(taus)
    log_a = np.log10(adevs)
    short_mask = taus <= float(np.median(taus))
    if np.sum(short_mask) >= 2:
        _, intercept = np.polyfit(log_t[short_mask], log_a[short_mask], 1)
        white_noise = 10.0**float(intercept)
    else:
        white_noise = float(adevs[0])
    bias_instability = float(np.min(adevs) * 0.664)
    return {
        "white_noise": float(white_noise),
        "bias_instability": float(bias_instability),
    }


def make_waypoints_mission(mission_type: str = "figure8") -> List[np.ndarray]:
    """Return standard NED waypoint sequences for SITL missions."""
    if mission_type == "hover":
        return [np.array([0.0, 0.0, -10.0])]
    if mission_type == "square":
        return [
            np.array([0.0, 0.0, -15.0]),
            np.array([25.0, 0.0, -15.0]),
            np.array([25.0, 25.0, -15.0]),
            np.array([0.0, 25.0, -15.0]),
            np.array([0.0, 0.0, -15.0]),
        ]
    # Default: figure8 / multi-leg cruise
    return [
        np.array([0.0, 0.0, -12.0]),
        np.array([20.0, 12.0, -15.0]),
        np.array([35.0, 0.0, -18.0]),
        np.array([20.0, -12.0, -15.0]),
        np.array([0.0, 0.0, -12.0]),
    ]
