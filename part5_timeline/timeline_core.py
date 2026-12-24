# -*- coding: utf-8 -*-
"""Surface-particle timeline tools for NACA 2312 (part 5).

The solver's panel control-point speed is the exterior tangential speed
(``V_t / V_inf``).  A particle released on the surface therefore follows the
surface streamline.  The two branches are separated at the stagnation point
(where ``V_t = 0``):

* branch U ends at the upper-surface trailing edge (``s = 0``);
* branch L ends at the lower-surface trailing edge (``s = s_total``).

Arc length ``s`` is measured along the contour in the solver's node order:
upper TE -> LE -> lower TE.  The branch parameter ``tau`` is the arc distance
from the stagnation point along the flow direction.  Time is made
dimensionless with ``t* = t U_inf / c``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from part1_vortex_panel.vortex_panel import induced_velocity


@dataclass
class Branch:
    name: str
    s_stag: float
    tau: np.ndarray
    v: np.ndarray
    tau0: float
    tau_end: float
    t: np.ndarray
    tau_grid: np.ndarray
    sign_of_speed: int


def locate_stagnation(s_centers: np.ndarray, speed: np.ndarray, s_le: float):
    """Locate the leading-edge stagnation point by linear interpolation.

    ``speed`` is the signed tangential speed at panel control points.  The sign
    change nearest the leading edge is used.  Returns ``(index, s_stag)``.
    """
    s_centers = np.asarray(s_centers, dtype=float)
    speed = np.asarray(speed, dtype=float)
    changes = np.where(speed[:-1] * speed[1:] < 0.0)[0]
    if len(changes) == 0:
        # A control point may sit exactly on the stagnation point (speed == 0).
        zeros = np.where(speed == 0.0)[0]
        if len(zeros) == 0:
            raise RuntimeError("no stagnation point found on the contour")
        i = int(zeros[np.argmin(np.abs(s_centers[zeros] - s_le))])
        return i, float(s_centers[i])
    i = int(changes[np.argmin(np.abs(s_centers[changes] - s_le))])
    v1, v2 = speed[i], speed[i + 1]
    s1, s2 = s_centers[i], s_centers[i + 1]
    s_stag = s1 + (0.0 - v1) * (s2 - s1) / (v2 - v1)
    return i, float(s_stag)


def make_branch(
    s_centers: np.ndarray,
    speed: np.ndarray,
    s_nodes: np.ndarray,
    s_stag: float,
    name: str,
) -> Branch:
    """Build one branch, starting at equal arc distance from stagnation."""
    s_centers = np.asarray(s_centers, dtype=float)
    speed = np.asarray(speed, dtype=float)
    if name == "U":
        mask = s_centers < s_stag
        tau = s_stag - s_centers[mask]
        v = np.abs(speed[mask])
        order = np.argsort(tau)
        tau, v = tau[order], v[order]
        # TE endpoint at s = 0; its speed is approximated by the first-panel
        # control-point value to avoid the finite-angle TE stagnation singularity.
        tau_end = s_stag
        v_end = abs(speed[0])
    elif name == "L":
        mask = s_centers > s_stag
        tau = s_centers[mask] - s_stag
        v = np.abs(speed[mask])
        order = np.argsort(tau)
        tau, v = tau[order], v[order]
        tau_end = float(s_nodes[-1] - s_stag)
        v_end = abs(speed[-1])
    else:
        raise ValueError(name)
    tau = np.r_[0.0, tau, tau_end]
    v = np.r_[0.0, v, v_end]
    return Branch(
        name=name,
        s_stag=float(s_stag),
        tau=tau,
        v=v,
        tau0=0.0,
        tau_end=float(tau_end),
        t=np.array([]),
        tau_grid=np.array([]),
        sign_of_speed=0,
    )


def _integrate_piecewise_linear(tau: np.ndarray, v: np.ndarray, tau0: float, tau_end: float):
    """Exact integral of 1/V for piecewise-linear V(tau)."""
    if not (0.0 < tau0 < tau_end):
        raise ValueError(f"need 0 < tau0 < tau_end, got {tau0} and {tau_end}")
    inside = tau[(tau > tau0) & (tau < tau_end)]
    grid = np.unique(np.r_[tau0, inside, tau_end, np.linspace(tau0, tau_end, 3001)])
    vv = np.interp(grid, tau, v)
    if np.any(vv <= 0.0):
        raise RuntimeError("non-positive speed on the branch")
    dv = np.diff(vv)
    dtau = np.diff(grid)
    v_lo, v_hi = vv[:-1], vv[1:]
    small = np.abs(dv) < 1e-13 * np.maximum(v_lo, v_hi)
    with np.errstate(divide="ignore", invalid="ignore"):
        dt_log = dtau * np.log(v_hi / v_lo) / dv
    dt_mid = dtau / (0.5 * (v_lo + v_hi))
    dt = np.where(small, dt_mid, dt_log)
    t = np.r_[0.0, np.cumsum(dt)]
    return grid, vv, t


def integrate_branch(branch: Branch, tau0: float) -> Branch:
    """Set the release offset and compute the time history along the branch."""
    if not (0.0 < tau0 < branch.tau_end):
        raise ValueError(f"tau0={tau0} outside branch length {branch.tau_end}")
    tau_grid, v_grid, t_grid = _integrate_piecewise_linear(
        branch.tau, branch.v, tau0, branch.tau_end
    )
    branch.tau0 = float(tau0)
    branch.tau_grid = tau_grid
    branch.t = t_grid
    return branch


def surface_position(s_values: np.ndarray, nodes: np.ndarray, s_nodes: np.ndarray):
    """Map contour arc lengths to (x, y) by piecewise-linear nodal interpolation."""
    s_values = np.atleast_1d(np.asarray(s_values, dtype=float))
    nodes = np.asarray(nodes, dtype=float)
    s_nodes = np.asarray(s_nodes, dtype=float)
    idx = np.searchsorted(s_nodes, s_values, side="right") - 1
    idx = np.clip(idx, 0, len(s_nodes) - 2)
    r = (s_values - s_nodes[idx]) / (s_nodes[idx + 1] - s_nodes[idx])
    return nodes[idx] + r[:, None] * (nodes[idx + 1] - nodes[idx])


def branch_position(branch: Branch, tau_values: np.ndarray, nodes: np.ndarray, s_nodes: np.ndarray):
    tau_values = np.atleast_1d(np.asarray(tau_values, dtype=float))
    if branch.name == "U":
        s = branch.s_stag - tau_values
    else:
        s = branch.s_stag + tau_values
    return surface_position(s, nodes, s_nodes)


def branch_outward_normal_at_s(s_value: float, lengths: np.ndarray, tangents: np.ndarray):
    """Outward unit normal at a contour arc length (fluid is on the right)."""
    s_nodes = np.r_[0.0, np.cumsum(lengths)]
    i = int(np.clip(np.searchsorted(s_nodes, s_value, side="right") - 1, 0, len(lengths) - 1))
    tangent = tangents[i]
    return np.array([tangent[1], -tangent[0]])


def flow_velocity(points: np.ndarray, nodes: np.ndarray, gamma: np.ndarray, alpha_deg: float):
    """Total velocity (freestream + panel induction) at arbitrary field points."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    v_ind = induced_velocity(points, nodes, gamma)
    alpha = np.deg2rad(alpha_deg)
    freestream = np.array([np.cos(alpha), np.sin(alpha)])
    return freestream[None, :] + v_ind


def _safe_step_velocity(p: np.ndarray, nodes: np.ndarray, gamma: np.ndarray, alpha_deg: float):
    v = flow_velocity(p[None, :], nodes, gamma, alpha_deg)[0]
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-12:
        raise RuntimeError(f"particle encountered near-stagnation or non-finite velocity at {p}")
    return v / n, 1.0 / n


def track_from_surface(
    start_xy: np.ndarray,
    nodes: np.ndarray,
    gamma: np.ndarray,
    alpha_deg: float,
    step: float = 0.002,
    max_tau: float = 8.0,
):
    """Track a field particle by RK4 in pseudo-time (unit speed along the path).

    ``dr/dtau = V/|V|`` and ``dt/dtau = 1/|V|``.  The integration stops when
    the particle crosses ``x = 1``.  Returns Arrays x, y, t and the crossing
    time (interpolated).
    """
    p = np.asarray(start_xy, dtype=float).copy()
    t = 0.0
    path = [p.copy()]
    times = [0.0]
    x_prev = p[0]
    t_prev = 0.0
    for _ in range(int(max_tau / step) + 1):
        k1r, k1t = _safe_step_velocity(p, nodes, gamma, alpha_deg)
        p2 = p + 0.5 * step * k1r
        k2r, k2t = _safe_step_velocity(p2, nodes, gamma, alpha_deg)
        p3 = p + 0.5 * step * k2r
        k3r, k3t = _safe_step_velocity(p3, nodes, gamma, alpha_deg)
        p4 = p + step * k3r
        k4r, k4t = _safe_step_velocity(p4, nodes, gamma, alpha_deg)
        p_new = p + step / 6.0 * (k1r + 2 * k2r + 2 * k3r + k4r)
        t_new = t + step / 6.0 * (k1t + 2 * k2t + 2 * k3t + k4t)
        if not np.all(np.isfinite(p_new)):
            raise RuntimeError(f"non-finite particle position during tracking at {p}")
        if x_prev < 1.0 <= p_new[0]:
            fraction = (1.0 - x_prev) / (p_new[0] - x_prev)
            t_cross = t_prev + fraction * (t_new - t_prev)
            p_cross = p + fraction * (p_new - p)
            path.append(p_cross)
            times.append(t_cross)
            return np.array(path), np.array(times), float(t_cross)
        p, t = p_new, t_new
        x_prev, t_prev = p[0], t
        path.append(p.copy())
        times.append(t)
        if np.linalg.norm(p) > 20.0:
            break
    raise RuntimeError("particle did not cross x=1 within max_tau")
