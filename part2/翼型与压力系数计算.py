"""Generate NACA 2312 geometry and surface pressure data."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def airfoil(n, m=0.02, p=0.30, thickness=0.12):
    """Return the camber stations and both surfaces in LE-to-TE order."""
    x = (1 - np.cos(np.linspace(0, np.pi, n + 1))) / 2
    if m == 0.0 or p == 0.0:
        yc = np.zeros_like(x)
        slope = np.zeros_like(x)
    else:
        yc = np.where(x <= p, m / p**2 * (2*p*x - x*x),
                      m / (1-p)**2 * (1 - 2*p + 2*p*x - x*x))
        slope = np.where(x <= p, 2*m/p**2 * (p-x), 2*m/(1-p)**2 * (p-x))
    yt = 5*thickness * (0.2969*np.sqrt(x) - 0.1260*x - 0.3516*x**2
                        + 0.2843*x**3 - 0.1036*x**4)
    yt[-1] = 0
    theta = np.arctan(slope)
    offset = np.column_stack((-yt*np.sin(theta), yt*np.cos(theta)))
    camber = np.column_stack((x, yc))
    return camber, camber + offset, camber - offset


def solve(nodes, alpha_deg):
    """Return exterior tangential velocity normalized by freestream speed."""
    delta = np.diff(nodes, axis=0)
    length = np.linalg.norm(delta, axis=1)
    tangent = delta / length[:, None]
    left = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    center = (nodes[:-1] + nodes[1:]) / 2
    displacement = center[:, None, :] - nodes[None, :-1, :]
    x = np.einsum("ijk,jk->ij", displacement, tangent)
    y = np.einsum("ijk,jk->ij", displacement, left)
    diagonal = np.diag_indices(len(length))
    x[diagonal] = length / 2
    y[diagonal] = 0
    angle = np.arctan2(y, x-length) - np.arctan2(y, x)
    # The fluid is on the right side of this counterclockwise contour.
    angle[diagonal] = -np.pi
    log_ratio = np.log(np.hypot(x, y) / np.hypot(x-length, y))
    linear_u = -(x*angle - y*log_ratio) / length
    linear_v = (x*log_ratio - length + y*angle) / length
    end = (linear_u[..., None]*tangent + linear_v[..., None]*left) / (2*np.pi)
    total = (-angle[..., None]*tangent + log_ratio[..., None]*left) / (2*np.pi)
    velocity = np.zeros((len(length), len(nodes), 2))
    velocity[:, :-1] = total - end
    velocity[:, 1:] += end
    normal_matrix = np.einsum("ijk,ik->ij", velocity, left)
    system = np.vstack((normal_matrix, np.zeros(len(nodes))))
    system[-1, [0, -1]] = 1
    alpha = np.deg2rad(alpha_deg)
    freestream = np.array([np.cos(alpha), np.sin(alpha)])
    gamma = np.linalg.solve(system, np.r_[-left @ freestream, 0])
    speed = tangent @ freestream + np.einsum("ijk,j,ik->i", velocity, gamma, tangent)
    return speed, np.max(np.abs(normal_matrix @ gamma + left @ freestream)), abs(gamma[0] + gamma[-1])


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panels", type=int, default=160, help="total panel count (even)")
    cli.add_argument("--alpha", type=float, nargs="+", default=[0, 4, 8], help="degrees")
    cli.add_argument("--out", type=Path, default=Path(__file__).parent / "计算结果")
    cli.add_argument("--geometry-only", action="store_true")
    args = cli.parse_args()
    if args.panels < 8 or args.panels % 2:
        cli.error("--panels must be even and at least 8")
    if not np.all(np.isfinite(args.alpha)):
        cli.error("--alpha must contain finite values")
    args.out.mkdir(parents=True, exist_ok=True)

    n = args.panels // 2
    camber, upper, lower = airfoil(n)
    nodes = np.vstack((upper[::-1], lower[1:]))
    start, end = nodes[:-1], nodes[1:]
    centers = (start + end) / 2
    lengths = np.linalg.norm(end - start, axis=1)
    sides = ["upper"] * n + ["lower"] * n
    ids = range(1, args.panels + 1)
    write_csv(args.out / "翼型坐标.csv",
              ["x_camber_c", "y_camber_c", "x_upper_c", "y_upper_c", "x_lower_c", "y_lower_c"],
              np.column_stack((camber, upper, lower)))
    write_csv(args.out / "面元划分数据.csv",
              ["panel_id", "surface", "x_start_c", "y_start_c", "x_end_c", "y_end_c",
               "x_control_c", "y_control_c", "length_c"],
              ((i, side, *a, *b, *center, length)
               for i, side, a, b, center, length in zip(ids, sides, start, end, centers, lengths)))

    fig, (section, mesh) = plt.subplots(2, 1, figsize=(9, 5.6), layout="constrained")
    colors = {"upper": "#126989", "lower": "#b44a21"}
    for side, points in [("upper", upper), ("lower", lower)]:
        section.plot(*points.T, color=colors[side], label=side.capitalize())
    section.plot(*camber.T, "--", color="#59676f", label="Mean camber line")
    section.legend(loc="upper right", ncols=3, fontsize=8)
    section.set_title("NACA 2312 section")
    mesh.plot(*nodes.T, "-o", color="#126989", lw=1, ms=2, label="Nodes")
    mesh.scatter(*centers.T, s=5, color="#b44a21", label="Control points", zorder=3)
    mesh.legend(loc="upper right", ncols=2, fontsize=8)
    mesh.set_title(f"Cosine spacing · {args.panels} panels")
    for axis in (section, mesh):
        axis.set(xlabel="$x/c$", ylabel="$y/c$", ylim=(-0.07, 0.14), xlim=(-0.03, 1.03))
        axis.set_aspect("equal")
        axis.grid(alpha=0.2)
    fig.savefig(args.out / "翼型剖面与面元划分图.png", dpi=220)
    plt.close(fig)
    if args.geometry_only:
        return

    fig, axes = plt.subplots(1, len(args.alpha), figsize=(4.3*len(args.alpha), 4.2),
                             squeeze=False, sharey=True, layout="constrained")
    data, checks = [], []
    for axis, alpha in zip(axes[0], args.alpha):
        speed, normal_error, kutta_error = solve(nodes, alpha)
        cp = 1 - speed**2
        data.extend((alpha, i, side, *center, vt, value)
                    for i, side, center, vt, value in zip(ids, sides, centers, speed, cp))
        checks.append((alpha, normal_error, kutta_error, abs(cp[0] - cp[-1])))
        for side, rows in [("upper", slice(None, n)), ("lower", slice(n, None))]:
            axis.plot(centers[rows, 0], cp[rows], color=colors[side], label=side.capitalize())
        axis.axhline(0, color="#59676f", lw=0.8, ls="--")
        axis.set(xlabel="$x/c$", xlim=(-0.01, 1.01), title=rf"$\alpha={alpha:g}^\circ$")
        axis.grid(alpha=0.2)
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_ylabel("$C_p$")
    axes[0, -1].legend()
    fig.suptitle(f"NACA 2312 surface pressure · {args.panels} panels")
    fig.savefig(args.out / "上下表面压力系数分布图.png", dpi=220)
    plt.close(fig)
    write_csv(args.out / "压力系数数据.csv",
              ["alpha_deg", "panel_id", "surface", "x_c", "y_c", "vt_over_uinf", "cp"], data)
    write_csv(args.out / "求解残差检查.csv",
              ["alpha_deg", "max_abs_vn_over_uinf", "kutta_residual", "adjacent_te_cp_difference"],
              checks)


if __name__ == "__main__":
    main()
