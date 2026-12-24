"""二维不可压无黏线性涡面元法求解器。

符号约定（与第 2 部分 `翼型与压力系数计算.py` 完全一致）：
- 坐标/长度按弦长归一化，自由来流 |V_inf| = 1。
- nodes : (N+1, 2)，逆时针排序：上表面尾缘 → 前缘 → 下表面尾缘，共 N 个面元。
- 第 j 个面元从 nodes[j] 到 nodes[j+1]，控制点取面元中点。
- 涡强 gamma 定义在节点上、面元内线性变化（线性涡面元法）。

核心解析表达式（详见《影响系数推导.md》）：
    angle     = arctan2(y, x-L) - arctan2(y, x)   # 面元对控制点张角
    log_ratio = ln(r1 / r2)                       # 控制点到面元两端距离之比的对数
    常强度涡面元 : u = -angle/(2π), v = log_ratio/(2π)
    线性斜坡涡面元: u = -(x·angle - y·log_ratio)/(2πL),
                   v =  (x·log_ratio - L + y·angle)/(2πL)
"""

import numpy as np

__all__ = [
    "panel_geometry",
    "influence_velocity",
    "influence_velocity_at",
    "assemble_system",
    "solve",
    "solve_full",
    "induced_velocity",
]


def panel_geometry(nodes):
    """由节点坐标计算面板几何量。

    参数
    ----
    nodes : (N+1, 2) array_like
        逆时针排序的节点坐标。

    返回
    ----
    (centers, lengths, tangents, normals)
        centers  : (N, 2)  控制点（面元中点）
        lengths  : (N,)    面元长度
        tangents : (N, 2)  单位切向
        normals  : (N, 2)  左法向（指向翼型内部；流体在轮廓右侧）
    """
    nodes = np.asarray(nodes, dtype=float)
    delta = np.diff(nodes, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    tangents = delta / lengths[:, None]
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    centers = (nodes[:-1] + nodes[1:]) / 2
    return centers, lengths, tangents, normals


def _local_coordinates(eval_points, nodes, tangents, normals, lengths):
    """计算评价点相对各面元的局部坐标 (x, y) 以及 angle、log_ratio。

    返回 (x, y, angle, log_ratio)，均为 (M, N)。
    """
    displacement = eval_points[:, None, :] - nodes[None, :-1, :]  # (M, N, 2)
    x = np.einsum("mjk,jk->mj", displacement, tangents)
    y = np.einsum("mjk,jk->mj", displacement, normals)
    angle = np.arctan2(y, x - lengths) - np.arctan2(y, x)
    r1 = np.hypot(x, y)
    r2 = np.hypot(x - lengths, y)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log(r1 / r2)
    return x, y, angle, log_ratio


def _assemble_velocity(x, y, angle, log_ratio, tangents, normals, lengths):
    """由 (x, y, angle, log_ratio) 组装速度影响矩阵（内部工具）。

    返回 velocity[m, k, :] = 评价点 m 处由节点 k 的单位尖顶基函数诱导的速度，形状 (M, N+1, 2)。
    """
    u_const = -angle
    v_const = log_ratio
    u_ramp = -(x * angle - y * log_ratio) / lengths
    v_ramp = (x * log_ratio - lengths + y * angle) / lengths
    const_vec = (u_const[..., None] * tangents + v_const[..., None] * normals) / (2 * np.pi)
    ramp_vec = (u_ramp[..., None] * tangents + v_ramp[..., None] * normals) / (2 * np.pi)
    m, n = angle.shape
    velocity = np.zeros((m, n + 1, 2))
    velocity[:, :-1] = const_vec - ramp_vec
    velocity[:, 1:] += ramp_vec
    return velocity


def _influence_velocity_with_geometry(nodes, centers, lengths, tangents, normals):
    """使用预计算的面板几何量组装控制点速度影响矩阵。"""
    x, y, angle, log_ratio = _local_coordinates(centers, nodes, tangents, normals, lengths)
    diag = np.diag_indices(len(lengths))
    x[diag] = lengths / 2
    y[diag] = 0.0
    angle[diag] = -np.pi
    log_ratio[diag] = 0.0
    return _assemble_velocity(x, y, angle, log_ratio, tangents, normals, lengths)


def influence_velocity(nodes):
    """速度影响矩阵（控制点版本）。

    返回 velocity[i, k, :] = 控制点 i 处由节点 k 的单位尖顶基函数诱导的速度，
    形状 (N, N+1, 2)。对控制点落在自身面元上的情况施加自诱导修正 angle = -π
    （详见《影响系数推导.md》第 8 节）。
    """
    nodes = np.asarray(nodes, dtype=float)
    centers, lengths, tangents, normals = panel_geometry(nodes)
    return _influence_velocity_with_geometry(nodes, centers, lengths, tangents, normals)


def influence_velocity_at(points, nodes):
    """速度影响矩阵（任意场点版本）。

    返回 velocity[m, k, :] = 场点 points[m] 处由节点 k 的单位尖顶基函数诱导的速度，
    形状 (M, N+1, 2)。用于流线/质点追踪等；场点不落在物面上，故不做自诱导修正。
    """
    points = np.asarray(points, dtype=float)
    nodes = np.asarray(nodes, dtype=float)
    _, lengths, tangents, normals = panel_geometry(nodes)
    x, y, angle, log_ratio = _local_coordinates(points, nodes, tangents, normals, lengths)
    if not np.all(np.isfinite(log_ratio)):
        raise ValueError("评价点恰好落在面元节点上，存在对数奇点（r1=0 或 r2=0）")
    return _assemble_velocity(x, y, angle, log_ratio, tangents, normals, lengths)


def _assemble_system_with_geometry(nodes, centers, lengths, tangents, normals):
    """使用预计算的面板几何量组装 (N+1)x(N+1) 线性方程组。"""
    velocity = _influence_velocity_with_geometry(nodes, centers, lengths, tangents, normals)
    normal_matrix = np.einsum("ijk,ik->ij", velocity, normals)  # (N, N+1)
    system = np.vstack((normal_matrix, np.zeros(normal_matrix.shape[1])))
    system[-1, [0, -1]] = 1.0  # Kutta 条件
    return system, velocity


def assemble_system(nodes):
    """组装 (N+1)x(N+1) 线性方程组。

    前 N 行为法向零穿透条件，末行为 Kutta 条件 gamma_0 + gamma_N = 0。

    返回 (system, velocity, tangents, normals)
        system   : (N+1, N+1) 影响系数矩阵（含 Kutta 行）
        velocity : (N, N+1, 2) 速度影响矩阵
    """
    nodes = np.asarray(nodes, dtype=float)
    centers, lengths, tangents, normals = panel_geometry(nodes)
    system, velocity = _assemble_system_with_geometry(nodes, centers, lengths, tangents, normals)
    return system, velocity, tangents, normals


def solve(nodes, alpha_deg):
    """求解给定攻角下的涡强分布，返回 (speed, normal_error, kutta_error)。

    与第 2 部分 `solve(nodes, alpha_deg)` 签名与语义一致，可直接替换。

    返回
    ----
    speed        : (N,) 各控制点切向速度 V_t / V_inf
    normal_error : float 法向速度残差的最大绝对值（应接近 0）
    kutta_error  : float |gamma_0 + gamma_N|（Kutta 条件残差）
    """
    nodes = np.asarray(nodes, dtype=float)
    system, velocity, tangents, normals = assemble_system(nodes)
    alpha = np.deg2rad(alpha_deg)
    freestream = np.array([np.cos(alpha), np.sin(alpha)])
    normal_matrix = system[:-1]
    rhs = np.r_[-normals @ freestream, 0.0]
    gamma = np.linalg.solve(system, rhs)
    speed = tangents @ freestream + np.einsum("ijk,j,ik->i", velocity, gamma, tangents)
    normal_error = float(np.max(np.abs(normal_matrix @ gamma + normals @ freestream)))
    kutta_error = float(abs(gamma[0] + gamma[-1]))
    return speed, normal_error, kutta_error


def solve_full(nodes, alpha_deg):
    """完整求解，返回结构化结果字典，供第 3/4/5 部分调用。

    返回 dict 字段：
        gamma       : (N+1,) 节点涡强
        system      : (N+1, N+1) 影响系数矩阵（含 Kutta 行）
        velocity    : (N, N+1, 2) 速度影响矩阵
        tangents    : (N, 2)  面元切向
        normals     : (N, 2)  面元左法向
        lengths     : (N,)    面元长度
        centers     : (N, 2)  控制点
        speed       : (N,)    V_t / V_inf
        cp          : (N,)    压力系数
        normal_error: float   法向残差
        kutta_error : float   Kutta 残差
        circulation : float   总环量 Γ = ∮γ ds（逆时针为正；弦长归一、V_inf=1 下 C_L = -2Γ）
    """
    nodes = np.asarray(nodes, dtype=float)
    centers, lengths, tangents, normals = panel_geometry(nodes)
    system, velocity = _assemble_system_with_geometry(nodes, centers, lengths, tangents, normals)
    alpha = np.deg2rad(alpha_deg)
    freestream = np.array([np.cos(alpha), np.sin(alpha)])
    normal_matrix = system[:-1]
    rhs = np.r_[-normals @ freestream, 0.0]
    gamma = np.linalg.solve(system, rhs)
    speed = tangents @ freestream + np.einsum("ijk,j,ik->i", velocity, gamma, tangents)
    cp = 1.0 - speed**2
    normal_error = float(np.max(np.abs(normal_matrix @ gamma + normals @ freestream)))
    kutta_error = float(abs(gamma[0] + gamma[-1]))
    circulation = float(np.sum((gamma[:-1] + gamma[1:]) / 2 * lengths))
    return {
        "gamma": gamma,
        "system": system,
        "velocity": velocity,
        "tangents": tangents,
        "normals": normals,
        "lengths": lengths,
        "centers": centers,
        "speed": speed,
        "cp": cp,
        "normal_error": normal_error,
        "kutta_error": kutta_error,
        "circulation": circulation,
    }


def induced_velocity(points, nodes, gamma):
    """计算场点 points (M, 2) 处由涡强分布 gamma 诱导的速度（不含自由来流），返回 (M, 2)。

    供第 5 部分流体质点追踪等使用；自由来流需调用方自行叠加。
    """
    points = np.asarray(points, dtype=float)
    nodes = np.asarray(nodes, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    velocity = influence_velocity_at(points, nodes)
    return np.einsum("mjk,j->mk", velocity, gamma)
