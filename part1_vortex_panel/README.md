# 第 1 部分：涡面元法推导与主程序（NACA 2312）

本目录为空气动力学课程大作业**第 1 部分**交付物：涡面元法影响系数的解析表达式推导，
以及可运行的线性强度涡面元法求解主程序。供第 2、3、4、5 部分直接调用。

## 目录结构

```
part1_vortex_panel/
├── 影响系数推导.md       # 影响系数解析表达式推导（公式变量与代码一一对应）
├── vortex_panel.py       # 求解器核心（只依赖 numpy）
├── geometry.py           # NACA 四位数字翼型坐标（与第 2 部分同式，供示例/测试自包含）
├── example_naca2312.py   # 示例算例
├── README.md             # 本文件
├── tests/
│   └── test_vortex_panel.py   # 自检与回归测试
└── results/              # 示例运行输出（运行后生成）
```

## 依赖安装

```bash
python -m pip install numpy matplotlib
```

（求解器核心 `vortex_panel.py` 仅依赖 `numpy`；`matplotlib` 仅示例绘图需要。）

## 快速开始

```bash
cd part1_vortex_panel
python example_naca2312.py --panels 160 --alpha 0 4 8
```

预期输出（160 面元，弦长归一化、`V_inf=1`）要点：

| 攻角 | 升力系数 C_L=-2Γ | 上表面最低 Cp | 法向残差 | Kutta 残差 |
|---|---|---|---|---|
| 0° | +0.241 | -0.613 @ x/c=0.196 | ~1e-15 | ~0 |
| 4° | +0.723 | -1.314 @ x/c=0.024 | ~1e-15 | ~0 |
| 8° | +1.202 | -3.572 @ x/c=0.003 | ~1e-15 | ~0 |

（C_L 为弦长归一、`V_inf=1` 下的 `-2Γ`；升力斜率约 6.9/rad，与薄翼理论 `2π≈6.28` 同量级，定量对比见第 4 部分。）

## 函数接口

### `vortex_panel.py`

| 函数 | 签名 | 返回 |
|---|---|---|
| `panel_geometry` | `(nodes)` | `(centers, lengths, tangents, normals)` |
| `influence_velocity` | `(nodes)` | `velocity[i,k,:]`，形状 `(N, N+1, 2)`，控制点处的速度影响矩阵 |
| `influence_velocity_at` | `(points, nodes)` | `velocity[m,k,:]`，形状 `(M, N+1, 2)`，任意场点版本 |
| `assemble_system` | `(nodes)` | `(system, velocity, tangents, normals)`，`system` 为 `(N+1, N+1)` |
| `solve` | `(nodes, alpha_deg)` | `(speed, normal_error, kutta_error)`，与第 2 部分兼容 |
| `solve_full` | `(nodes, alpha_deg)` | 结果字典（含 `gamma`、`cp`、`circulation` 等，见下） |
| `induced_velocity` | `(points, nodes, gamma)` | `(M, 2)` 场点诱导速度（不含自由来流） |

`solve_full` 返回字典字段：

- `gamma`：节点涡强 `(N+1,)`
- `system`：影响系数矩阵 `(N+1, N+1)`（含 Kutta 行）
- `velocity`：速度影响矩阵 `(N, N+1, 2)`
- `tangents` / `normals` / `lengths` / `centers`：面元几何量
- `speed`：切向速度 `V_t/V_inf` `(N,)`
- `cp`：压力系数 `(N,)`
- `normal_error` / `kutta_error`：残差
- `circulation`：总环量 Γ = ∮γ ds（弦长归一、`V_inf=1` 下 `C_L = -2Γ`）

### 最小调用示例

```python
import numpy as np
from geometry import panel_nodes
from vortex_panel import solve_full, induced_velocity

nodes = panel_nodes(80)          # 160 个面元
res = solve_full(nodes, 4.0)     # 攻角 4°
print(res["cp"], res["circulation"])

# 第 5 部分：场点诱导速度
p = np.array([[0.5, 0.5], [1.0, 0.0]])
v_ind = induced_velocity(p, nodes, res["gamma"])
```

## 接口约定（与第 2 部分一致）

- 坐标/长度按弦长归一化；自由来流模长 `|V_inf| = 1`，攻角单位度。
- 节点顺序：上表面尾缘 → 前缘 → 下表面尾缘（逆时针），共 `N+1` 个节点、`N` 个面元。
- 面元编号 1..N：上表面在前（前缘→尾缘方向为 TE→LE），下表面在后。
- 涡强 `gamma` 定义在节点上（线性涡面元法）。
- 左法向 `normals` 指向翼型内部，流体在轮廓右侧（见推导文档第 0 节）。

## 与第 2 部分的关系

- `solve(nodes, alpha_deg)` 与第 2 部分 `翼型与压力系数计算.py` 中同名函数**签名与数值完全一致**，
  可直接替换/对照。
- `tests/test_vortex_panel.py` 中含与第 2 部分 `压力系数数据.csv` 的回归测试，验证数值一致。

## 测试

```bash
cd part1_vortex_panel
python -m pytest tests -q          # 若已安装 pytest
python tests/test_vortex_panel.py  # 或直接运行（无 pytest 也可）
```

测试内容：矩阵维度、法向/Kutta 残差、与第 2 部分 CSV 回归、远场衰减、C_L 与薄翼理论量级。

## 注意事项

- 自诱导修正 `angle=-π`（对角线）对应"流体在逆时针轮廓右侧"的外侧极限，只影响切向速度，
  不影响法向边界条件（见推导文档第 8 节）。
- `influence_velocity_at` 用于**场点**（不落在物面上），不含自诱导修正；
  求物面控制点速度请用 `influence_velocity` 或直接取 `solve_full` 的结果。
- 本目录为独立交付，未修改任何组员文件。
