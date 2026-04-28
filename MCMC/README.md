# Trans-Dimensional MCMC 几何反演 — 部署文档

## 1. 项目概述

本项目使用**跨维度可逆跳跃 MCMC（RJMCMC）**算法，通过地面磁测数据（TMI）反演地下目标体的三维几何形态。

### 核心原理

- 用**可变数量的椭球体**（ellipsoids）来近似描述地下矿体的空间几何
- 每个椭球体由 9 个参数控制：中心 `(x, y, z)`、半轴长 `(a, b, c)`、欧拉角 `(roll, pitch, yaw)`
- 椭球体个数本身也是变量（通过 birth/death 移动自动增减），范围可配置（默认 2~8 个）
- 通过 RJMCMC 采样在参数空间和维度空间中搜索最优解，输出后验分布

### 输出成果

| 输出文件 | 说明 |
|---------|------|
| `trace.png` | MCMC 诊断曲线（拟合度 + 椭球体数量随迭代变化） |
| `mean_model.png` | 后验均值模型（占位概率 + 磁化率均值，3个剖面） |
| `std_model.png` | 后验标准差模型（不确定性量化，3个剖面） |
| `realizations.png` | 后验随机样本展示（6个等间距采样模型） |
| `data_fit.png` | 观测值 vs 预测值对比图（MAP样本） |

---

## 2. 环境要求

### Python 版本

```
Python >= 3.8
```

### 依赖安装

```bash
pip install -r requirements.txt
```

具体依赖如下：

```
discretize==0.9.0
gstools==1.5.0
h5py==3.9.0
matplotlib==3.7.1
numpy==1.24.3
scikit_fmm==2023.4.2
scipy==1.11.3
tqdm==4.65.0
pandas          # 需在额外安装（读取CSV数据）
```

---

## 3. 输入文件

运行脚本前，需将以下 3 个文件放在**脚本同级目录**下：

| 文件名 | 格式 | 说明 |
|--------|------|------|
| `mesh_0.txt` | UBC 3D Mesh 格式 | 三维网格定义文件 |
| `G.txt` | 纯文本矩阵 | 灵敏度矩阵，形状 `(n_obs, n_cells)` |
| `ground_magnetic.csv` | CSV（逗号分隔） | 地面磁测观测数据，包含 `X, Y, Z, tmi` 四列 |

### 3.1 网格文件格式 (`mesh_0.txt`)

UBC 三维张量网格格式，共 5 行：

```
nx ny nz           ← 三个方向的网格数量
ox oy oz           ← 网格左下角原点坐标
hx1 hx2 ...        ← X 方向网格间距（支持乘号语法，如 47*5）
hy1 hy2 ...        ← Y 方向网格间距
hz1 hz2 ...        ← Z 方向网格间距
```

本项目示例（51×53×45 = 121,635 个网格单元）：

```
51 53 45
-15 -15 0
15 10 47*5 10 15
15 10 49*5 10 15
45*5
```

### 3.2 灵敏度矩阵 (`G.txt`)

- 纯文本矩阵，每行代表一个观测点，每列代表一个网格单元
- 形状：`(n_obs, n_cells)`，需与网格的 `n_cells` 匹配
- 本项目：9 个观测点 × 121,635 个网格单元

### 3.3 观测数据 (`ground_magnetic.csv`)

CSV 格式，包含 4 列：

| 列名 | 说明 |
|------|------|
| `X` | 观测点 X 坐标（东向，米） |
| `Y` | 观测点 Y 坐标（北向，米） |
| `Z` | 观测点 Z 坐标（高程，米） |
| `tmi` | 总磁场强度观测值（nT） |

示例：

```csv
X,Y,Z,tmi
50.0,50.0,1.0,4.7240252
125.0,50.0,1.0,10.522601
...
```

### 替换自己的数据

1. 用自己的网格替换 `mesh_0.txt`
2. 重新计算灵敏度矩阵，替换 `G.txt`（**列数必须等于网格单元总数**）
3. 用实际观测数据替换 `ground_magnetic.csv`（列名必须包含 `X, Y, Z, tmi`）

---

## 4. 运行方式

### 4.1 直接运行

```bash
cd toYiXin
python transd_mcmc_v4_fixed_susc_dimprior.py
```

### 4.2 运行时间参考

- 9 观测点 × 121,635 网格 × 10,000 次迭代 ≈ **约 10-15 分钟**（普通笔记本）
- 网格越大、观测点越多，单次迭代越慢
- 进度每 1,000 次迭代打印一次状态

### 4.3 输出目录

所有图片输出保存到 `./plots/` 目录，运行结束后终端会打印保存路径。

---

## 5. 核心参数配置

所有可调整参数集中在脚本的 `__main__` 部分（第 754 行之后）：

### 5.1 空间搜索边界 (`bounds`)

```python
bounds = {
    "x":            (cell_centers[:, 0].min()+100, cell_centers[:, 0].max()-100),
    "y":            (cell_centers[:, 1].min()+100, cell_centers[:, 1].max()-100),
    "z":            (cell_centers[:, 2].min()+50,  cell_centers[:, 2].max()-50),
    "axes":         (5.0, 20.0),          # 椭球体半轴长度范围（米）
    "n_ellipsoids": (2, 8),               # 椭球体个数范围
}
```

| 参数 | 说明 | 调整建议 |
|------|------|---------|
| `x/y/z` | 椭球体中心的空间搜索范围 | 根据勘探区域缩小范围，避免无效搜索 |
| `axes` | 椭球体半轴长度范围 | 太大会导致采样效率低，太小可能搜索不到 |
| `n_ellipsoids` | 椭球体数量范围 | (2, 8) 表示链可以自动在 2~8 个椭球体之间跳跃 |

### 5.2 物理参数

```python
fixed_susceptibility = 0.10  # SI — 固定磁化率值
lambda_n_ell = 5.0           # 截断泊松先验的均值参数
```

| 参数 | 说明 | 调整建议 |
|------|------|---------|
| `fixed_susceptibility` | 赋给矿体网格的磁化率（SI单位） | 根据实际矿岩物理性质调整 |
| `lambda_n_ell` | 控制椭球体个数先验分布，值越大倾向于更多椭球体 | 5.0 倾向于 ~5 个椭球体 |

### 5.3 MCMC 采样参数

```python
n_iter = 10000   # 总迭代次数
n_burn = 9500    # 烧入期（burn-in），此阶段样本不用于后验统计
seed = 0         # 随机种子（保证结果可复现）
```

| 参数 | 说明 | 调整建议 |
|------|------|---------|
| `n_iter` | 总迭代次数 | 越多结果越稳定，但时间越长 |
| `n_burn` | 烧入期长度 | 前 n_burn 次迭代的样本被丢弃，通常设为总次数的 80%-95% |
| `seed` | 随机种子 | 固定值保证可重复，设为 None 则每次不同 |

### 5.4 提议移动概率（`propose` 函数，第 260-263 行）

```python
p_birth=0.4, p_death=0.4,        # 新增/删除椭球体
p_center=0.1, p_axes=0.1,        # 位置/半轴扰动
p_orientation=0.01,              # 角度扰动
step_center=50, step_axes=50,    # 位置和半轴的随机游走步长（米）
step_angles=90,                  # 角度随机游走步长（度）
```

| 参数 | 说明 | 调整建议 |
|------|------|---------|
| `p_birth/p_death` | 控制维度跳跃频率 | 各 0.4 表示 80% 的移动尝试改变椭球体数量 |
| `step_center` | 位置提案的扰动幅度 | 约为网格尺寸的 2%-5% |
| `step_axes` | 半轴提案的扰动幅度 | 约为 `axes` 范围的 10%-20% |
| `step_angles` | 角度提案的扰动幅度 | 30-90 度 |

---

## 6. 算法流程

```
┌─────────────────────────────────────────────────────────────┐
│  1. 加载网格 → 获取 cell_centers (N, 3)                      │
│  2. 加载灵敏度矩阵 G (n_obs, N)                              │
│  3. 加载观测数据 d_obs (n_obs,)                              │
│  4. 初始化椭球体列表                                          │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  5. RJMCMC 迭代循环（n_iter 次）                              │
│                                                             │
│  当前椭球体列表 → ellipsoids_to_mask()                       │
│       │                                                     │
│       ├─ 对每个椭球体：cells_in_ellipsoid()                   │
│       │   判断哪些网格在其中 → 所有椭球体取 OR（union）          │
│       │   → binary_mask: (N,) 二元掩码                        │
│       │                                                     │
│       └─ model_to_field()                                   │
│           → susceptibility_model = binary_mask × 磁化率        │
│                                                             │
│  forward() → d_pred = G @ susceptibility_model              │
│                                                             │
│  neg_log_likelihood():                                      │
│    phi = 0.5 * sum((d_obs - d_pred)² / d_std²)              │
│                                                             │
│  Metropolis-Hastings 接受/拒绝：                              │
│    log_alpha = -(phi_prop - phi_cur)                        │
│              + (log_prior_n_prop - log_prior_n_cur)          │
│              + log_proposal_ratio                            │
│                                                             │
│  5 种移动类型：birth / death / center / axes / orientation   │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  6. 后验统计 & 可视化                                         │
│     - trace.png       MCMC 诊断曲线                           │
│     - mean_model.png  后验均值（占位概率 + 磁化率）             │
│     - std_model.png   后验标准差（不确定性）                    │
│     - realizations.png 随机样本展示                           │
│     - data_fit.png    观测 vs 预测对比                        │
└─────────────────────────────────────────────────────────────┘
```

---

## 7. 前端对接说明

### 7.1 输入接口

前端需要提供以下数据并生成对应文件：

| 前端输入 | 生成文件 | 格式 |
|---------|---------|------|
| 网格参数（nx, ny, nz, 原点, 间距） | `mesh_0.txt` | UBC 文本格式 |
| 灵敏度矩阵 | `G.txt` | 纯文本矩阵，`n_obs` 行 `n_cells` 列 |
| 观测点坐标 + TMI 值 | `ground_magnetic.csv` | CSV，`X,Y,Z,tmi` 四列 |

### 7.2 输出解析

脚本运行完成后，前端可从 `./plots/` 目录读取图片直接展示。

如需更细粒度的数据交互（如 3D 可视化），可在脚本末尾添加数据导出：

```python
# 导出后验均值模型供前端 3D 渲染
mean_occ = np.mean([ellipsoids_to_mask(s[0], cell_centers) for s in samples], axis=0)
np.save('outputs/mean_occupancy.npy', mean_occ)  # (N,) 数组

# 导出最佳模型（MAP）
map_ells, _ = min(samples, key=lambda s: s[1])
np.save('outputs/map_model.npy', model_to_field(map_ells, cell_centers, fixed_susceptibility))

# 导出 MCMC 轨迹
np.savez('outputs/mcmc_stats.npz',
         phi_trace=phi_trace,
         n_ell_trace=n_ell_trace,
         acceptance_rate=stats['acceptance_rate'])
```

### 7.3 调用方式

**方式一：子进程调用（推荐）**

```python
import subprocess
result = subprocess.run(
    ['python', 'transd_mcmc_v4_fixed_susc_dimprior.py'],
    cwd='/path/to/toYiXin',
    capture_output=True, text=True, timeout=3600
)
print(result.stdout)  # 实时进度
```

**方式二：封装为 API**

```python
from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route('/run_inversion', methods=['POST'])
def run_inversion():
    # 接收前端上传的 mesh / G / observations
    # 写入文件 → 调用 run_mcmc() → 返回结果
    pass
```

### 7.4 注意事项

1. **内存占用**：灵敏度矩阵 `G` 为 `(n_obs × n_cells)` 的 `float64` 数组，本项目 9×121635 ≈ 28 MB。若网格增大到百万级，注意内存。
2. **运行时间**：与网格大小和迭代次数成正比。前端调用时需设置合理的超时时间（建议 30-60 分钟）。
3. **随机种子**：固定 `seed` 保证结果可复现，便于调试。
4. **文件路径**：脚本使用相对路径读取输入文件，需确保工作目录正确（`cd toYiXin` 后再执行）。

---

## 8. 常见问题

### Q: 接受率太低（<5%）怎么办？

减小 `step_center`、`step_axes`、`step_angles` 的值，或增加 `lambda_n_ell`。

### Q: 结果不收敛怎么办？

增加 `n_iter` 和 `n_burn`，确保烧入期足够长（phi 曲线趋于平稳后再开始采样）。

### Q: 如何查看椭球体参数？

在 `run_mcmc` 返回的 `samples` 列表中，每个元素为 `(ellipsoids, phi)`：

```python
for ells, phi in samples[:5]:
    for i, ell in enumerate(ells):
        print(f"Ellipsoid {i}: center={ell['center']}, axes={ell['axes']}, angles={ell['angles_deg']}")
```

### Q: 如何更换数据集？

替换 `mesh_0.txt`、`G.txt`、`ground_magnetic.csv` 三个文件即可，注意：
- `G.txt` 的列数必须等于 `mesh_0.txt` 定义的网格单元总数
- `ground_magnetic.csv` 的行数必须等于 `G.txt` 的行数
