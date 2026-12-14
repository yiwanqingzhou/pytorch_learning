# Day 1 笔记：PyTorch Tensor 基础

## 1. 创建 Tensor

```python
import torch
pts = [[0.0,0.0,0.0],[1.0,2.0,3.0]]
t = torch.tensor(pts)      # (2,3)，默认 float32
```

| 函数 | 作用 | 例子 |
|---|---|---|
| `torch.tensor(list)` | 从嵌套列表创建 | `torch.tensor([[1,2],[3,4]])` |
| `torch.zeros(3,2)` | 全 0 | shape `(3,2)` |
| `torch.ones(4,3)` | 全 1 | shape `(4,3)`，dtype float32 |
| `torch.rand(2,2)` | 0~1 均匀随机 | |
| `torch.arange(0,10,2)` | 左闭右开，像 `for(i=0;i<10;i+=2)` | → `[0,2,4,6,8]`，**1D** |

**易错**：`arange` 结果是一维 `[n]`，不是 `[1,n]`。

---

## 2. 属性

```python
t.shape      # torch.Size([2,3])
t.dtype      # torch.float32（默认）
t.device     # device(type='cpu')
```

- **device**：数据在 cpu 还是 cuda（GPU）内存。CPU/GPU 物理分离，跨设备要显式 `.to()`，是真拷贝。
- 你这台机器：无 CUDA，`torch.backends.mps.is_available()` 也 False，**全程 cpu**。
- `torch.accelerator` 是 **PyTorch 2.6 才有**，2.2 没有。

---

## 3. 运算

### 逐元素 vs 矩阵乘

```python
a = torch.tensor([[1.,2.],[3.,4.]])
b = torch.tensor([[10.,20.],[30.,40.]])

a * b        # 逐元素: [[10,40],[90,160]]
a @ b        # 矩阵乘: [[70,100],[150,200]]
```

### 归约 sum / mean

**核心规则：`dim=k` = 沿第 k 维“压扁”，结果 shape 去掉第 k 维。**

```python
a = torch.tensor([[1.,2.],[3.,4.]])
a.sum()        # 10
a.mean()       # 2.5
a.sum(dim=0)   # [4,6]  列内求和
a.sum(dim=1)   # [3,7]  行内求和
```

高维：`x( B,N,3).sum(dim=1)` → `(B,3)`。

点云：`pts.mean(dim=0)` → 质心 `(3,)`。

---

## 4. 索引切片 + 条件筛选

```python
a = torch.tensor([[1.,2.,3.],[4.,5.,6.]])
a[0]          # [1,2,3]    第0行
a[:, 1]       # [2,5]      所有行第1列
a[0, 2]       # 3.0        单元素
a[a > 3]      # [4,5,6]    条件筛选，压成1D
a[a > 3] = 0  # 条件赋值
```

点云：`pts[:,0]` 取所有 x；`pts[pts[:,2] > 0.5]` 取 z>0.5 的点。

---

## 5. 变形

```python
a = torch.arange(6)        # (6,)
a.reshape(2,3)             # (2,3)  元素顺序不变
a.view(3,2)                # 要求内存连续
b = torch.rand(3)
b.unsqueeze(0)             # (1,3)  加空壳
b.unsqueeze(1)             # (3,1)
b.unsqueeze(0).squeeze(0)  # (3,)   拆空壳
c = torch.rand(2,3)
c.transpose(0,1)           # (3,2)  交换两维
```

**关键点**：
- `unsqueeze/squeeze` **不原地**，返回新 tensor，必须接返回值。
- `squeeze(dim)` 只拆**大小为 1** 的维；不是 1 **静默不变，不报错**。
- `unsqueeze` 是“套盒子”，数据不变，用于凑批量维度（如 `(1,N,3)`）。

---

## 6. transpose 与内存（stride）

### transpose = 改 stride，零拷贝

```python
a = torch.arange(6).reshape(2,3)
a_t = a.transpose(0,1)

# a:   内存 [0,1,2,3,4,5]  shape(2,3)  stride(3,1)
# a_t: 内存 [0,1,2,3,4,5]  shape(3,2)  stride(1,3)   ← 内存没动！
```

**stride[i]** = 第 i 维索引 +1 时内存跳几个元素。
2D 行优先连续 ⇔ `stride=(n,1)`（size=1 的维例外，用 `is_contiguous()` 判断最稳）。

### 为什么 view 会炸

`a_t` 逻辑转置后内存**不连续**，`view` 要求零拷贝重解释连续内存 → 报错。
`contiguous()` 真拷贝重排：`[0,3,1,4,2,5]`，之后可 view。

```python
print(a.flatten().tolist())                  # [0,1,2,3,4,5]
print(a_t.contiguous().flatten().tolist())   # [0,3,1,4,2,5]
```

> `reshape` 遇到不连续会自动 contiguous；`view` 强制零拷贝。日常用 `reshape` 更省心。

---

## 7. numpy 互转 + 共享内存

```python
import numpy as np
t = torch.rand(3)
n = t.numpy()             # tensor → numpy，共享内存
t2 = torch.from_numpy(n)  # numpy → tensor，共享内存
```

**不拷贝**，改一个另一个变。要切断用 `.clone()` / `.copy()`。
类比 C++：`float* p = arr.data()`。

---

## 8. torch.norm

```python
torch.norm(x, dim=1)        # 每行 L2 范数，(N,3)→(N,)
torch.linalg.norm(x, dim=1) # 新版推荐写法，效果一样
```

`dim` 同样是“消掉/压扁的那一维”。

---

## 9. 综合练习：点云旋转平移

```python
import torch, math

pts = torch.rand(1000, 3)
c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
R = torch.tensor([[c,-s,0],[s,c,0],[0,0,1]])
t = torch.tensor([10.,0.,5.])

rotated = pts @ R.T              # 旋转保距
pts_new = pts @ R.T + t          # 加平移后，到原点距离会变！

d0 = torch.norm(pts, dim=1)
d1 = torch.norm(rotated, dim=1)
print((d0-d1).abs().max())       # ~1e-7（float32 误差）
```

### 为什么是 `pts @ R.T` 而不是 `R @ pts`

数学：`p' = R p`，p 是 3×1 **列向量**。
点云是**行存**，第 i 行是 `pᵢᵀ`：

```
(R @ pts.T).T = pts @ R.T      # 转置乘积法则 (AB)ᵀ = BᵀAᵀ
```

- `R @ pts.T` → `(3,N)`，每列一个点（列存）
- `pts @ R.T` → `(N,3)`，每行一个点（行存）
两者装同一批点，选哪个看你的点是行存还是列存。

### 验证逻辑（易错）
- 只旋转：到原点距离不变 → `diff.max() ~ 1e-7`
- 旋转+平移：到原点距离**会变**；应验证“点与点之间距离不变”，不是到原点距离。

---

## 10. 延伸讨论（PCL / Open3D / 可微渲染）

### PCL `transformPointCloud` 里 `tf.se3` 在干嘛
逐点做 `p' = R p + t`，手动展开前三行乘加，平移直接加。**没真构造 4 维向量乘 4×4**，只是借 4×4 存储格式。逐点按**列向量**处理，所以不用转置。

### 4×4 齐次变换作用于点云
- 4×4 = 左上 3×3 旋转 + 右上 3×1 平移，末行 `[0,0,0,1]`
- 点云加一列全 1：`(N,3)→(N,4)`
- `(N,4) @ (4,4) → (N,4)`，丢第 4 列回 `(N,3)`

### PCL vs Open3D 存储
| | PCL | Open3D (tensor 版) |
|---|---|---|
| 存储 | `vector<PointT>` 结构体数组，逐点交错 | 字典 of Tensors，每属性独立 (N,k) |
| 异构字段 | 结构体支持不同类型 | 每个字段独立 dtype |
| 并行 | 零散 OMP（补丁式） | 系统性 OpenMP |
| Python | 无官方绑定（第三方停更） | 一等公民，pip 直装 |
| ML/GPU | 无原生 | Tensor API 支持 GPU/ML |

- Open3D 有 **legacy** (`o3d.geometry`) 和 **tensor** (`o3d.t.geometry`) 两套 API 并存，tensor 是未来方向，不能隐式互转。
- PCL 官方近年也在补并行：`NormalEstimationOMP` dynamic schedule (PR #5775)、SHOT (PR #6400)、FarthestPointSampling (PR #6287)、搜索模块 (PR #6284)、nanoflann 替代 FLANN (PR #6332)。但仍是“打补丁”模式。

### 可微渲染
- **不可微（Open3D 普通渲染）**：光栅化是黑盒，不保留中间量，梯度断在渲染步。
- **可微（PyTorch3D）**：①保留中间张量（`pix_to_face/zbuf/dist/bary_coords`，每像素每面约 48 字节）用于反传；②软光栅化，把“点归属像素”的硬判定换成连续加权，梯度可端到端回传。
- 代价：更慢、更吃显存。Open3D 0.17 起借 Mitsuba 做可微渲染，并暴露渲染中间数据，但不在内部重写 autograd。

---

## 11. 今日总结

### 学会了
- 创建 tensor（tensor/zeros/ones/rand/arange）
- 属性 shape/dtype/device（device 只需理解概念）
- 逐元素 `*` vs 矩阵乘 `@`；`sum/mean(dim=k)` = 压扁第 k 维
- 索引切片、条件筛选
- 变形 reshape/view/unsqueeze/squeeze/transpose；stride 与连续内存
- numpy 互转共享内存
- 旋转保距验证（误差 ~1e-7）

### 答得不稳 / 卡住的
- `arange` 结果是 1D `[2]`，曾误写成 `[1,2]`
- `unsqueeze` 非原地，需接返回值
- `sum(dim)` 的 0/1 语义，靠“压扁哪维”记
- **线代：行向量/列向量与 `pts @ R.T` 的转置来源，看晕了，没吃透**
- `norm(dim)` 的 dim 含义一度没懂
- 综合练习中“加平移后到原点距离会变”这个验证逻辑

### 明天复习
- 线代补课：转置乘积法则 `(AB)ᵀ=BᵀAᵀ`、行存 vs 列存为何转置
- 对照 PCL `transformPointCloud` 源码，看 `se3` 逐点转列向量
- 重做综合练习第 3 步（加平移后验证点间距离不变）
- 4×4 齐次变换版本演练
- 补齐 `view` vs `reshape` vs `contiguous` 的 stride 实测

---

*注：本文档由 Day 1 互动学习整理，PyTorch 2.2.x / Intel Mac / CPU only。*
