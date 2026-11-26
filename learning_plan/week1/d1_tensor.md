# Day 1 清单：环境与 Tensor<!-- {"fold":true} -->

**今日目标：** 环境跑通，并熟练操作 tensor。

## 时间安排

| **时段** | **时长** | **内容** |
| :-: | :-: | :-: |
| A 输入 | 1h | 看视频 + 读官方教程 |
| B 动手 | 2h | 配环境 + 敲代码 |
| C 输出 | 0.5h | 写笔记 |
| D 复盘 | 0.5h | 合上资料自测 |

### **A. 输入（1h）**

* [x] **3Blue1Brown《神经网络》第1章**（约20分钟）。YouTube 或 B 站搜 "3Blue1Brown 神经网络"，这集只建立直觉，不用记公式。
* [x] **PyTorch 官方 Learn the Basics 的 Tensors 一节**（约40分钟）。官网 pytorch.org/tutorials 里找，建议边读边在 Colab 里运行里面的代码。

⠀如果英文吃力，备选是 B 站搜 "小土堆 PyTorch 深度学习快速入门"，看前几集讲环境和 tensor 的部分，但官方教程仍然建议过一遍。

### **B. 动手（2h）**

**1\. 配环境（约40分钟）**

* [x] 二选一：
  * **有 NVIDIA 显卡：** 装 Miniconda，建环境 conda create -n torch python=3.10，激活后去 pytorch.org 首页，用选择器按你的系统和 CUDA 版本生成安装命令，不要自己瞎拼
  * **没有显卡：** 打开 Google Colab，新建 notebook，菜单选"运行时 → 更改运行时类型 → GPU"
* [x] 验证：运行 import torch; print(torch.**version**, torch.cuda.is_available())，GPU 环境应该输出 True

⠀**2. Tensor 基础操作（约50分钟，全部亲手敲，不要复制粘贴）**

* [x] 创建：torch.tensor、torch.zeros、torch.ones、torch.rand、torch.arange
* [x] 属性：对每个 tensor 打印 .shape、.dtype、.device
* [x] 运算：逐元素加减乘除、矩阵乘法 @、sum、mean
* [x] 索引切片：取某一行、某一列、条件筛选，例如 x[x > 0.5]
* [x] 变形：reshape、view、unsqueeze、squeeze、transpose，每个都打印前后 shape 对比
* [x] 与 numpy 互转：tensor.numpy() 和 torch.from_numpy()，然后改其中一个的值，观察另一个是否跟着变（它们共享内存）
* [ ] 搬运设备：x.to("cuda") 和 x.cpu()，试试两个在不同设备上的 tensor 相加会报什么错

⠀**3. 点云练习（约30分钟）**
用你熟悉的东西建立手感：

* [x] 生成一个 N×3 的随机点云：pts = torch.rand(1000, 3)
* [x] 构造绕 Z 轴旋转 30° 的 3×3 旋转矩阵 R（用 torch.tensor 手写，角度先用 math.radians 转弧度）
* [x] 做旋转加平移：pts_new = pts @ R.T + t，其中 t 是长度为 3 的平移向量
* [x] 验证：旋转后点到原点的距离应保持不变，用 torch.norm(..., dim=1) 比较前后是否一致
* [x] 思考：为什么这里是 pts @ R.T 而不是 R @ pts？（提示：看 shape）

### C. 输出（0.5h）

* [ ] 写一页笔记，回答三个问题：
  0. tensor 和 numpy 数组有什么异同？
  1. shape、dtype、device 各表示什么？
  2. 今天踩了哪些坑？

### D. 复盘（0.5h）

合上所有资料，不看笔记：

* [x] 凭记忆新建一个 tensor，并写出查看它三个属性的代码 -> `shape` `dtype` `device`
* [ ] 凭记忆写出"把 tensor 搬到 GPU 再搬回来"的代码 -> `x.to("cuda")` `x.to("cpu")`
* [ ] 口头解释：为什么 tensor 需要 device 这个属性？-> **device 标记数据在哪种“内存 + 计算单元”上，因为 CPU 和 GPU 是物理分离的两块内存，数据在哪决定了运算在哪做。**

## 今日完成标准<!-- {"fold":true} -->

四条都满足才算 Day 1 过关：
0. 环境能跑，torch.cuda.is_available() 结果符合预期（Colab 或本地 GPU）

1. 点云旋转平移练习跑通，且距离验证成立
2. 不看资料能写出创建 tensor、查属性、搬运设备的代码
3. 能解释 device 的作用

## 如果卡住了

* **CUDA 版本装不上：** 这是最常见的坑。先别纠结，直接去 Colab 学，本地环境之后再慢慢修，别让它吃掉你一整天
* **时间超了：** 环境配置最容易超时。保住 B 的第 2、3 部分和 D 的复盘，笔记可以简写
* **报错看不懂：** 把完整报错贴给我
