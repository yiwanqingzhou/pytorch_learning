# 第2周 Day 4 笔记：AMP、Checkpoint、ResNet 补课

## 1. 浮点格式
| 简称 | 全名 | 位数（符号/指数/尾数） | 最大值 | 特点 |
|---|---|---|---|---|
| FP32 | 单精度 | 1/8/23 | 约 3.4×10³⁸ | 范围宽，精度高 |
| FP16 | 半精度 | 1/5/10 | 约 65504 | 范围窄，小数易下溢 |
| BF16 | Brain Floating Point 16 | 1/8/7 | 约 3.4×10³⁸ | 范围同 FP32，精度更粗 |

- 用 `torch.finfo(dtype)` 可查数值上下限和精度 `eps`（已验证 BF16 的 max 远大于 FP16）。
- FP16 最小正规数约 6.1×10⁻⁵，更小的数会丢精度直至变 0（下溢）。

## 2. AMP（自动混合精度）
- **混合精度**：卷积、矩阵乘法等用 16 位，求和、softmax、损失等敏感运算保持 FP32。**自动**：PyTorch 逐个运算选精度。
- 两个零件：
  - **autocast**：`with torch.autocast(device_type="cuda", dtype=...)`，前向时自动选精度。
  - **GradScaler**：loss 放大后再反向，防止 FP16 小梯度下溢；更新前缩回；放大倍数自动调整。
- 三行顺序：`scaler.scale(loss).backward()` → `scaler.step(optimizer)` → `scaler.update()`。`scaler` 要在循环外创建一次。
- **主参数一直是 FP32**，优化器更新的是 FP32 那份，所以缩回梯度时不丢精度。
- **BF16 不需要 GradScaler**：范围同 FP32，小梯度不下溢。
- **为什么 backward 不放进 autocast**：前向时每个运算的精度已定，反向沿计算图照办（你的表述："autocast 在前向里已经确定好 backward 的精度"）。
- 忘了 GradScaler 用 FP16：不报错，梯度特别小的那部分参数更新受影响，现象是"能跑但可能变差"，程度取决于任务（推理，未实验）。
- `autocast(..., enabled=...)` 可用开关让同一段代码兼容 FP32 和 AMP。

## 3. AMP 版准确率（任务1）
- 特征提取、lr=1e-3、10 epoch：两次 0.948 和 0.935，Day 3 FP32 为 0.954，差几张图，在噪声范围内。
- 固定 `torch.manual_seed` 后两次结果一致，只说明同代码重复稳定，不能说明 AMP 与 FP32 谁更准。

## 4. 速度与显存基准（任务2，RTX 4060，ResNet18，合成数据，单次运行）
| batch | 模式 | 每步耗时 | 吞吐量（张/秒） | 峰值显存 |
|---|---|---|---|---|
| 64 | FP32 | 149.5 ms | 428 | 1548 MB |
| 64 | FP16 | 82.6 ms | 775 | 969 MB |
| 64 | BF16 | 87.9 ms | 728 | 969 MB |
| 128 | FP32 | 298.5 ms | 429 | 2924 MB |
| 128 | FP16 | 163.4 ms | 784 | 1757 MB |
| 128 | BF16 | 174.3 ms | 734 | 1757 MB |
| 256 | FP32 | 599.5 ms | 427 | 5637 MB |
| 256 | FP16 | 328.6 ms | 779 | 3266 MB |
| 256 | BF16 | 351.2 ms | 729 | 3266 MB |

**已验证：**
- FP16 提速约 1.8 倍，BF16 约 1.7 倍，不随 batch 变化。
- 吞吐量基本不随 batch 变，耗时随 batch 成正比。
- FP16/BF16 显存省约 37~42%，两者显存完全相同。
- FP16 比 BF16 快约 6~7%，三个 batch 方向一致。

**推测，未验证：**
- ResNet18 在 batch 64 时 GPU 已吃满，所以提速比不变。
- 显存省的比例随 batch 升高，是因为激活值占比变大。
- FP16 更快可能因为 4060 上某些路径优化更好。
- 更大模型下 AMP 收益是否更明显：没测。
- 冻结后显存更小：没测。

**注意：** 第一次测 batch 64 显存是 FP32 1761 MB / FP16 1187 MB，后来是 1548 / 969 MB，耗时基本没变。原因不确定，可能是代码改动或显存残留状态，表里以后一组为准。

**AMP 收益一句话：** 在这台 4060 上，ResNet18 用 FP16 AMP 约提速 1.8 倍、省显存约 37~42%，batch 64~256 提速倍数没变；更大模型是否更明显今天没测。

## 5. GPU 计时要点
- GPU 运算是**异步提交**（像点菜后服务员记单就走，不等做好）。不加 `synchronize()`，测到的只是提交时间，**偏小**。（别和 `detach` 混淆，两者无关。）
- 标准写法：计时前 `torch.cuda.synchronize()`，计时后再 `synchronize()`，且在循环外。
- **预热**：GPU 首次运行要做一次性准备，先跑 10 步不计时。
- `reset_peak_memory_stats()` 放在预热后、计时前。不重置，峰值是历史最高值只升不降，后面模式会被前面最高的盖住。`max_memory_allocated` 统计实际分配，不含缓存。
- 把基准写成以 `dtype` 为参数的函数，每次新建 model/optimizer/scaler，避免状态污染。

## 6. Checkpoint（任务3）
- **`state_dict`**：字典，"层名.参数名 → 张量"。BN 的 `running_mean/var` 也在里面（不是训练出来的参数，但是模型状态）。
- **为什么存 state_dict 而不是整个对象**：整个对象用 pickle，依赖类定义的文件路径和名字，换环境易失败；state_dict 只是数值，结构由自己重建（新版 PyTorch 对加载整个对象有安全限制，细节以文档为准）。
- **checkpoint 存四样**：`epoch`、`model`、`optimizer`（Adam 的动量等历史，不存则"失忆"）、`scaler`，另加了 `acc`。
- 恢复流程：重建结构（含换头、`.to(device)`）→ `torch.load(path, map_location=device)` → 各自 `load_state_dict`。**先建结构再灌数值**，不先换头会因形状（1000 vs 2）报错。
- 保存时 `scaler` 可能是 `None`，要判断：`scaler.state_dict() if scaler else None`。
- 应该**每个 epoch 存最新版（ckpt.pt）**，准确率更高时**另存 best.pt**。
- **实测：**
  - 加载后接着训，第 1 个 epoch 0.928，接上了之前水平；不加载则和第一次训练一样，等于从头开始。
  - 推理加载只用 `ckpt["model"]` + `eval()`，准确率与保存时 `ckpt["acc"]` 完全相等。
- 推测，未验证：优化器状态能让恢复后更平稳（没做"只加载 model"对照）。

## 7. 自定义 Module 与 ModuleList
- 骨架：`class X(nn.Module)`，`__init__` 里 `super().__init__()` 后把层存成 `self.xxx`，`forward` 里写数据流动。继承 `nn.Module` 才有 `parameters()`、`to()`、`state_dict()`。
- **`nn.ModuleList`**：能被登记的列表，用法像 list。**普通 list 里的层不会被登记**：实测 `parameters()` 数量 0（普通 list）对 6（ModuleList），优化器拿到空的、不报错也不更新，是隐蔽的坑。
- `Sequential` 也会登记层，但 `forward` 固定为一路传下去，插不进 `+ x`；需要层间额外操作（残差）用 `ModuleList` + 自己写 `forward`。

## 8. 手写 BasicBlock（任务4）
```python
class MyBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.sq = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels))
        self.relu = nn.ReLU()
    def forward(self, x):
        return self.relu(self.sq(x) + x)   # 最后的 ReLU 在加法之后
```
- `padding=1` 保持高宽；`bias=False` 因为后面接 BN。
- 实测 `[2,64,56,56]` 输入输出形状一致。

## 9. 梯度实验（30 层，无 BN，`Linear(64,64)`+ReLU，单次运行）
| 网络 | 第一层梯度范数 | 最后一层梯度范数 |
|---|---|---|
| 普通 | 2.0×10⁻⁹ | 约 82 |
| 残差（系数 1） | 约 231480 | 约 700444 |
| 残差（系数 0.1） | 约 40.4 | 约 81.6 |

- 普通网络是真正的梯度消失（极小但非 0），第一层与最后一层相差约 10¹¹ 倍。
- 残差网络梯度能传到第一层。系数 1 时梯度大到几十万，不是"更好"，是逐层累积，实际靠 BN 等控制；缩小分支后只差约 2 倍。
- 一次报错 `does not require grad` 是中途打错变量，不是梯度开关问题。
- 推测，未验证：系数 0.1 是随手取的，别的值没测；最后一层梯度与普通网络接近，可能因为离 loss 近。绝对数字受初始化影响，看相对大小。

## 10. 为什么残差好训练（`F'(x)+1`）
- 普通层 `out=f(x)`，导数 `f'(x)`；残差层 `out=x+f(x)`，导数 `1+f'(x)`。
- 反向传播是连乘 30 个局部导数。普通网络因子小于 1 时连乘趋近 0；残差因子至少保留那个 1，不会消失。加法对梯度原样分给两边，梯度顺着捷径回传。
- 严格说网络是多维的，1 是单位矩阵，`f'` 是雅可比矩阵，上面是简化写法。
- 一句话：残差层的导数是 `1+f'(x)`，那个 1 让梯度每层至少保留一份，连乘 30 次也不会消失。

## 11. 踩坑记录
- 新旧 AMP API：2.x 用 `torch.amp.GradScaler("cuda")` 和 `torch.autocast(device_type="cuda", ...)`。
- 模型要 `.to(device)`，否则和 GPU 上的数据设备不一致。
- `autocast` 的 `dtype` 别写死，BF16 模式下会实际按 FP16 算。
- 复述环境信息时，版本号请直接看一眼再记（你记的是 `2.15.0+cuda`，我怀疑有误，没核实）。

## 12. 完成情况
- [x] A 输入、B 任务1~4
- [x] C：对比表、AMP 一句话、`F'(x)+1`、GitHub（`.pt` 不提交）；残差块结构图你选择不画
- [ ] D 复盘（见下）

## 13. 没做/没答的小尾巴
- 加载时是否用 `ckpt["acc"]` 初始化 `best_acc`（否则恢复后第一个 epoch 会覆盖 best）
- "不加载"那次第 1 个 epoch 的具体数字
- 口述：为什么存 `state_dict` 而不是整个对象
- 任务2的速度/显存预测：未猜
- 选做：对照"只加载 model"和"三项都加载"；去掉 `eval()` 看推理准确率变不变

## 14. D 复盘待办（合上资料）
- 默写 AMP 训练循环里 `autocast` + `GradScaler` 那几行
- 默写保存和加载 checkpoint 的代码
- 口述：FP16 为什么需要 GradScaler，BF16 为什么不需要？
- 口述：`downsample` 是干什么的？残差块为什么好训练？
- 5 分钟默写基础训练循环，不看提示

## 15. 明天汇报
1. AMP 三种模式耗时和显存：见第 4 节；意外之处是 batch 64 到 256 提速倍数不变，且两次显存数字不同
2. 恢复训练测试：加载后第 1 个 epoch 0.928；推理加载准确率完全相等
3. 梯度实验：普通 2.0×10⁻⁹ vs 残差（系数 1）约 231480，系数 0.1 后约 40.4（最后一层约 81.6）。清单问的"第一层梯度比"需要你按自己的口径算
4. 默写时卡在哪一步：待 D 复盘后补充

## 16. 明天预告（Day 5）
读 FoundationPose 代码，不跑，画数据流图（输入、模块、输出）。留意有没有残差结构，以及输入需求（如是否要首帧物体 mask，需核实）。Day 6 的 Docker 环境预检涉及装 Docker 和 NVIDIA Container Toolkit，属于系统级改动，建议这两天先向公司确认。

---

Day 4 到此，剩 D 复盘。做完默写后，卡住的地方发给我，我帮你补进第 15 节第 4 项。
