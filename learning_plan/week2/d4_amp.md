# Day 4 清单：AMP 混合精度、Checkpoint、ResNet 补课

**今日目标：** 给 Day 3 的训练加上混合精度并测出速度和显存的变化，学会保存和恢复训练，并补上残差网络。

## 今天的新概念

| 概念 | 是什么 | 为什么需要 |
|---|---|---|
| FP32 / FP16 / BF16 | 浮点数精度：32 位、16 位、16 位（指数范围更宽） | 位数少，显存占用和计算量都小 |
| 混合精度（AMP） | 大部分运算用 16 位，对精度敏感的运算自动保持 32 位 | 提速省显存，精度基本不损失 |
| `autocast` | 上下文管理器，进入后自动选择每个算子用哪种精度 | 不用手动改模型 |
| `GradScaler` | 把 loss 放大后再反向传播，更新前再缩回 | FP16 数值范围小，很小的梯度会下溢成 0，放大能避免 |
| `state_dict` | 一个字典，保存模型所有参数 | 保存和加载的标准对象 |
| Checkpoint | 训练中途保存的快照（模型、优化器、轮数） | 中断后能接着训，还能保留最好的版本 |

**一个要点：** BF16 的数值范围和 FP32 一样宽，所以用 BF16 时**不需要** GradScaler，只有 FP16 才需要。你的 RTX 4060 属于较新的架构，应当支持 BF16，我没有核实具体型号的支持情况，所以第3步里让你用代码确认。

## 时间安排

| 时段 | 时长 | 内容 |
|---|---|---|
| A 输入 | 1h | AMP、Checkpoint、ResNet 三块阅读 |
| B 动手 | 2h | 四个任务 |
| C 输出 | 0.5h | 对比表 |
| D 复盘 | 0.5h | 默写 |

**今天用 Linux GPU 机器。**

## A. 输入（1h）

- [x] **AMP（25分钟）**：PyTorch 官方 Automatic Mixed Precision recipe（`pytorch.org/tutorials/recipes/recipes/amp_recipe.html`），读中文翻译。重点：`autocast` 包住哪几行、`GradScaler` 的三行调用顺序（`scale(loss).backward()`、`step`、`update`）
- [x] **Checkpoint（15分钟）**：官方 Learn the Basics 里的 Save and Load the Model 一节，再搜一下 "saving and loading a general checkpoint"，看保存模型、优化器、epoch 的写法
- [x] **ResNet（20分钟）**：上一条消息里说的补课。ResNet 原论文（`arxiv.org/abs/1512.03385`）的 Figure 2 和 3.1、3.2 两节，或者李沐书里 ResNet 一节，或 B 站 "李沐 ResNet 论文精读"

**API 提醒：** AMP 的接口有新旧两套。较新的 PyTorch（我印象里大约 2.3 以后）用 `torch.amp.GradScaler("cuda")` 和 `torch.autocast(device_type="cuda", dtype=torch.float16)`，旧写法是 `torch.cuda.amp.GradScaler()` 和 `torch.cuda.amp.autocast()`。先 `print(torch.__version__)`，如果新写法报错，换旧写法。

## B. 动手（2h）

**任务1：给 Day 3 加上 AMP（30分钟）**

- [x] 取 Day 3 的特征提取或全量微调代码，改成：

```python
scaler = torch.amp.GradScaler("cuda")
# 每个 batch：
with torch.autocast(device_type="cuda", dtype=torch.float16):
    out = model(x)
    loss = loss_fn(out, y)
optimizer.zero_grad()
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

- [x] 想一想：为什么 `autocast` 只包前向和 loss，反向传播不在里面？
- [x] 训练 10 个 epoch，对比和 Day 3 的验证准确率，应当基本一致（差几张图在噪声范围内）

**任务2：测速度和显存（30分钟）**

Day 3 的数据集太小，每个 epoch 只有几个 batch，看不出 AMP 的差别。今天用合成数据做基准测试，只比计算：

```python
x = torch.randn(64, 3, 224, 224, device="cuda")
y = torch.randint(0, 2, (64,), device="cuda")
```

- [x] 用 ResNet18 和这批假数据，分别测 FP32、FP16（autocast + GradScaler）、BF16（autocast，不用 scaler）三种模式
- [x] 每种先跑 10 次预热（不计时），再跑 50 次训练步
- [x] 计时前后加 `torch.cuda.synchronize()`，因为 GPU 运算是异步的，不加会测得过短，上周你已经见过这个现象
- [x] 每种模式前调用 `torch.cuda.reset_peak_memory_stats()`，之后用 `torch.cuda.max_memory_allocated()` 读峰值显存
- [x] 记录：每步耗时、每秒处理的图片数、峰值显存
- [x] 再把 batch size 增大到 128 或 256 测一次，看收益有没有变化，爆显存就停

**预期管理：** 小模型、小 batch 下 AMP 的提速可能不明显，甚至有额外开销，在更大的模型和 batch 下收益才会明显。哪种结果都值得记入笔记，不用怀疑自己。

**任务3：Checkpoint 与恢复训练（25分钟）**

- [x] 在 Day 3 的训练循环里，每个 epoch 结束保存：

```python
torch.save({
    "epoch": epoch,
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "scaler": scaler.state_dict(),
}, "ckpt.pt")
```

- [x] 额外：保存验证准确率最高的那一版为 `best.pt`
- [x] **恢复测试（重点）：** 训练 3 个 epoch 后停掉，**重启 Jupyter 内核**，重新创建模型、优化器、scaler，加载 checkpoint（用 `torch.load(path, map_location=device)` 再 `load_state_dict`），接着训练。观察 loss 是延续之前的水平，而不是从头开始
- [x] 推理时加载模型：只加载 `model` 那一项，调用 `model.eval()`，在验证集上算一次准确率，应当和保存时一致
- [x] 想一想：为什么推荐保存 `state_dict`，而不是整个模型对象？（提示：看看整个对象保存时依赖什么）

**任务4：ResNet 补课（35分钟）**

- [x] `print(torchvision.models.resnet18())`，对照输出读结构，找到某个 block 里的 `downsample`，回答：它为什么存在？
- [x] 手写一个 BasicBlock：`conv3x3 → BN → ReLU → conv3x3 → BN`，再加上 shortcut `x`，最后 ReLU。先写输入输出通道相同的版本
- [x] **梯度实验：** 建两个 30 层的网络，不要用 BN，每层 `Linear(64, 64)` 加 ReLU。一个是普通堆叠，一个是每层变成 `x = x + relu(linear(x))`。各做一次前向、算 loss、反向，打印第一层和最后一层权重梯度的范数
- [x] 梯度大小受初始化影响，别当绝对数字，看两个网络第一层梯度的**相对大小和趋势**。如果残差网络的梯度反而变得很大，试着缩小每一层的输出再比，这本身也是个发现

**机动：** 任务4的梯度实验可以缩短，保住 BasicBlock 手写。

## C. 输出（0.5h）

- [ ] 表格：FP32 / FP16 / BF16 三种模式的每步耗时、吞吐量、峰值显存，batch 64 和更大 batch 各一行
- [ ] 一句话：AMP 在你这台机器上的收益有多大，什么条件下收益更明显
- [ ] 画一张残差块的结构图，标出 shortcut 和 `downsample`
- [ ] 写下：为什么残差让深层网络更好训练（用到 `F'(x) + 1`）
- [ ] 代码推到你自己的 GitHub，**`.pt` 文件不要提交**，加进 `.gitignore`

## D. 复盘（0.5h）

合上资料：

- [ ] 默写：AMP 版训练循环里 `autocast` 和 `GradScaler` 那几行
- [ ] 默写：保存和加载 checkpoint 的代码
- [ ] 口述：FP16 为什么需要 GradScaler，BF16 为什么不需要？
- [ ] 口述：`downsample` 是干什么的？残差块为什么好训练？
- [ ] 保持手感：用 5 分钟默写一遍基础训练循环，不看提示

## 今日完成标准

1. AMP 版训练精度和 FP32 基本一致，有耗时和显存的对比表
2. 完成了重启后恢复训练的测试，loss 是接着之前走的
3. 手写出 BasicBlock，并做完梯度对比
4. 能口述 GradScaler 的作用和残差的两点好处

## 容易踩的坑

- **新旧 API 混用报错：** 先查 `torch.__version__`，整套都用同一种写法
- **计时结果乱跳：** 忘了 `synchronize()`，或者没做预热
- **加载 checkpoint 报错：** 先检查模型结构和保存时是否一致，设备用 `map_location` 指定
- **显存不足：** 把 batch size 调小。8GB 对 ResNet18 加 224 分辨率的 batch 256 可能偏紧，不行就用 128
- **时间超了：** 保住任务1、3，任务2 只测 batch 64，任务4 只手写 block

## 明天预告

Day 5 是读 FoundationPose 的代码，不需要 GPU，也不用跑。你要画出一张数据流图：输入是什么、经过哪些模块、输出是什么。读的时候留意两件事：有没有残差结构，以及它需要什么输入（比如有没有要求首帧的物体 mask，这一点我之前凭记忆说过，需要你核实）。

另外，Day 6 的自测里我打算加一个"环境预检"，目的是测试 FoundationPose 的 Docker 环境能不能在你的机器上跑起来。这涉及装 Docker 和 NVIDIA Container Toolkit，属于系统级改动，如果你还没有和公司确认可以动这台机器，建议这两天问一句。

## 明天汇报时告诉我

1. AMP 三种模式的耗时和显存数字，有没有意外
2. 恢复训练测试的结果
3. 梯度实验里两个网络第一层的梯度比
4. 默写时卡在哪一步
