# Week 1 · Day 5 笔记：DataLoader 与 MNIST

## 1. 新概念

| 概念 | 是什么 |
|---|---|
| Dataset | 带索引的样本列表。`dataset[i]` 取第 i 个样本，`len(dataset)` 看总数 |
| DataLoader | 把 Dataset 按 `batch_size` 分批，可选 `shuffle` 打乱。遍历时才现场取样本打包成 `(x, y)` |
| epoch | 把整个数据集完整过一遍 |
| `nn.Flatten()` | 把 `[N,1,28,28]` 压成 `[N,784]`，**批大小那一维保留** |
| `CrossEntropyLoss` | 分类损失，输入是未经 softmax 的 logits 和整数标签 |
| 准确率 | `(pred.argmax(1) == y).float().mean()` |

## 2. 数据加载

```python
train_data = datasets.MNIST(root="data", train=True, download=True, transform=ToTensor())
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
```

- MNIST 训练集 60000 张，测试集 10000 张，单张 `[1, 28, 28]`（通道、高、宽）。
- `ToTensor()`：转成张量，并把像素从 0~255 缩放到 0~1。
- 一个 batch：`x` 是 `[64, 1, 28, 28]`，`y` 是 `[64]`。
- 批数 = 向上取整(60000 ÷ 64) = **938**，最后一批只有 32 张。测试集：10000 ÷ 64 → 157 批，最后一批 16 张。
- `DataLoader` 不是列表，不能 `train_loader[0]`，只能遍历，或用 `next(iter(train_loader))` 取一批。
- `shuffle=True` 时每次 `iter()` 的第一批都不同；测试集用 `shuffle=False`，顺序固定、结果可复现。
- 画图：`plt.imshow(x[i].squeeze(), cmap="gray")`，`squeeze()` 去掉通道维，得到 `[28, 28]`。

## 3. 模型与损失

```python
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
)
```

- 输出 `[64, 10]`，10 个数叫 **logits**（原始分数），最大的位置就是预测的数字。
- 参数量：`Linear(784,128)` = 785×128 = 100480，`Linear(128,10)` = 1290，总计 **101770**。
- **`CrossEntropyLoss` 内部已经包含 softmax，模型最后一层不要再加 softmax**，否则等于做两次。
- loss 默认对 batch 内取平均，所以不同 batch size 下数量级可比（batch 越小，平均值越抖）。
- **瞎猜基准线**：10 分类刚开始训练时 loss ≈ −ln(0.1) ≈ **2.3**。第一步 loss 离 2.3 很远，多半是哪里写错了。

## 4. 训练循环五步

```python
for epoch in range(3):
    for x, y in train_loader:
        pred = model(x)            # 1. 前向
        loss = loss_fn(pred, y)    # 2. 算 loss
        optimizer.zero_grad()      # 3. 清梯度
        loss.backward()            # 4. 反向传播
        optimizer.step()           # 5. 更新参数
```

- 一个 epoch 里参数更新 938 次（每批一次），而不是 1 次。
- 和 sin 拟合是同一个骨架，只是外面多套了一层 batch 循环。

## 5. 评估

```python
model.eval()
correct = 0
with torch.no_grad():
    for x, y in test_loader:
        correct += (model(x).argmax(1) == y).sum().item()
model.train()
print(correct / len(test_data))
```

- `model.eval()`：切换模型状态；`torch.no_grad()`：关掉梯度追踪省内存。两件不同的事，通常一起用。
- `argmax(n)` 会把第 n 维"消掉"：`[64,10]` 上 `argmax(1)` 得 `[64]`（每张图一个预测），`argmax(0)` 得 `[10]`。
- `train()/eval()` 的存在原因：Dropout、BatchNorm 等层在两种模式下行为不同。当前模型只有 Flatten/Linear/ReLU，没有实际差别（Day 2 在 BatchNorm 上真正看到了区别）。

## 6. 对比实验结果（各 3 个 epoch，每组只跑一次）

| 变量 | 取值 | 测试准确率 | 耗时 |
|---|---|---|---|
| 学习率（Adam） | 0.1 | 0.6517 | 29.6s |
| | 0.01 | 0.9615 | 29.3s |
| | 0.001 | 0.9689 | 28.9s |
| | 0.0001 | 0.9225 | 30.8s |
| batch size | 16 | 0.9729 | 39.8s |
| | 64 | 0.9691 | 29.3s |
| | 256 | 0.9511 | 26.7s |
| 优化器 | Adam 1e-3 | 0.97 | 29.1s |
| | SGD 0.01 | 0.9011 | 29.0s |
| | SGD 0.1（补充） | 0.955 | 28.1s |

另：训练 4 个 epoch 时测试准确率 **0.9715**，3 个 epoch 在 0.968~0.970 之间波动，达到 97% 目标。

## 7. 各变量结论

- **学习率**：太大（0.1）时每步冲过最优点，loss 来回震荡，准确率只有 65%；太小（1e-4）时方向对但下降太慢，3 个 epoch 走不到位，92%；1e-3 附近最好。学习率只影响每步走多远，不影响每步计算量，所以耗时几乎不变。（震荡和"下降慢"是从原理推的，这次没有打印 loss 直接验证。）
- **batch size**：batch 越大，每个 epoch 的**更新次数**越少（60000÷batch），相同 epoch 数下训练不充分，准确率越低，但耗时更短；batch 越小更新越频繁，准确率略高但更慢。每个 epoch 过的图片总数永远是 60000。16 与 64 只差 0.4 个百分点，在随机波动内；256 低 1.8 个百分点，趋势较可信。
- **优化器**：SGD(0.01) 所有参数用同一个固定步长，3 个 epoch 学得慢；Adam 按每个参数的梯度历史自适应步长。但 SGD 用 0.1 反而到 95.5%，而 Adam 用 0.1 崩到 65%。**同一个 lr 数字在不同优化器里不能直接比较**，结论只在这组设定下成立。

## 8. 函数化（方便重复实验）

`train_and_eval` 的演进：先固定 train_loader，再加 `batch_size` 参数（函数里新建 DataLoader），再加 `opt_name`（用 if/else 选优化器）。**每次调用都在函数里重新创建 model 和 optimizer，这是"每次从头训练"的关键**（优化器绑定的是旧模型的参数）。

## 9. 复盘记录

- 默写 sin 拟合训练循环：五步顺序全对，只有一开始忘了 loss function（想起是 `MSELoss`，回归任务）。
- 遇到 dtype 报错 `mat1 and mat2 must have the same dtype, but got Double and Float`：数据用 `.double()` 而模型参数默认 float32，改成 `.float()` 解决。**数据和模型参数类型必须一致，PyTorch 默认 float32。**
- `train()/eval()`：切换训练/评估模式，部分层（Dropout、BatchNorm）行为不同。
- DataLoader：按 batch_size 分批、可选打乱，遍历时逐批取出 `(x, y)`。
- `CrossEntropyLoss`：内部已含 softmax。

## 10. 易错点

1. 批数是**向上取整**，不是 +1（60000÷64 = 937.5 → 938）。
2. `Flatten` 不压批大小那一维。
3. `argmax(1)` 才是"每张图一个预测"。
4. batch 越大，更新次数越少，不是"每个 batch 图片更多所以学得更好"。
5. 对比实验单次结果有零点几个百分点的随机波动，差别太小不要急着下结论。
6. `import` 三种写法：`import A.B as C`（别名）、`from A import B`（取出）、`import A.B`（必须写全名）。
