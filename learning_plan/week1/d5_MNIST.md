# Day 5 清单：DataLoader 与 MNIST

**今日目标：** 在真实数据集上训练一个分类器，准确率达到 97% 以上，并**第二次默写训练循环，这次不看任何提示**。

## 先说今天会新出现的东西

吸取昨天的教训，先把新名词列出来，再用：

| **新东西** | **是什么** | **类比** |
| :-: | :-: | :-: |
| Dataset | 能按编号取出"一个样本"的对象 | 一个带索引的数据列表 |
| DataLoader | 把样本打包成一批一批（batch）送进模型，可打乱顺序 | 你手写循环里的"取一小批数据" |
| epoch | 把整个数据集完整过一遍 | 一轮 |
| nn.Flatten() | 把 28×28 的图片压成 784 维向量 | reshape |
| nn.CrossEntropyLoss() | 分类任务的损失函数，输入是**未经 softmax 的原始分数**和整数标签 | 替代昨天的 MSELoss |
| 准确率 | 预测对的样本占比 | (pred.argmax(1) == y).float().mean() |
两个新规则先记住：

* 用 CrossEntropyLoss 时，模型最后一层**不要**加 softmax，它内部已经做了
* 评估时用 model.eval() 加 with torch.no_grad():，前者切换模型状态，后者关掉梯度追踪（你 Day 2 实验4做过）

## 时间安排

| **时段** | **时长** | **内容** |
| :-: | :-: | :-: |
| A 输入 | 1h | 官方教程三节 |
| B 动手 | 2h | MNIST 训练 + 对比实验 |
| C 输出 | 0.5h | 实验表格 |
| D 复盘 | 0.5h | 第二次默写（不看提示） |

### A. 输入（1h）

官方 Learn the Basics，继续用中文翻译版，按顺序读这三节：

* [x] **Datasets & DataLoaders**（约20分钟）：只抓"Dataset 取单个样本，DataLoader 打包成批"这一句
* [ ] **Build the Neural Network**（约20分钟）：你昨天已经用过 nn.Sequential 和 nn.Linear，这节会比较熟
* [ ] **Optimizing Model Parameters**（约20分钟）：里面就是完整的训练循环，和你昨天写的是同一个骨架，多了 train 和 test 两个函数

⠀走神了就停，直接去做 B。

### B. 动手（2h）

**第一部分：加载数据（约20分钟）**

* [x] 用 torchvision.datasets.MNIST，root 指定一个目录，train=True，download=True，transform=ToTensor()
* [x] 同样方式加载测试集（train=False）
* [x] 用 DataLoader(dataset, batch_size=64, shuffle=True) 包装训练集，测试集 shuffle=False
* [x] 取一个 batch 看看：x, y = next(iter(train_loader))，打印 x.shape 和 y.shape，**先预测再核对**（提示：形状里有批大小、通道数、高、宽）
* [x] 用 matplotlib 画出前几张图和它们的标签

下载如果很慢或失败，是网络问题，把报错贴给我，我给你备选办法，别在这里耗时间。

**第二部分：搭模型并训练（约40分钟）**

* [x] 模型：nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
* [x] 损失：nn.CrossEntropyLoss()，优化器：torch.optim.Adam(model.parameters(), lr=1e-3)
* [x] 训练循环：外层 for epoch，内层 for x, y in train_loader，里面还是你熟悉的五步
* [x] 训练 3 个 epoch，每个 epoch 结束后打印平均 loss
* [x] 写评估：model.eval() + torch.no_grad()，在测试集上算准确率。**目标 97% 以上**
* [x] 把评估前后的 model.train() 和 model.eval() 加对位置，评估完记得切回来

**第三部分：对比实验（约50分钟）**
每个实验都用上面的流程，每次只改一个变量，各训练 3 个 epoch，记录最终测试准确率。建议把训练和评估包成函数，方便重复调用。

* [x] 学习率：0.1、0.01、0.0001（优化器固定 Adam）
* [x] batch size：16、64、256（学习率固定 1e-3）
* [x] 优化器：SGD(lr=0.01) 对比 Adam(lr=1e-3)

batch size 16 在 CPU 上会比较慢，如果单次实验超过几分钟，只训练 1 个 epoch，并在笔记里注明。

**机动：** 准确率上不去时先检查三件事：是否漏了 Flatten；最后一层是否误加了 softmax；zero_grad 是否在循环里。

### C. 输出（0.5h）

* [x] 做一张实验表格：每行一个实验（变量、取值、最终准确率、训练耗时）
* [x] 每个变量各写一句结论，例如"学习率太大时……，太小时……"
* [x] 代码推到你自己的 GitHub

### D. 复盘（0.5h）

**第二次默写，这次不看任何提示：**

* [x] 在空白 cell 里写出一个完整的训练循环，用昨天的 sin 拟合就行，不要看昨天的代码，也不要看我的五步提示
* [x] 口述：model.train() 和 model.eval() 的作用是什么？（现在这个模型里它们没有实际差别，但你要知道它们存在的原因，答不上来记入笔记，Day 6 会讲）
* [x] 口述：学习率太大和太小各会出现什么现象？

⠀默写卡住了也别急着翻答案，先想 3 分钟，真的写不出再看，并把卡住的位置记下来。

## 今日完成标准

1 测试准确率达到 97% 以上
2 完成三组对比实验，有结果表格
3 不看提示默写出训练循环（卡住的步骤记录下来也算有效）
4 能说清楚 DataLoader 做了什么，以及 CrossEntropyLoss 为什么不需要 softmax

## 如果卡住了

* **时间超了：** 保住第一、二部分和 D 的默写，对比实验只做学习率那一组
* **准确率远低于 97%：** 把代码贴给我
* **Intel Mac 跑得太慢：** MNIST 加这个小模型在 CPU 上每个 epoch 一般是几秒到十几秒量级，如果远超这个，把耗时告诉我

## 补上我昨天预告过的：train() 和 eval()

有些层在训练和评估时行为不同，比如 Dropout（训练时随机丢弃神经元，评估时不丢）和 BatchNorm（训练时用当前批的统计量，评估时用累积统计量）。model.train() 和 model.eval() 就是切换这个开关。你现在的模型里没有这两种层，所以暂时看不出差别，但养成习惯，以后加了这些层就不会出错。
