# Concept Node

## Transform (`torchvision.transforms`)

- 训练集数据增强
  - `RandomResizedCrop(W)`: 随机裁出原图的一块（面积占原图8%-100%），再缩放成 `W x W`
  - `RandomHorizontailFlip`: 以50%的概率左右翻转

- 验证集
  - `Resize(H)`: 将图的短边缩放到H，长宽比保持不变
  - `CenterCrop(W)`: 从正中间裁出 `W x W`

- `ToTensor()`
  - 做两件事:
    - 把 `PIL` 图片转成 `tensor`
    - 把像素值从 `[0,255]` 整数缩放到 `[0.0,1.0]` 浮点，并把维度从 `H×W×C` 变成 `C×H×W`（PyTorch 要通道在前）。
  - 等效 `v2.ToImage(), v2.ToDtype(torch.float32, scale=True)`

- `Normalize()` 要求输入是 tensor，且要求浮点、通道在前；所以必须放在 `ToTensor()`后面

## AMP

[AMP Note](./daily_tasks/week2/d4_note.md)

## CNN

[CNN Note](./daily_tasks/week2/d1_note.md)

## ResNet

**残差块**：`out = f(x) + x`

- 为什么有用：
  - **块只学"在输入基础上改多少"，好学**。 如果某一层没什么可学的，`F` 只要输出接近 `0`，这一层就等于恒等映射，不会破坏前面已经学到的东西。`ResNet` 论文发现，普通网络加深到一定程度后，训练误差反而更高，而且不是过拟合，是优化变难了。残差结构缓解了这个问题。
  - **加法对梯度原样分发，梯度能沿捷径回传**。 链式法则：对 y = F(x) + x 求导，得到 F'(x) + 1。这个 "+1" 意味着梯度可以不经过任何卷积层，直接传回前面，层数再多也不容易衰减到零（**梯度消失**）。
  
- **downsample**：形状对不上时，捷径用 `1×1` 卷积（+`BN`）把 `x` 调成和 `f(x)` 一样的通道数和尺寸。

- `ResNet18` **每个 layer 有 2 个块 (BasicBlock)**。第一个块"换挡"（通道翻倍、尺寸减半，有 downsample），第二个块在新形状上直接加工。layer1 例外，输入输出都是 64 通道，两个块都没有 downsample。

- `ResNet50` 等更深的网络用的是**Bottleneck**。也是在每个layer的第一个块里加入了downsample。

- ResNet **不是 Sequential**，而是自定义 `nn.Module`：各层存成属性（`conv1`、`bn1`、`layer1`~`layer4`、`avgpool`、`fc`），`forward` 里自己写数据流动。因为有残差连接，不是一条直线。

## Attention

[Attention Note](./daily_tasks/week2/d5_note.md)
