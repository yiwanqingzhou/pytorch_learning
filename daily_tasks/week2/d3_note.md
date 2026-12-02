# 第2周 Day 3 笔记（最终版）：迁移学习（ResNet18 + 蚂蚁蜜蜂）

## 1. 核心概念
- **预训练**：在大数据集（ImageNet）上训练好的参数。骨干（backbone）学到边缘、纹理等通用特征，可复用。
- **换头**：`fc` 原本输出 1000 类，要换成自己的类别数。头的输出由类别定，所以必须换；骨干负责"看懂图片"，可复用。
- **特征提取**：冻结骨干，只训练新头。
- **全量微调**：所有层一起训练，学习率调小。
- **`weights=None`**：只要结构，参数随机初始化。`weights=ResNet18_Weights.DEFAULT`：结构 + ImageNet 参数。旧写法 `pretrained=True` 已过时。

## 2. 关键代码模式
```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.models import resnet18, ResNet18_Weights

model = resnet18(weights=ResNet18_Weights.DEFAULT)
for p in model.parameters():
    p.requires_grad = False                          # 先冻结
model.fc = nn.Linear(model.fc.in_features, 2)        # 后换头，新层默认 requires_grad=True
optimizer = optim.Adam(model.fc.parameters(), lr=1e-3)
```
- **顺序很重要**：先冻结，后换头。反过来新 fc 也会被冻住。
- 可训练参数量：`sum(p.numel() for p in model.parameters() if p.requires_grad)`
- **import 归属**：`torch` 管张量和训练，`nn` 管层和损失，`optim` 管优化器，`torchvision` 管图像相关的数据、变换、模型。

## 3. 数据处理要点
- `ImageFolder` 用子文件夹名当类别，按字母序编号（ants=0, bees=1）。训练集 244 张，验证集 153 张。`ImageFolder` 是 `DatasetFolder` 的子类（凭记忆，可用 `help()` 确认）。
- 训练集用随机变换（`RandomResizedCrop`、`RandomHorizontalFlip`）做数据增强，验证集不随机，保证评估可比。
- **shuffle 和随机变换是两回事**：shuffle 由 DataLoader 决定取样**顺序**；随机变换由 transform 决定**同一张图**每次取出的样子。（实测：`train_ds[0]` 两次不相等，`val_ds[0]` 相等。）
- Normalize 用 ImageNet 的均值和标准差，因为预训练模型就是按这种分布训练的。
- 画图前要反归一化，并用 `permute(1,2,0)` 把 CHW 转成 HWC。

## 4. 训练/评估代码的易漏点
- 评估：`model.eval()` + `torch.no_grad()`；训练每个 epoch 开头 `model.train()` 切回来。
- `argmax(1)` 取每张图分数最高的类别作为预测。
- `zero_grad` 只要在 `backward` 之前即可。
- f-string 保留三位小数写 `{acc:.3f}`，不是 `{acc:3f}`。

## 5. ResNet18 结构
- ResNet18 **不是 Sequential**，而是自定义 `nn.Module`：各层存成属性（`conv1`、`bn1`、`layer1`~`layer4`、`avgpool`、`fc`），`forward` 里自己写数据流动。因为有残差连接，不是一条直线。
- **一行换头的原因**：`forward` 最后用的是 `self.fc`，把这个属性换成新层，之后自然用新的。
- **`in_features`**：`nn.Linear(in, out)` 创建时记下的属性，不是自动算的。`model.fc.in_features` 就是读出旧 fc 的 512。512 是 `layer4` 输出通道数（ResNet50 是 2048，因为 Bottleneck 把通道放大 4 倍）。权重形状 `[out_features, in_features]`，即 `[1000, 512]`（已验证）。
- **残差块**：`out = f(x) + x`。块只学"在输入基础上改多少"，好学；加法对梯度原样分发，梯度能沿捷径回传（后一点是我的理解，细节以论文为准）。
- **downsample**：形状对不上时，捷径用 1×1 卷积（+BN）把 x 调成和 f(x) 一样的通道数和尺寸。
- **每个 layer 有 2 个块**（ResNet18 的设计选择，ResNet34/50 是 3、4、6、3）。第一个块"换挡"（通道翻倍、尺寸减半，有 downsample），第二个块在新形状上直接加工。layer1 例外，输入输出都是 64 通道，两个块都没有 downsample。（已验证：layer1 `[0]`/`[1]` 都是 False，layer2/3/4 `[0]` 是 True、`[1]` 是 False。）
- **"18"的由来**：1 个 conv1 + 4×2×2 = 16 个卷积 + 1 个 fc = 18（只数带权重的卷积和全连接层）。

## 6. 实验结果（单次运行，固定种子 0）
| 做法 | 验证准确率（最终） | 可训练参数 | 耗时/epoch |
|---|---|---|---|
| 从零训练（15 epoch） | 0.614（后5个约 0.68，波动 0.55~0.76） | 约 1118 万* | 约 0.9s |
| 特征提取（10 epoch） | 0.954 | 1026 | 约 0.6s |
| 全量微调 lr=1e-4 | 0.935 | 11177538 | 约 0.9~1.0s |
| 全量微调 lr=1e-2 | 0.503 | 11177538 | 约 0.9s |

*按全量估算，未用代码核对。

**结论句：** 在只有 244 张训练图时，预训练把验证准确率从约 0.6~0.7 提到约 0.94~0.95，提升约 25~34 个百分点，远超噪声范围。

## 7. 已验证 vs 推测

**已验证：**
- 预训练带来大幅提升。
- 特征提取每个 epoch 比全量快约三分之一。
- lr=1e-2 时全量微调完全失效（0.503，约等于瞎蒙）。
- 特征提取与全量微调（1e-4）最终相差 1.9 个百分点，在噪声范围内（验证集 153 张，1 张约 0.65 个百分点），**不能说谁更好**。
- 两者到平台的 epoch 数相近，全量微调起步更高（第 1 个 epoch 0.915 vs 0.765）。

**推测，今天没验证：**
- lr 太大会"冲掉"预训练特征（只测到现象，没测机制）。
- 冻结后显存占用更小。
- 数据和 ImageNet 差别越大，全量微调越可能占优。
- 冻结时 downsample 里的卷积也被冻住（代码已给，还没跑）。

## 8. 冻结 vs 不冻结（一句话版）
- 冻结：训练参数极少、每个 epoch 更快，但骨干不能适应新数据；
- 不冻结：骨干能适应新数据，每个 epoch 更慢，学习率设大了会毁掉预训练特征。

在蚂蚁蜜蜂这个小数据集上，两者准确率没有可靠差距。

## 9. 口述复盘答案
- **为什么冻结后优化器只传 `model.fc.parameters()`？** 只有 fc 可训练。传全部参数结果上没影响（冻结参数没有梯度，`step()` 会跳过，这点凭对 PyTorch 的了解，未看源码），只是多遍历一遍。更大的风险在反方向：没冻结却只传 fc，骨干白算梯度、不更新。
- **微调为什么用更小的学习率？** 预训练参数已经是不错的起点，只需精准调整，学习率太大会毁掉已学到的特征（lr=1e-2 → 0.503 是证据）。

## 10. 踩坑记录
- `requires_grad` 管"算不算梯度"，优化器参数列表管"更新谁"，两个要对得上。
- 今天有一次异常运行（0.503 起步），重跑后确认是学习率设置的问题。当时我给的几个解释（BN 统计量等）不严谨，**不要记进结论**。
- 单次结果有波动，比较时看大差距，不挑最高值当基线。
- BatchNorm 细节：特征提取时整个模型在 `train()` 模式，被冻结的 BN 统计量仍会更新。今天没处理，第 3 周微调分割模型时会遇到。

## 11. 完成情况
- [x] A 输入、B 动手（任务 1~4 + lr=1e-2 对比）
- [x] C：对比表、结论句、冻结 vs 不冻结、GitHub 已推送
- [x] D：默写、两个口述、训练循环默写

## 12. 小尾巴（不影响收工，有空补）
- [ ] 用代码确认从零训练的可训练参数量
- [ ] 验证冻结后 `layer2[0].downsample[0].weight.requires_grad` 是否为 False
- [ ] 核对 `print(m18.layer2)` 里 stride 和通道数（我凭记忆写的 56→28 等具体尺寸未验证）
- [ ] 选做：特征提取用 lr=1e-2 再跑一次；用自己拍的照片复用 `ImageFolder`
- [ ] 选做：用 resnet50 在蚂蚁蜜蜂上对比 resnet18

## 13. 明天汇报
1. 三种做法的验证准确率和可训练参数量（见第 6 节表）
2. lr=1e-2 和 1e-4 的差别：0.503 vs 0.935
3. 默写时卡在哪一步：
   - 有 tab 补全能默写并跑通，但 import 和归属记不清（靠"按包分组"规律已解决，四个测试全对）
   - `ImageFolder` 记成 `DatasetFolder`（实为父类和子类）
   - 没加 `manual_seed`（不影响跑通，只影响可复现）
   - 训练循环基本无误，只有 f-string 格式 `.3f` 的小笔误

## 14. 明天预告（Day 4）
AMP 混合精度 + checkpoint：给今天的训练加 `torch.autocast` 和 `GradScaler`，对比速度和显存，学会保存、加载模型。今天已把训练代码整理成函数，直接复用。显存对比正好可以顺便验证"冻结后显存更小"这个推测。

---

今天辛苦了，Day 3 到此收工。明天开始前把这份笔记发给新对话，或直接告诉我从 Day 4 开始。
