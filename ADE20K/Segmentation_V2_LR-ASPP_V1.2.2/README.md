# Segmentation_V2_LR-ASPP_V1.2.2

以 V1.2 为基线，在 `fusion3` 的高层语义残差细化与原通道门控之间加入三尺度池化上下文残差。浅层输入仍为 `fusion1`，输出仍为两路类别分数之和。默认同时训练 V1.2 的高层辅助交叉熵，系数为 0.1。

## 高层特征怎样融合

以 ADE20K、256×256 输入说明。V2 backbone 输出的 `fusion3` 是 64×32×32，head 的 2×2 平均池化得到高层输入 `H`，形状为 64×16×16。

| 路径 | 运算 |
| --- | --- |
| 原高层语义 `S` | 对 H 做 64→168 投影，用 168→552→168 残差块细化 |
| 新增上下文 `P` | 分别自适应平均池化 H 到 1×1、2×2、4×4。各尺度有独立的 1×1 卷积 64→128、ReLU、1×1 卷积 128→168。三路双线性插值到 H 的实际高宽后逐元素相加 |
| 原 LR-ASPP 门控 `G` | 在 H 上大窗口平均池化，1×1 卷积、Sigmoid，再插值到 H 的高宽 |
| 分类 | `Z = (S + P) × G`。主输出将 Z 上采样至步幅 8 后用原高层分类器打分，再加上 `fusion1` 的浅层分类分数。训练辅助输出在步幅 16 上复用同一高层分类器处理 Z |

```mermaid
flowchart TD
    F3["fusion3"] --> H["高层输入 H · 64 通道"]
    H --> S["原投影与残差细化 S"]
    H --> P["分别池化到 1×1、2×2、4×4"]
    P --> T["各自 64→128→168，逐路上采样并求和"]
    S --> A["语义特征相加"]
    T --> A
    H --> G["原 LR-ASPP 通道门控"]
    A --> Z["逐元素相乘"]
    G --> Z
    Z --> M["上采样后高层分类"]
    F1["fusion1 → 浅层分类"] --> O["主输出：类别分数相加"]
    M --> O
    Z --> X["训练时：共享高层分类器 → 辅助交叉熵"]
```

池化、插值后求和借鉴 PP-LiteSeg 的 SPPM。每个尺度的两层语义投影以及门控前的残差相加是本版本对 LR-ASPP 的适配。新分支最后一个卷积采用零初始化，以便从 V1.2 开始时精确复现旧预测。第一次反向传播会更新各尺度的末端投影，之后梯度也会传到前面的 64→128 投影。[PP-LiteSeg 论文](https://arxiv.org/abs/2204.02681) · [PaddleSeg 实现](https://github.com/PaddlePaddle/PaddleSeg/blob/release/2.8/paddleseg/models/pp_liteseg.py)

## 参数与计算量

以下按 150 类、256×256、batch size 1、原版注意力统计。MACs 计卷积、线性层和注意力矩阵乘法；池化、插值、逐元素运算及训练开销另计。

| 模型 | Head 参数 | 整网参数 | 整网推理 MACs |
| --- | ---: | ---: | ---: |
| 基线 V1.2，残差扩展 552 | 249,924 | 1,007,784 | 472,576,512 |
| V1.2.2 默认，残差扩展 552 | 339,012 | 1,096,872 | 473,200,128 |
| V1.2.2 紧凑配置，残差扩展 296 | 249,668 | 1,007,528 | 450,590,208 |

新增三路共 89,088 个参数。投影只在 1 + 4 + 16 = 21 个网格位置计算，默认配置每张图增加 623,616 个卷积 MACs。实际速度需在目标设备上测量。可复测两种配置：

```bash
python profile_model.py --size 256
python profile_model.py --size 256 --head-refine-channels 296
```

## 用已有权重训练

在本目录运行。下例假设原版或 V1.2 的工程目录与本目录并列，按实际位置填写完整 checkpoint 和 ADE20K 路径。

```bash
python -u main.py --choice 3 \
  --checkpoint ../Segmentation_LR-ASPP/runs/ade20k_lr_aspp/run6/pretrain/best_miou.pth \
  --data-root ../Segmentation_LR-ASPP/ADEChallengeData2016 \
  --trainable-prefixes decode_head.pyramid \
  --lr 1e-4 --min-lr 1e-5 --epochs 20 --aux-loss-weight 0.1 --seed 42
```

此命令只训练新分支的 89,088 个参数，便于检验它在固定基线上的作用。使用 V1.2 的 `best_miou.pth` 时将 `--checkpoint` 指向对应文件。默认配置可通过选项 3 迁移训练器保存的、宽度匹配的完整原版或 V1.2 checkpoint。已有 backbone、原分割头参数及 BN 缓冲区按原值加载。若希望一起微调分割头和最后一次特征融合，可将训练范围设为 `decode_head backbone.fusion3`，并按原实验选用微调学习率。

若分割头必须低于 250k，用选项 2 读取已有 backbone 再训练紧凑 head：

```bash
python -u main.py --choice 2 --head-refine-channels 296 \
  --checkpoint /实际路径/backbone_best_miou.pth \
  --data-root /实际路径/ADEChallengeData2016
```

296 配置的原高层残差张量形状与默认 V1.2 的 552 配置不同。要复用 552 的整网权重，请使用默认配置。选项 1、2、3 的交互方式沿用 V1.2；选项 3 建立新的微调实验。新实验默认输出根为 `runs/ade20k_lr_aspp_v1_2_2`。选项 2 沿用 V1.2 的目录规则，加载标准 `runN/阶段/权重` 时在权重所属的 run 下创建新的 `headN`。本版实验中断后，可按原训练配置用 `--resume` 加载本版 `last.pth`。常规前向和验证只返回主分割结果。测试命令为 `python -m pytest -q tests`。
