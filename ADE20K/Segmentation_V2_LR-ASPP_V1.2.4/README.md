# Segmentation_V2_LR-ASPP_V1.2.4

V1.2.4 将 V2 分割头的局部残差细化思路与 LR-ASPP V1.2.1 的双路分类结合。三张融合特征共同生成浅路残差，高层语义分支只读取 `fusion3`。默认使用 ADE20K 的 150 类输出和 V1.2 的高层辅助监督。

## 结构

下图给出默认结构，尺寸按单张 256×256 RGB 输入标注，省略 batch 维度。

```mermaid
flowchart TD
    F1["Fusion1 · 64×32×32"] --> C["Concat · 192×32×32"]
    F2["Fusion2 · 64×32×32"] --> C
    F3["Fusion3 · 64×32×32"] --> C
    C --> R["1×1 Conv · 192→16 · BN · ReLU6"]
    R --> DW["3×3 DWConv · 16 组 · BN · ReLU6"]
    DW --> P["1×1 Conv · 16→64 · BN"]
    P --> ADD["残差相加"]
    F1 --> ADD
    ADD --> SA["空间注意力 · 64×32×32"]
    SA --> L["浅层分类器 · 150×32×32"]
    F3 --> POOL["2×2 平均池化 · 64×16×16"]
    POOL --> S["LR-ASPP 投影与残差细化"]
    POOL --> G["上下文池化与通道门控"]
    S --> M["逐元素相乘"]
    G --> M
    M --> H["高层分类器 · 150×16×16"]
    H --> U["双线性上采样 · 150×32×32"]
    L --> Y["两路 logits 相加 · 150×32×32"]
    U --> Y
    H -.-> AUX["训练时高层 CE × 0.1"]
    Y -.-> MAIN["训练时主 CE"]
```

V2 backbone 单次前向提供三张同分辨率特征。浅路按 `fusion1, fusion2, fusion3` 的顺序直接拼接，使用 V2 的 ConvBN 与 ReLU6 细化。末层 BN 的缩放和偏置初始化为 0，使新分支初始输出为 0。将残差加到 `fusion1` 后，按通道计算均值和最大值，拼接后用 3×3 卷积与两倍 sigmoid 生成空间权重，再对加权特征分类。

高路沿用 168→552→168 残差细化与通道门控，在步幅 16 上分类一次。主路将高层分数插值到浅路实际尺寸后相加，可处理奇数长宽。训练时主输出和高层输出分别插值到标签尺寸，忽略标签 255。损失为 `CE(main, target) + 0.1 × CE(high, target)`。可用 `--aux-loss-weight 0` 关闭辅助项。验证和早停使用主预测 mIoU。

## 运行与权重迁移

在本目录执行 `python -u main.py`。默认输出根目录为 `runs/ade20k_lr_aspp_v1_2_4`。

| 选项 | 用途 |
| --- | --- |
| 1 | 联合预训练后，加载最佳 backbone 并冻结它，训练新 head |
| 2 | 从指定的 V2 backbone 权重训练新 head |
| 3 | 加载完整模型，按选择的层微调，在新 run 中创建优化器和学习率计划 |

从 V1.2.1 开始实验时，请使用包含配置、backbone 和 head 的完整 `best_miou.pth` 或 `last.pth`。下面的路径和学习率是示例，请按实际数据位置和实验设置调整。

```bash
python -u main.py --choice 3 \
  --checkpoint ../Segmentation_V2_LR-ASPP_V1.2.1/runs/ade20k_lr_aspp_v1_2_1/run1/custom/best_miou.pth \
  --data-root ../Segmentation_V2_LR-ASPP_V1.2.1/ADEChallengeData2016 \
  --trainable-prefixes decode_head \
  --lr 1e-5 --min-lr 1e-6 --aux-loss-weight 0.1
```

- 选项 3 支持同结构设置的 V1.2.1 完整权重，包括加入辅助监督前保存的版本。新分支初值为零，迁移时保留原空间注意力与分类器。首次更新前可在同一验证集上复核主预测。
- 训练整个 head 填 `decode_head`，仅训练新增分支填 `decode_head.detail_fusion`，微调整网填 `backbone decode_head`。请让新增分支参与优化，才能学到三路融合。非交互调用选项 3 时省略训练层会沿用仅训练 backbone 的默认设置，此时零初始化的残差会一直为零。
- 选项 3 也兼容原始 LR-ASPP 和 V1.2 的同宽度完整权重。迁移时合并两路分类偏置并将浅路空间注意力初始化为恒等映射。V1.2.4 的高层分类器自身没有独立偏置。
- `--resume` 用于 V1.2.4 自身的完整训练断点，恢复模型、优化器、调度器、早停计数和辅助损失系数。跨版本微调使用选项 3。

## 参数量与计算量

单张 256×256 输入，默认 V2 backbone 为 757,860 个参数。统计范围包括卷积、线性层和注意力矩阵乘法，插值、池化、归一化、逐元素运算和反向传播另计。

| 模型 | 分割头参数 | 整网参数 | 分割头 MACs | 整网 MACs |
| --- | ---: | ---: | ---: | ---: |
| V1.2.1 | 249,792 | 1,007,652 | 67,815,936 | 453,241,344 |
| V1.2.4 默认 | 254,224 | 1,012,084 | 72,157,696 | 457,583,104 |
| V1.2.4 高层扩展宽度 536 | 248,640 | 1,006,500 | 70,744,576 | 456,169,984 |

新增分支包含 4,240 个卷积权重和 192 个 BN 参数，每图增加 4,341,760 MACs。默认高层扩展宽度为 552，方便迁移已有 V1.2.1 权重。若需把分割头控制在 250,000 参数以内，选项 1 或 2 可加 `--head-refine-channels 536`。选项 3 加载完整模型时需要匹配原来的扩展宽度。

```bash
python profile_model.py --size 256
python profile_model.py --size 256 --head-refine-channels 536
python -m pytest -q tests
```

沿用 V1.2.1 的对照开关。`--detail-source fusion3` 只切换残差直连来源，拼接始终使用全部三张特征。`--no-spatial-attention` 可关闭浅路注意力。`--no-high-classifier-first` 将主路的高层分类器移至上采样后，开启高层辅助监督时另用同一分类器计算步幅 16 分数。
