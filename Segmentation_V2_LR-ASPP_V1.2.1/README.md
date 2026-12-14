# LR-ASPP V1.2.1：恢复辅助监督与语义引导注意力

保留 V1.2.1 的 fusion1 浅路、fusion3 高路、168→552→168 残差细化、原 LR-ASPP 高层通道门控及分类器前移。增加高层辅助 CE 和零初始化的 64→64 语义引导卷积。新 head 标识为 `lr_aspp_v1_2_1_guided`，默认输出根目录为 `runs/ade20k_lr_aspp_v1_2_1_guided`。

## 原实验结果应如何解释

按仓库代码，V1.2 与旧 V1.2.1 并非只差空间注意力：

| 项目 | V1.2 | 旧 V1.2.1 |
| --- | --- | --- |
| 浅路输入 | fusion1，64 通道，stride 8 | 同左；不是 24 通道 stem |
| 高路辅助损失 | 默认 0.1 × 高路 CE | 无 |
| 浅路空间注意力 | 无 | 通道均值/最大值 → 3×3 卷积 → 2×sigmoid |
| 高路分类位置 | 上采样后 | 上采样前 |
| 分类偏置 | 两组独立偏置 | 合并到浅路 |

因此，V1.2 约 +0.4 个 mIoU 百分点、旧 V1.2.1 仍约 29.5，不能单独证明空间注意力无效。取消辅助监督可能抵消其收益，需要消融验证。分类器前移与偏置合并在数学上保持主输出等价，主要降低计算量，不增加表达能力。

旧空间门控只有 18 个权重，输出一张所有通道共用的空间图，缺少高层语义输入。fusion1 本身已经经过空间细化和上下文融合，新增门控可能与已有处理重复。stride-8 的局部重加权也不能恢复已丢失的细边界或小物体。

这些是结构上的解释，不是已验证的误差归因。仓库未提供本次实验的日志、每类 IoU 或实际训练配置，不能将 29.5 视为 backbone 的确定上限。若沿用旧 README 的 1e-6 微调学习率，还应检查新门控梯度和权重变化，避免其长期接近恒等映射。

## 改进结构

设 L=fusion1，H=AvgPool2d(fusion3)。256×256 输入下，L 为 64×32×32，H 为 64×16×16：

```python
s = spatial_attention(concat(mean_channel(L), max_channel(L)))  # 1×32×32
g = interpolate(semantic_guidance(H), size=L.shape[-2:])       # 64×32×32
L_guided = L * (2 * sigmoid(s + g))
Y = low_classifier(L_guided) + interpolate(high_logits)
loss = CE(Y, target) + aux_loss_weight * CE(high_logits, target)
```

上面是结构伪代码。`semantic_guidance` 为无偏置 1×1 卷积，使每个浅路通道和位置接收高层信息。两路先加 logits 再 sigmoid，门值保持在 (0, 2)。新卷积全零初始化：保留旧 V1.2.1 已训练的空间门控，迁移时主输出保持一致，新卷积第一次反向传播即可获得梯度。

高路继续使用原通道门控。默认分类器前移时，主输出和辅助损失共享同一次高路分类。推理只返回主预测。恢复高层独立类别偏置供辅助监督使用，增加 150 个参数；损失沿用 V1.2 的 logits 上采样及 ignore_index=255。

仓库已有 V1.2.3 也探索高层引导，但它默认改用 24 通道 stride-4 stem 并重新初始化浅路分类权重。本改进保留旧 64 通道浅路及分类器，便于从 V1.2.1 连续对照。

## 参数与计算量

256×256 单张输入、150 类、默认 backbone、head_width=168、head_refine_channels=552。统计卷积、线性层及注意力矩阵乘法；不计池化、插值、激活、逐元素操作和损失，MACs 不代表设备延迟。

| 模型 | Head 参数 | 整网参数 | Head MACs | 整网 MACs |
| --- | ---: | ---: | ---: | ---: |
| V1.2 | 249,924 | 1,007,784 | 87,151,104 | 472,576,512 |
| 旧 V1.2.1 | 249,792 | 1,007,652 | 67,815,936 | 453,241,344 |
| 本改进，关闭语义引导 | 249,942 | 1,007,802 | 67,815,936 | 453,241,344 |
| 本改进，默认 | 254,038 | 1,011,898 | 68,864,512 | 454,289,920 |

默认相对旧 V1.2.1 增加 4,246 个参数：4,096 个引导卷积权重 + 150 个高路偏置，约整网 0.42%、head 1.70%。新增计数 MACs 为 1,048,576（约整网 0.23%）。head 保护上限由 250,000 调整到 255,000，保持原残差宽度以兼容 checkpoint。

## 权重迁移与训练

在本目录运行。选项 3 读取原始 LR-ASPP、V1.2 或旧 V1.2.1 的完整 checkpoint：

```bash
python -u main.py --choice 3 \
  --checkpoint /实际路径/V1.2.1/best_miou.pth \
  --data-root /实际路径/ADEChallengeData2016 \
  --trainable-prefixes decode_head backbone.fusion3 \
  --lr 1e-5 --min-lr 1e-6 --epochs 30 \
  --early-stopping-patience 0 --aux-loss-weight 0.1 --seed 42
```

学习率是起始实验值，并非已验证最优值。正式消融各组使用相同设置。固定 backbone 时只传 `--trainable-prefixes decode_head`。示例固定训练预算，避免提前停止轮数不同。pipeline 默认使用全量数据；单阶段 `--mode` 入口默认限制样本数，全量训练需显式传 `--max-train-samples 0 --max-val-samples 0`。

- 原始 LR-ASPP/V1.2：保留两路原分类偏置，新空间门控和语义引导置零。默认 fusion1 接线下，主输出保持数值一致；V1.2 的辅助输出也保留。
- 旧 V1.2.1：保留合并后的浅路偏置及训练过的空间注意力，新高路偏置和语义引导置零。主输出保持数值一致。旧 checkpoint 已丢失两组偏置原先的分解，无法恢复原 V1.2 的辅助输出。
- 仅初始化已知新增参数，其余权重严格检查，缺失旧层或尺寸不符报错。自定义宽度及旧 V1.2.1 的 detail_source、spatial_attention、high_classifier_first 须与源模型一致。
- 跨版本使用选项 3，重建优化器。`--resume` 仅用于同一 guided 版本的完整断点，并校验辅助损失及门控配置。
- 选项 1 联合预训练后再训练新 head；选项 2 只迁移 backbone 并训练新 head。已有完整模型的连续对照使用选项 3。

## 最小消融

四组从**同一个 V1.2 完整 checkpoint**启动，固定数据、种子、训练层、学习率、训练轮数和验证方式。公共起点保证初始主输出一致，避免旧 V1.2.1 已训练的空间门控造成起点差异。

| 组 | 附加参数 | 目的 |
| --- | --- | --- |
| A | `--no-spatial-attention --no-semantic-guidance --aux-loss-weight 0.1` | V1.2 目标，使用等价的分类器前移 |
| B | `--spatial-attention --no-semantic-guidance --aux-loss-weight 0` | 旧 V1.2.1 的注意力及训练目标 |
| C | `--spatial-attention --no-semantic-guidance --aux-loss-weight 0.1` | 恢复辅助监督 |
| D | `--spatial-attention --semantic-guidance --aux-loss-weight 0.1` | 增加语义引导（默认） |

A/C 衡量相同辅助监督下空间门控的贡献；B/C 衡量辅助监督；C/D 衡量语义引导。B 保留两组独立偏置，不能逐参数复刻旧 V1.2.1，历史基线复现仍用原版本。优先比较 C/D；若 D 无稳定提升，可退回 C。

记录初始、best、final mIoU，以及多个种子的均值与波动；检查小物体和相似类别 IoU，避免仅比较一次 best 值。本改进尚无新增 ADE20K 精度结果。

```bash
python profile_model.py --size 256
python profile_model.py --size 256 --no-semantic-guidance
python -m pytest -q tests
```
