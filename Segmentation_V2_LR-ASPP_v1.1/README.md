# V2 SeaFormer + LR-ASPP v1.1

本目录用 V2 SeaFormer 和双路 LR-ASPP 对 ADE20K 的 150 个类别进行分割。v1.1 将现有 stem 的 stride-4 特征送入细节分类器，将高层分类器放在 stride 16 上执行。以 256×256 图像为例，分割头输出 150×64×64 的 logits，默认有 **243,924 个可训练参数**。

![LR-ASPP v1.1 的细节跳连、语义残差分支和门控](docs/lr_aspp_architecture.png)

[可缩放的 SVG 结构图](docs/lr_aspp_architecture.svg)

## 运行 pipeline

在 `Segmentation_V2_LR-ASPP_v1.1` 目录运行 `python -u main.py` 或 `python pipeline.py`，按提示选择训练模式。训练入口会在当前 Python 环境中检查依赖并安装缺少的包。使用其他目录中的 ADE20K 时，通过 `--data-root` 指定实际路径。数据根目录下需要有 `images/training`、`images/validation`、`annotations/training` 和 `annotations/validation`。

| 菜单 | 训练内容 | 权重来源 |
| --- | --- | --- |
| 1 | 先联合训练 backbone 和 head，然后冻结 backbone 训练新 head | 第二阶段使用第一阶段按验证 mIoU 选出的最佳 backbone |
| 2 | 冻结 backbone，训练新 head | 手动指定匹配的 V2 backbone 导出文件或包含该 backbone 的完整模型 |
| 3 | 加载已有模型，微调指定的模块或参数 | 完整 LR-ASPP checkpoint，或带有可核对的配套完整模型的 backbone 导出文件 |

例如，将下面两个绝对路径替换为实际位置，即可加载已有 V2 backbone 并训练 v1.1 的 head。

```bash
python -u main.py --choice 2 \
  --data-root /实际路径/ADEChallengeData2016 \
  --checkpoint /实际路径/backbone_best_val_miou.pth
```

选项 3 的交互菜单支持用空格或逗号分隔层名，输入 `?` 可列出模型参数名。输入 `decode_head backbone.fusion3` 可训练分割头和最后一个融合模块，输入 `backbone decode_head` 可微调整个模型。非交互运行可用 `--trainable-prefixes` 显式选择层。旧命令直接传 `--choice 3` 且省略训练层时，默认选择 `backbone`。结果目录中的 `trainable_parameters.txt` 记录实际参与优化的参数。已有命令仍可传入 `--head-branches 2`。

pipeline 默认使用全量训练与验证集，每阶段最多 100 轮，验证 mIoU 连续 10 轮未创新高即早停。默认种子为 42，余弦学习率从 `1e-3` 下降到 `1e-6`。选项 3 启动新训练阶段，会重新建立优化器、余弦调度器和指标记录。用 `--lr`、`--min-lr` 和 `--epochs` 可指定该阶段的学习率与轮数。

默认输出根为本项目目录下的 `runs/ade20k_lr_aspp`。选项 2 若读取已有 `runN/阶段/` 中的权重，会在该 `runN` 下分配新的 `headN` 目录。每个训练阶段在 `config.json` 记录实际配置，在 `samples.json` 记录训练与验证图片名单。比较两个版本时，两边应使用同一份数据、验证尺寸、训练范围、学习率和预算。

## 从旧版本迁移

- **V2 backbone 导出文件**可用于选项 2。v1.1 复用已有 stem 的中间输出和末级融合特征，backbone 的参数名、形状及权重格式与旧 LR-ASPP 一致。
- **旧 LR-ASPP 完整模型**可用于选项 3。模型结构设置匹配时，迁移 backbone 和高层语义分支的同形权重。旧细节分类器接收 64 个通道，v1.1 接收 24 个。新建的 `decode_head.low_classifier` 会重新初始化 weight 和 bias。请将 `decode_head` 或 `decode_head.low_classifier` 纳入训练范围。旧分割头的历史指标需按 v1.1 的新输出重新验证。
- **v1.1 完整训练 checkpoint**支持用 `--resume` 恢复同一实验的训练状态。恢复时使用原数据、训练范围和优化配置。旧 LR-ASPP 完整模型的迁移入口为选项 3。

例如，从相邻旧目录的完整模型初始化，训练新版 head 和最后一级融合模块可以使用以下命令。

```bash
python -u main.py --choice 3 \
  --data-root /实际路径/ADEChallengeData2016 \
  --checkpoint ../Segmentation_LR-ASPP/runs/ade20k_lr_aspp/run6/pretrain/best_miou.pth \
  --trainable-prefixes decode_head backbone.fusion3
```

若源模型使用非默认的投影宽度或残差扩展宽度，请通过 `--head-width` 和 `--head-refine-channels` 指定与源模型匹配的值。以下命令恢复一次 v1.1 的 head 训练。

```bash
python -u main.py --mode head --head-branches 2 \
  --data-root /实际路径/ADEChallengeData2016 \
  --resume /实际路径/run1/head1/last.pth
```

## 特征路径

LR-ASPP 的池化门控和低层跳连参考 *Searching for MobileNetV3* 图 10。stride-4 细节分支和 stride-16 残差块是本项目对 V2 backbone 的适配。下面的尺寸均按单张 256×256 图像给出，顺序为通道×高×宽。[论文与图 10](https://openaccess.thecvf.com/content_ICCV_2019/html/Howard_Searching_for_MobileNetV3_ICCV_2019_paper.html)

| 路径 | 运算与输出 |
| --- | --- |
| 细节跳连 | 取 stem 第 3 号 block 已计算的 24×64×64 特征，用 1×1 卷积得到 150×64×64 细节分数 |
| 高层输入 | 最后一级融合输出 `f3` 为 64×32×32，经 2×2、步长 2 的平均池化得到 64×16×16 |
| 语义细化 | 1×1 卷积、BN 和 ReLU 投影到 168 通道得到 z。残差路径依次执行 1×1 扩展至 552 通道、3×3 逐通道卷积和 1×1 压回 168 通道，每步含 BN，前两步含 ReLU，输出 ReLU(z + R(z)) |
| 上下文门控 | 对同一高层输入做平均池化，核按轴取特征尺寸和 49 的较小值，步长为 (16, 20)。经 1×1 卷积和 Sigmoid 得到门控，插值至高层尺寸，再与语义特征逐元素相乘 |
| 分类与融合 | 在 16×16 上用 1×1 卷积将门控后的 168 通道语义特征投影为 150 类分数，双线性上采样至细节分支的实际尺寸，与细节分数相加 |
| 输出 | 两路相加得到 stride-4 原始 logits。训练和验证引擎再将 logits 插值至各自标签的尺寸 |

## 参数量与计算量

默认使用 original attention、learnable squeeze、投影宽度 168 和残差扩展宽度 552。下表按单张 256×256 RGB 图像统计。

| 部分 | 参数量 | MACs / 图 |
| --- | ---: | ---: |
| V2 backbone | 757,860 | 385,425,408 |
| LR-ASPP v1.1 head | 243,924 | 72,712,704 |
| 全模型 | 1,001,784 | 458,138,112 |

相较旧版默认 head，细节分类器少 `(64 − 24) × 150 = 6,000` 个权重。低层在更密的网格上分类，高层在 16×16 上分类，两项改动合计每图节省 14,438,400 MACs。该口径计入卷积、线性层和 attention 矩阵乘法。插值、BN、激活、逐元素运算及显存访存开销需要结合设备实测。更改两个宽度参数时，构建模型会检查 head 的 250,000 参数上限。

```bash
python profile_model.py --size 256
python -m pytest -q tests
```
