# Segmentation_V2_LR-ASPP_V1.2.5

V1.2.5 用两组逐通道权重融合 V2 backbone 的三个输出，再通过浅层空间注意力和低层分类器生成细节分数。高层 LR-ASPP 分支单独读取原始 Fusion3。默认面向 ADE20K 的 150 个类别。

## 模型结构

对 256×256 输入，Fusion1、Fusion2、Fusion3 的形状均为 `[B, 64, 32, 32]`。默认浅层特征按下式计算。

```text
L = Fusion1 + α ⊙ Fusion2 + β ⊙ Fusion3
```

α、β 各有 64 个独立的可学习参数，形状为 `[1, 64, 1, 1]`，每个通道的权重在样本与空间位置间共享。两组参数直接参与乘加，可以取正值或负值。零初始化使第一次前向计算时的 L 等于 Fusion1。主预测交叉熵可从第一次反向传播开始更新两组参数。

```mermaid
flowchart TD
    F1["Fusion1 · 64×32×32"] --> SUM["逐通道残差相加"]
    F2["Fusion2 · 64×32×32"] --> A["α · 64 个权重"]
    F3["Fusion3 · 64×32×32"] --> B["β · 64 个权重"]
    A --> SUM
    B --> SUM
    SUM --> SA["空间注意力"]
    SA --> LC["浅层分类器 · 150×32×32"]
    F3 --> POOL["平均池化 · 64×16×16"]
    POOL --> P["投影与残差细化"]
    POOL --> G["LR-ASPP 通道门控"]
    P --> MUL["逐元素相乘"]
    G --> MUL
    MUL --> HC["高层分类器 · 150×16×16"]
    HC --> UP["双线性插值 · 150×32×32"]
    UP --> Y["两路 logits 相加"]
    LC --> Y
    HC -.-> AUX["训练时高层 CE × 0.1"]
    Y -.-> MAIN["训练时主 CE"]
```

浅层空间注意力对 L 沿通道分别求均值和最大值，经 3×3 卷积和两倍 sigmoid 生成逐位置权重。高层沿用 168→552→168 残差细化和通道门控，在步幅 16 分类，再将分数插值到 L 的实际高宽。最后两路类别分数逐元素相加。

训练损失为 `CE(main, target) + 0.1 × CE(high, target)`。两个输出分别插值到标签大小，忽略标签 255。高层辅助 CE 复用高层分类分数，可用 `--aux-loss-weight 0` 关闭。验证、早停与最佳 mIoU 选择依据主预测。

## 训练与迁移

在本目录运行 `python -u main.py`。新实验默认写入 `runs/ade20k_lr_aspp_v1_2_5`。

| 选项 | 用途 |
| --- | --- |
| 1 | 联合预训练，再冻结最佳 backbone 训练新 head |
| 2 | 加载已有 V2 backbone，冻结它并训练新 head |
| 3 | 从完整模型初始化新实验，手动选择参与微调的层 |

以下示例用 V1.2.1 的完整 checkpoint 只训练新增的 128 个权重。请将路径替换为实际的 checkpoint 和数据目录，学习率为示例设置。

```bash
python -u main.py --choice 3 \
  --checkpoint ../Segmentation_V2_LR-ASPP_V1.2.1/runs/ade20k_lr_aspp_v1_2_1/run1/custom/best_miou.pth \
  --data-root ../Segmentation_V2_LR-ASPP_V1.2.1/ADEChallengeData2016 \
  --trainable-prefixes decode_head.detail_fusion \
  --lr 1e-3 --min-lr 1e-5 --epochs 20
```

在选项 3 的交互菜单中，输入 `decode_head.detail_fusion` 训练 α 和 β，输入 `decode_head` 微调整个分割头，输入 `backbone decode_head` 微调整网。非交互调用选项 3 时请显式给出训练层。省略时默认只训练 backbone，零初始化的 α、β 会被冻结。

| 权重来源 | 加载行为 |
| --- | --- |
| V1.2.1 | 选项 3 严格加载原有权重，将 α、β 置零。相同结构设置下可复现迁移前的主输出和高层输出。 |
| V1.2.4 | 选项 3 迁移共有层，舍弃原来的卷积融合支路，将 α、β 置零。原支路学习的特征无法等价折算，需重新验证初始 mIoU。 |
| 原始 LR-ASPP、V1.2 | 选项 3 合并两路分类偏置，将浅层空间注意力初始化为恒等映射，将 α、β 置零。 |
| V1.2.5 | 选项 3 读取已学习的 α、β 并重新建立优化器。使用 `--resume` 可从同版完整训练断点继续原实验。 |

跨版本微调请用保留配置的完整 `best_miou.pth` 或 `last.pth`。通道宽度、backbone 和原有分支设置需与源模型匹配。例如，从 V1.2.4 精简配置迁移时加 `--head-refine-channels 536`。

## 参数量与计算量

统计条件为单张 256×256 RGB 输入、默认 V2 backbone 和 150 类输出。项目统计器计入卷积、线性层与注意力矩阵乘法。

| 模型 | 分割头参数 | 整网参数 | 分割头 MACs | 整网 MACs |
| --- | ---: | ---: | ---: | ---: |
| V1.2.1 | 249,792 | 1,007,652 | 67,815,936 | 453,241,344 |
| V1.2.4 | 254,224 | 1,012,084 | 72,157,696 | 457,583,104 |
| V1.2.5 | 249,920 | 1,007,780 | 67,815,936 | 453,241,344 |

V1.2.5 的分割头参数预算包含 α 和 β。逐通道残差融合另需每图 131,072 次标量乘法和 131,072 次标量加法，属于统计器排除的逐元素运算。

```bash
python profile_model.py --size 256
python -m pytest -q tests
```

消融实验可用 `--no-spatial-attention` 关闭浅层空间注意力，或用 `--no-high-classifier-first` 对比上采样后分类。`--detail-source fusion3` 将直连项切换为 Fusion3，默认的 `fusion1` 对应上图。
