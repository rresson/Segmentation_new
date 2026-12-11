# Segmentation_V2_LR-ASPP_V1.2.3

在 LR-ASPP V1.2 上增加一条由高层语义控制浅层细节的门控。V2 backbone 只运行一次。原高层残差细化、原高层通道门控和 V1.2 高层辅助监督继续使用。

## 默认结构

以 256×256 输入为例，浅路取 V2 stem 的步幅 4 特征 `L`（24×64×64）。高路将步幅 8 的 `fusion3` 做 2×2 均值池化，得到步幅 16 的 `H`（64×16×16）。

1. 在 H 上应用 64→24 的无偏置 1×1 卷积和两倍 sigmoid，得到 24×16×16 的门值。按 L 的实际高宽做双线性插值，得到浅层门控 A。这使每个位置的每个浅层通道都能接收来自 H 的权重。卷积零初始化，初始 A 恒为 1。
2. 对 `L × A` 做 24→150 的 1×1 分类。原 LR-ASPP 高路继续计算语义特征 S 和通道门控 G₀，高层分类器在步幅 16 直接计算 `Cₕ(S × G₀)`。把高层类别分数插值到 L 的尺寸，再与浅层分数相加。两处插值均使用 `align_corners=False`，可处理奇数尺寸。
3. 辅助监督直接复用上述步幅 16 的高层类别分数。训练默认优化 `CE(Y, target) + 0.1 × CE(high, target)`，两项均忽略标签 255。验证以主输出 Y 计算 mIoU。

```mermaid
flowchart TD
    F["fusion3 · 64 通道"] --> H["H · 平均池化 · 步幅 16"]
    H --> A["1×1 卷积 64→24 → 2×sigmoid → 插值至 L"]
    L["stem 浅层特征 L · 24 通道 · 步幅 4"] --> P["乘以浅层门控"]
    A --> P
    P --> CL["浅层分类器"]
    H --> S["原语义投影及残差细化 S"]
    H --> G["原 LR-ASPP 通道门控 G₀"]
    S --> M["S × G₀"]
    G --> M
    M --> CH["高层分类器"]
    CH --> AUX["训练辅助损失"]
    CH --> U["双线性插值至 L"]
    CL --> Y["两路类别分数相加"]
    U --> Y
```

H 产生门值并调制局部特征的机制参考 TopFormer 的语义注入。这里使用图示的 `2 × sigmoid` 和 LR-ASPP 两路类别分数融合。可选的 Bilateral 空间注意力从原始 L 的降维特征中提取通道最大值与均值，经 3×3 卷积、BN 和两倍 sigmoid 得到一张空间权重图，再与高层门控共同调节浅路。该局部分支也以恒等映射初始化。[TopFormer 官方实现](https://github.com/hustvl/TopFormer/blob/main/mmseg/models/backbones/topformer.py) · [Bilateral Attention Decoder](https://doi.org/10.1016/j.neunet.2021.01.021)

## 训练与对照

在本目录运行 `python -u main.py` 进入菜单。选项 1 联合预训练再训练新 head；选项 2 载入已有 backbone 单独训练 head；选项 3 载入完整模型并选择训练层。若使用 V1.2 的完整 checkpoint，示例如下，替换为原实验的真实路径：

```bash
python -u main.py --choice 3 \
  --checkpoint /实际路径/V1.2/best_miou.pth \
  --data-root /实际路径/ADEChallengeData2016 \
  --trainable-prefixes decode_head.low_classifier decode_head.semantic_gate \
  --lr 1e-4 --min-lr 1e-5 --epochs 20 --aux-loss-weight 0.1 --seed 42
```

V1.2 的浅路分类器输入为 64 通道的 fusion1，本版使用 24 通道 stem。迁移时加载可兼容的 backbone、高层分支及类别偏置，并将新浅路分类权重置零。首次更新前的高层类别分数可与 V1.2 对照；主预测已换浅路，需单独测量初始验证 mIoU。迁移后请训练浅路分类器，使其利用新的细节特征。当浅路分类权重初始为零时，高层引导门的梯度从浅路分类器发生更新后开始传入。

V1.2.3 本版断点可用 `--resume` 恢复原训练状态；跨版本微调用选项 3。新实验默认输出根为 `runs/ade20k_lr_aspp_v1_2_3`。选项 2 对标准 `runN/阶段/权重` 沿用原 pipeline 的 run 归属规则。

| 实验 | 门控参数开关 | 测试目标 |
|---|---|---|
| A | `--no-semantic-gate --no-local-attention` | 24 通道浅路基线 |
| B | `--semantic-gate --no-local-attention` | 仅由 H 生成浅路门控，复现题图公式 |
| C | `--no-semantic-gate --local-attention` | 仅由浅层 L 生成局部空间门控 |
| D | `--semantic-gate --local-attention` | 比较两种门控共同作用 |

比较四组时使用同一源 checkpoint、数据划分、学习率与训练预算，可统一选择 `--trainable-prefixes decode_head`。独立统计模型可运行 `python profile_model.py --size 256`，支持表中相同的开关。运行测试可使用 `python -m pytest -q tests`。

## 参数量与计算量

下表使用 256×256 的单张 RGB 图像和 ADE20K 的 150 类输出，按项目统计器计入卷积、线性层和注意力矩阵乘法。插值、池化、归一化及逐元素门控的实际耗时需在目标硬件上测量。

| 模型 | 分割头参数 | 整网参数 | 整网 MACs / 图 |
|---|---:|---:|---:|
| V1.2，fusion1 浅路 | 249,924 | 1,007,784 | 472,576,512 |
| A · stem 浅路 | 243,924 | 1,001,784 | 458,138,112 |
| B · 高层语义门控（默认） | 245,460 | 1,003,320 | 458,531,328 |
| C · 浅层空间门控 | 244,100 | 1,001,960 | 458,801,664 |
| D · 两种门控 | 245,636 | 1,003,496 | 459,194,880 |

B 相对 A 增加 1,536 个参数，即 64×24 的门控卷积权重。D 相对 B 再增加 176 个参数。若只训练浅路相关层，D 的训练前缀需包含 `decode_head.low_classifier`、`decode_head.semantic_gate` 和 `decode_head.low_attention`。
