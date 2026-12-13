# Segmentation_V2_LR-ASPP_V1.2.1

本版沿用仓库最初的 `Segmentation_LR-ASPP`：`fusion1` 为浅路，`fusion3` 为高路。V2 backbone、ADE20K 的 150 类输出以及三种训练模式沿用原工程。改动集中在浅路空间注意力、高路分类位置，以及最终两路分类偏置的合并。训练使用原版的主预测交叉熵。

## 分割头

默认配置下，256×256 的输入产生两张 64×32×32 的特征图。浅路对通道取平均值和最大值，拼成两张空间图，经 3×3 卷积和两倍 Sigmoid 产生逐位置权重。卷积核以零初始化，因此首次运行时权重处处为 1。原版高路保留 168→552→168 残差细化和上下文门控。在 16×16 上用 1×1 卷积生成类别分数，再双线性插值到浅路的实际尺寸。

```mermaid
flowchart TD
    F1["fusion1 · 64×32×32"] --> A["通道均值/最大值 → 3×3 卷积 → 2 × sigmoid"]
    F1 --> M["逐位置相乘"]
    A --> M
    M --> L["1×1 浅路分类 · 150×32×32"]
    F3["fusion3 · 64×32×32"] --> P["2×2 平均池化 · 64×16×16"]
    P --> R["投影到 168 通道 + 残差细化"]
    P --> G["上下文通道门控"]
    R --> H["逐通道相乘"]
    G --> H
    H --> C["1×1 高路分类 · 150×16×16"]
    C --> U["双线性上采样 · 150×32×32"]
    U --> O["两路类别分数相加"]
    L --> O
```

## 参数与推理计算量

以下为 256×256、单张图、默认 V2 backbone、投影宽度 168、残差扩展宽度 552、150 类的结果。MACs 沿用本仓库 profiler 口径，统计卷积、线性层和注意力矩阵乘法。池化、插值、逐元素运算及实际设备延迟需要另行衡量。

| 模型 | Head 参数 | 整网参数 | Head MACs | 整网 MACs |
| --- | ---: | ---: | ---: | ---: |
| 原始 LR-ASPP | 249,924 | 1,007,784 | 87,151,104 | 472,576,512 |
| V1.2.1 默认 | 249,792 | 1,007,652 | 67,815,936 | 453,241,344 |

浅路注意力增加 18 个卷积权重和每图 18,432 MACs。两路分类分数相加时，两组类别偏置只以和的形式起作用；因此新版将 150 对偏置合并为 150 个，整个 head 净减少 132 个参数。高层 1×1 分类从 32×32 前移到 16×16，节省 19,353,600 MACs。这个线性分类与空间双线性插值在数学上可以交换，实际计算顺序可能引入浮点舍入误差。

## 使用原始 LR-ASPP 权重微调

在本目录执行。示例假设原模型目录与 V1.2.1 并列，数据集位于原模型目录下；请按原训练设置填写 `--data-root`。

```bash
python -u main.py --choice 3 \
  --checkpoint ../Segmentation_LR-ASPP/runs/ade20k_lr_aspp/run6/pretrain/best_miou.pth \
  --data-root ../Segmentation_LR-ASPP/ADEChallengeData2016 \
  --trainable-prefixes decode_head backbone.fusion3 \
  --lr 1e-6 --min-lr 1e-7 --epochs 30 --early-stopping-patience 10 --seed 42
```

该命令默认使用 `--detail-source fusion1`，开启空间注意力和分类器前移。选项 3 从原版完整 checkpoint 迁移同形权重，将高、低分类器的旧偏置相加，并将新增空间注意力初始化为恒等映射。在首次更新前，可用原模型相同的验证集复核 mIoU。若旧 head 使用自定义宽度，请显式传入匹配的 `--head-width` 和 `--head-refine-channels`。旧项目仅有 backbone 权重时选 2，训练一个新的 head。继续同一个 V1.2.1 实验可用 `--resume` 恢复完整训练状态。

运行 `python main.py` 可进入交互菜单。选项 1 联合预训练后冻结最佳 backbone 并训练新 head，选项 2 冻结指定 backbone 并训练 head，选项 3 加载已有模型并提示输入要训练的模块。新项目默认输出根目录是 `runs/ade20k_lr_aspp_v1_2_1`。选项 2 对标准 `runN/阶段/` 权重沿用原 pipeline 的 run 归属规则。

## 分开验证各项改动

从相同的原版 checkpoint 启动独立的选项 3 实验，保持一致的学习率曲线、种子、训练层与验证集。

| 实验 | 附加参数 | 检验目标 |
| --- | --- | --- |
| A | `--no-spatial-attention --no-high-classifier-first` | 原版接线与分类顺序，使用合并后的等价偏置 |
| B | `--no-spatial-attention` | 单独衡量分类器前移带来的计算变化 |
| C（默认） | 无 | 与 B 比较以衡量浅路空间注意力对验证 mIoU 的影响 |
| D | `--detail-source fusion3` | 与 C 比较两路都来自 fusion3 的效果 |

D 使用原分辨率的 fusion3 做浅路，池化后的 fusion3 做高路。原版权重可以迁移，但浅路输入内容发生变化，首次更新前的预测也可能变化。

```bash
python profile_model.py --size 256
python -m pytest -q tests
```
