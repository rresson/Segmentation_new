# bilateral1.2.2 · LR-ASPP 与浅层双边空间注意力

本版本从 LR-ASPP v1.1 独立构建，在步幅 4 的浅层支路上学习空间权重，用于检验细节分类器能否抑制无关纹理。默认整网 **999,168 参数**，单张 256×256 图像 **458,095,104 MACs**。

## 特征与融合

图中尺寸对应 256×256 输入和 150 个 ADE20K 类别。

```mermaid
flowchart TD
    S["stem · 24×64×64"] --> R["1×1 降维 24→6 + BN + ReLU"]
    R --> G["通道最大值与均值拼接 → 3×3 卷积 + BN → 2×sigmoid"]
    G --> M["按位置调节 24 通道浅层特征"]
    S --> M
    M --> L["浅层 1×1 分类器 · 150×64×64"]
    F["fusion3 · 64×32×32"] --> H["2×2 均值池化 · 64×16×16"]
    H --> P["投影到 168 通道 + 残差细化 168→544→168"]
    H --> CG["大窗口均值池化 + 1×1 卷积 + sigmoid"]
    P --> HG["逐通道相乘"]
    CG --> HG
    HG --> U["高层 1×1 分类器 · 150×16×16 → 双线性上采样"]
    U --> A["两路类别分数相加 · 150×64×64"]
    L --> A
```

新增空间门控有 176 个参数。门控最后一层 BN 的缩放和偏置初始化为零，因而初始乘数是 `2 × sigmoid(0) = 1`。这使浅层分类器在首次更新前能读取原始特征。高层语义支路继续使用 LR-ASPP 的池化通道门控。默认将语义细化块的扩展宽度从 552 调为 544，以满足整网 100 万参数预算。[双边空间注意力论文](https://doi.org/10.1016/j.neunet.2021.01.021) · [LR-ASPP 论文图 10](https://arxiv.org/abs/1905.02244)

| 部分 | 参数量 | MACs / 图 |
| --- | ---: | ---: |
| V2 backbone | 757,860 | 385,425,408 |
| 分割头 | 241,308 | 72,669,696 |
| 全模型 | 999,168 | 458,095,104 |

统计计入卷积、线性层和注意力矩阵乘法，每次乘加计 1 MAC。要单独检验空间注意力的效果，可以在原 LR-ASPP v1.1 目录用同样的 `--head-refine-channels 544` 作为对照。

## 训练与权重

在 JupyterLab 终端进入 `bilateral1.2.2` 文件夹，运行 `python -u main.py` 打开训练菜单。选项 1 先联合训练，再冻结导出的最佳骨干训练新 head。选项 2 从兼容 checkpoint 提取 V2 backbone 并冻结骨干。选项 3 从完整模型权重启动新的微调阶段，交互时可选择参与训练的层。训练所用 ADE20K 根目录应包含 `images/{training,validation}` 和 `annotations/{training,validation}`。

只训练默认 544 宽度的分割头时，可输入和其他版本相同的数据与骨干绝对路径。

```bash
read -er -p 'ADEChallengeData2016 绝对路径 ' DATA_ROOT
read -er -p 'V2 backbone checkpoint 绝对路径 ' CKPT
python -u main.py --choice 2 --data-root "$DATA_ROOT" --checkpoint "$CKPT" \
  --seed 42 --epochs 100 --lr 1e-3 --min-lr 1e-6 --early-stopping-patience 10
```

使用 **LR-ASPP v1.1 完整模型**初始化选项 3 时，语义投影宽度和扩展宽度必须与来源 checkpoint 相同。下面的例子对应旧版默认的 168 / 552 配置；此时整网有 **1,001,960** 个参数。要以默认的 999,168 个参数训练，使用选项 2 加载骨干，或选择宽度为 168 / 544 的 v1.1 完整模型。选项 3 会重新建立优化器和学习率调度器，`--lr` 应按本次微调计划指定。

```bash
read -er -p 'LR-ASPP v1.1 完整 checkpoint 绝对路径 ' MODEL
python -u main.py --choice 3 --data-root "$DATA_ROOT" --checkpoint "$MODEL" \
  --head-width 168 --head-refine-channels 552 --trainable-prefixes decode_head --seed 42
```

默认输出根目录为 `runs/ade20k_bilateral_1_2_2`。每个阶段目录的 `config.json`、`samples.json` 和 `history.csv` 分别记录实际配置、训练/验证图片清单和逐轮指标。恢复同版本同配置的训练使用单阶段入口，例如 `python -u main.py --mode head --data-root "$DATA_ROOT" --resume runs/ade20k_bilateral_1_2_2/run1/head1/last.pth`。复核计算量可运行 `python profile_model.py --mode head --size 256`。
