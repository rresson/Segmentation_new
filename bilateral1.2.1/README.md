# bilateral1.2.1 · 双级 Bilateral 解码器与浅层分类支路

本版本在 Bilateral 1.1 上增加一条从 V2 stem 直接预测类别修正量的支路。它用于检验步幅 4 的浅层特征能否改善边界与小物体预测。默认整网 **999,714 参数**，单张 256×256 图像 **466,513,408 MACs**。

## 特征与融合

图中尺寸按 256×256 输入、150 个 ADE20K 类别给出。各路特征由同一次骨干前向计算得到。

```mermaid
flowchart TD
    C3["context3 · 64×8×8"] --> D["倒残差块 + 3×3 投影"]
    C2["context2 · 64×16×16"] --> B16["第一级双边融合 + 3×3 细化"]
    D --> B16
    F3["fusion3 · 64×32×32"] --> B8["第二级双边融合"]
    B16 --> B8
    B8 --> C["1×1 分类器 · 150×32×32"]
    C --> UP["双线性插值到浅层特征尺寸"]
    S["stem · 24×64×64"] --> P["1×1 投影 24→16 + BN + ReLU"]
    P --> R["零初始化的 1×1 分类器 16→150"]
    R --> ADD["两路类别分数相加 · 150×64×64"]
    UP --> ADD
```

两级融合分别对局部特征施加空间注意力、对深层特征施加通道注意力。默认最深层输入为 `--context-source context3`，也可用 `--context-source pooled-fusion3` 对比池化后的末级融合特征。两种配置都使用 `context2` 作为中间输入，默认 `--context-ir-blocks 1`。[双边注意力解码论文](https://doi.org/10.1016/j.neunet.2021.01.021) · [LR-ASPP 的类别分数融合，见图 10](https://arxiv.org/abs/1905.02244)

新增支路有 2,816 个参数。以 Bilateral 1.1 权重初始化时，首次参数更新前，输出等于原解码器的类别分数插值到步幅 4 的结果。验证引擎还会插值到标签尺寸，两次插值可能使验证 mIoU 与旧版略有差异。

| 部分 | 参数量 | MACs / 图 |
| --- | ---: | ---: |
| V2 backbone | 757,860 | 385,425,408 |
| 分割头 | 241,854 | 81,088,000 |
| 全模型 | 999,714 | 466,513,408 |

统计计入卷积、线性层和注意力矩阵乘法，每次乘加计 1 MAC。池化、插值、归一化及逐元素运算的实际耗时取决于设备。

## 训练与权重

在 JupyterLab 终端进入 `bilateral1.2.1` 文件夹，运行 `python -u main.py` 打开原有菜单。选项 1 先联合训练，再冻结导出的最佳骨干训练新分割头。选项 2 加载兼容的 V2 骨干权重并冻结骨干。选项 3 从完整模型权重启动新的微调阶段，交互时可选择参与训练的层。

使用同一份 V2 backbone 比较不同解码器时，可在各版本目录分别执行以下命令，在提示符处输入相同的绝对路径。

```bash
read -er -p 'ADEChallengeData2016 绝对路径 ' DATA_ROOT
read -er -p 'V2 backbone checkpoint 绝对路径 ' CKPT
python -u main.py --choice 2 --data-root "$DATA_ROOT" --checkpoint "$CKPT" \
  --seed 42 --epochs 100 --lr 1e-3 --min-lr 1e-6 --early-stopping-patience 10
```

若已有本项目发布的 **Bilateral 1.1 完整模型**，选项 3 可在类别数、上下文来源和倒残差配置相同时载入原骨干和双级解码器权重。以下示例训练整个分割头，骨干冻结。选项 3 会重新建立优化器和学习率调度器，`--lr` 应按本次微调计划指定。

```bash
read -er -p 'Bilateral 1.1 完整 checkpoint 绝对路径 ' MODEL
python -u main.py --choice 3 --data-root "$DATA_ROOT" --checkpoint "$MODEL" \
  --trainable-prefixes decode_head --seed 42
```

默认输出根目录为 `runs/ade20k_bilateral_1_2_1`。每个阶段目录的 `config.json`、`samples.json` 和 `history.csv` 分别记录实际配置、训练/验证图片清单和逐轮指标。恢复同版本同配置的训练使用单阶段入口，例如 `python -u main.py --mode head --data-root "$DATA_ROOT" --resume runs/ade20k_bilateral_1_2_1/run1/head1/last.pth`。复核计算量可运行 `python profile_model.py --mode head --size 256`。
