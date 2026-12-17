# V2 v1.2.1 · 多尺度语义注入与 S4 细节恢复

从 `Segmentation_V2_V2_v1.2` 独立派生，数据集为 ADE20K 150 类。默认 V2 backbone 757,860 个参数。默认全网 **983,370** 个参数，开启 C2 辅助头时为 **991,136**。构造模型时检查所有参数，包含冻结层和辅助层。超过 1,000,000 会在下载预训练权重之前报错。

![V2 v1.2.1 结构图](docs/architecture.png)

[矢量结构图](docs/architecture.svg) · [默认配置统计明细](docs/profile_256.json) · [输入尺寸和结构消融开销](docs/budget.csv)

## 三路语义分支

输入 256×256 时，F1、F2、F3 各为 64×32×32。每路经过独立的 1×1 卷积、BN 和 ReLU6，投影通道由原来的 32 提高到 64。三路拼接得到 192 通道，1×1 卷积将其融合到 200 通道，原来为 128。保持空间分辨率不变，在步幅 8 上完成大部分通道变换。

在三路融合之后，用 Context2（64×16×16）生成语义调制参数。分别池化到 1×1、2×2、4×4，每个尺度共用同一个 64→16→400 投影。插值到融合尺寸后取平均，按通道一分为二，得到门控 G 和偏置 B。用 `X × 2σ(G) + B` 调制融合结果，再执行两个残差块和分类前细化。投影末层初始为零。共享参数在三个小尺度上重复使用，计算量随池化网格大小变化。

## S4 细节分支

从同一次前向的 `stem.backbone[3]` 提取 S4（24×64×64）。主干各模块只执行一次，参数和权重键保持不变。X 为分类前细化后的 200×32×32 特征，U 表示双线性插值，尺寸由目标张量决定，兼容奇数边长。

```text
G  = U到S4(2 × sigmoid(Conv1x1_200→24(X)))
D  = ReLU6(BN(DWConv3x3(S4))) × G
Y4 = U到S4(Conv1x1_200→150(X)) + Conv1x1_24→150(D)
Y  = U到输入(Y4)
```

门控卷积的初始权重为零，初始倍率为 1。两路融合使用类别分数。新增的 8,664 个参数包括 4,800 个门控权重、264 个逐通道卷积和 BN 参数、3,600 个分类权重。该分支参与推理。高分辨率特征有助于保留细节，也可能带入纹理噪声。实际影响需用 ADE20K 验证。

`--aux` 可另外启用训练期 C2 交叉熵，默认关闭，启用时系数默认为 0.4。为了满足总参数上限，C2 使用 3×3 逐通道卷积、1×1 投影到 32 通道和 150 类分类器，含 BN、ReLU6 与 Dropout，计 7,766 个额外参数。

## 开销与消融

默认单张 256×256 RGB。MACs 包含卷积、线性层与注意力矩阵乘法，省略插值、池化、归一化、逐元素门控和反向传播。辅助头启用时计入统计。

| 配置 | 每路投影 / 融合宽度 | Head 参数 | 全网参数 | 全网 MACs（M） |
|---|---:|---:|---:|---:|
| 原宽度 | 32 / 128 | 97,494 | 855,354 | 477.939 |
| 原宽度 + S4 | 32 / 128 | 104,430 | 862,290 | 496.715 |
| 仅加宽 | 64 / 200 | 216,846 | 974,706 | 596.615 |
| 默认 | 64 / 200 | 225,510 | 983,370 | 617.161 |
| 默认 + 辅助头 | 64 / 200 | 233,276 | 991,136 | 619.062 |
| 默认，320 输入 | 64 / 200 | 225,510 | 983,370 | 963.079 |
| 默认，384 输入 | 64 / 200 | 225,510 | 983,370 | 1385.665 |

## 启动训练

在本工程目录使用已安装兼容 PyTorch 的环境。可用 `python -u main.py --data-root /path/to/ADEChallengeData2016` 启动交互菜单。训练默认批大小 8，训练和验证各 2 个常驻 worker，种子 42，余弦学习率，最多 100 轮，早停耐心 10 轮。新实验根目录为 `runs/ade20k_v2_v2_v1_2_1`。

- 选项 1 联合预训练，再冻结新 backbone 训练新头。
- 选项 2 支持相同配置的 V2 独立 backbone、旧版 V2 完整模型及兼容的 LR-ASPP V2 完整权重。只提取 backbone 并冻结，训练新头。标准 `runN/pretrain` 权重的输出仍归入该 run 的下一个 `headN` 目录。
- 选项 3 需要本版本相同结构的完整权重。可以选择 `decode_head` 或 `decode_head.segment_head.detail` 等层。重新建立优化器和学习率计划。请根据起始模型显式设置微调学习率。
- `python -u main.py --mode head --resume /path/to/last.pth` 用于恢复同版本 head 训练。沿用原阶段、数据和结构参数，使用非默认参数训练时请一并传入。旧头的完整断点无法直接续训新结构。

### 对照实验

以下命令适合 JupyterLab 的 Bash 终端。修改数据和权重路径后，固定相同 backbone 与验证尺寸，比较四种配置。建议先训练默认版和仅加宽版，再按需要补齐其他组。

```bash
DATA=/path/to/ADEChallengeData2016
CKPT=/path/to/backbone_best_miou.pth
common=(--choice 2 --checkpoint "$CKPT" --data-root "$DATA" --seed 42 --val-short-side 256 --val-max-side 512)
python -u main.py "${common[@]}" --head-width 128 --projection-width 32 --no-s4
python -u main.py "${common[@]}" --head-width 128 --projection-width 32 --s4
python -u main.py "${common[@]}" --no-s4
python -u main.py "${common[@]}"
```

选出结构后，可追加 `--crop-size 320` 测试更高的训练输入分辨率，第一轮对比仍固定验证尺寸。分别记录验证集 mIoU、小物体类别 IoU、显存峰值和吞吐量，用多个种子复核较小的差距。没有以模拟数据推断精度。

### 统计与检查

默认使用 `--segment-type multilevel`。`--segment-type original` 走单路 F3 分支，跳过三路融合与 S4。可选的 `--attention-type multiscale` 会显著增大 backbone，需显式缩窄分割头。

```bash
python profile_model.py --size 256
python profile_model.py --size 256 --aux
python profile_model.py --attention-type multiscale --head-width 64 --projection-width 16 --aux
python -m pytest -q tests
```
