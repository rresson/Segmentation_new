# Segmentation_V2_V2_v1.2 · 轻量多尺度语义注入

此目录可以独立运行。基线为 `Segmentation_V2_train` 的三路 V2 分割头 `segment_block2`，本版本只加入下述改动。默认的 `--segment-type multilevel` 即可启用。`--segment-type original` 会切到旧单路头，跳过本次改动。

## 结构

在 `segmentation/models/fusion_block.py` 的 `segment_block2` 中，将 `MultiScaleSemanticInjection` 放在 96→128 Fusion 卷积之后、两个 Refine Block 之前。`network.py` 与 `segmentor.py` 均直接传入 backbone 已计算的 Context2，关闭辅助监督也可使用。

输入为 256×256 时，Context2 为 64×16×16。分别自适应平均池化至 1×1、2×2、4×4，三个尺度共享同一组无偏置 1×1 卷积（64→16、ReLU6、16→256）。每路先双线性插值到 Fusion 输出的实际尺寸（此处为 32×32），再取算术平均。将结果沿通道拆成 G 和 B，各 128 通道，输出 `Fusion × (2 × sigmoid(G)) + B`。末层卷积从零开始，初始门值为 1，偏置为 0。

新增参数位于 `decode_head.segment_head.semantic_injection.project`，三个尺度合计 5,120 个。

## 迁移原版三路 V2 权重

在本目录执行下列命令，将数据目录和完整权重路径替换为实际路径。示例只更新分割头，冻结整个 backbone。学习率为微调示例值。

```bash
python main.py --data-root /path/to/ADEChallengeData2016 --choice 3 --checkpoint /path/to/Segmentation_V2_train/runs/ade20k/run1/pretrain/best_miou.pth --trainable-prefixes decode_head --lr 1e-4 --min-lr 1e-6
```

选项 3 可以迁移带有三路头配置的原版 V2 完整 checkpoint，加载所有共有权重，仅为新增模块补入初值。分类数、主干和原分割头配置须匹配。选项 3 会重新建立优化器和学习率调度器。`--resume` 只用于本版本的断点续训。只有 backbone 文件时，请用选项 2 新建分割头。

## 启动

在已有 PyTorch 的环境中先核对 `requirements.txt`。需要安装依赖时，建议在独立环境中按本机 CUDA 和驱动选择对应的 PyTorch 构建，避免更换现有 GPU 环境的 torch。运行测试还需要 pytest。

```bash
cd Segmentation_V2_V2_v1.2
python main.py --data-root /path/to/ADEChallengeData2016
```

用 `--data-root` 指定本机的 ADEChallengeData2016 目录，也可以在 `segmentation/config.py` 中设置。pipeline 默认使用该目录的全部训练图像和验证图像，每阶段最多 100 轮。可用 `--max-train-samples`、`--max-val-samples` 指定子集，0 表示使用该划分的全部样本。相对路径从 `Segmentation_V2_V2_v1.2` 工程目录解析。

`main.py` 默认启动 pipeline。旧的 `python pipeline.py` 入口仍可使用，两者共享菜单和参数解析。指定 `--mode` 或 `--resume` 时，`main.py` 才进入单阶段训练；不要与 pipeline 的 `--choice` 等选项混用。

程序提供三个选项：

| 选项 | 训练流程 | 初始化和冻结 | 保存位置 |
| --- | --- | --- | --- |
| 1 | pretrain 联合训练，然后运行 head 阶段 | 第一步训练 backbone + head；第二步加载本次最佳 backbone，新建 head 并冻结 backbone | 同一 `runN/pretrain`、`runN/head1` |
| 2 | 单独训练 head | 用户手动选择 backbone 或完整模型 checkpoint；提取 backbone，冻结它，训练新 head | 所选 backbone 所属 run 的下一个 `headN` |
| 3 | 自定义训练范围（custom） | 加载已有完整模型，仅更新输入的层 | 新的 `runN/custom`，记录原权重路径 |

选 3 后，输入 checkpoint 路径，菜单会列出当前模型的可选模块。输入 `decode_head backbone.fusion3` 可同时微调分割头和最后一个融合模块；输入 `backbone` 可单独训练整个 backbone。多个层名可用空格或逗号分隔，输入 `?` 可查看全部参数名。输入无效时可以重新选择。非交互命令用 `--trainable-prefixes` 指定范围；旧脚本直接传 `--choice 3` 且省略层名时，沿用只训练 backbone 的行为。结果目录的 `config.json` 记录选定的范围，`trainable_parameters.txt` 记录参与优化的参数。

选项 2/3 必须手动输入 checkpoint 路径，或通过 `--checkpoint` 指定；pipeline 不自动猜测最近一次预训练实验。它会按所选流程设置模式、初始化路径和可训练范围；数据、网络及优化超参数沿用 Config。pipeline 用于新训练；断点续训使用后面的 `main.py --resume`。

### 选项 1：同一 run 内完成两个阶段

```bash
python main.py --choice 1 --data-root /path/to/ADEChallengeData2016
```

每轮使用训练集更新模型权重，在验证集上计算 mIoU。每当 mIoU 严格超过本阶段的历史最高值，早停计数归零。默认连续 10 轮未创新高时结束当前阶段。用 `--early-stopping-patience N` 调整等待轮数，0 表示关闭早停。`--epochs` 设置所有阶段的轮数上限，也可分别设置：

```bash
python main.py --choice 1 --pretrain-epochs 50 --head-epochs 20
```

第一阶段达到轮数上限或触发早停后，第二阶段加载本次验证 mIoU 最高轮的 `backbone_best_miou.pth`，重新计算最佳 mIoU 和等待轮数，结果保存到本次实验的 `head1`。

### 选项 2：再次调用同一 backbone

```bash
python main.py --choice 2 --checkpoint runs/ade20k_v2_v2_v1_2/run1/pretrain/backbone_best_miou.pth
```

如 `run1/head1` 已存在，这次创建 `run1/head2`，下次创建 `run1/head3`。编号来自磁盘，关闭程序再启动、切换工作目录后都能保持同一归属。历史的 `head`、`head_2` 命名也会计入编号；创建目录时原子占用，避免并发覆盖。

标准布局中的 checkpoint 归入它所在的 `runN`，即使该 run 位于另一个输出根目录。普通外部 checkpoint 首次使用时在 `output_root` 下分配 run，并用内容指纹和绝对路径记录归属。该绑定保存在输出根目录的 `.pipeline_sources.sqlite3`，实验目录保存 `backbone_source.json`；后续重启继续复用。外部文件内容改变会建立新的归属。

### 选项 3：加载已有模型并选择待训练的层

```bash
python main.py --choice 3 --checkpoint runs/ade20k_v2_v2_v1_2/run1/pretrain/backbone_best_miou.pth --trainable-prefixes decode_head backbone.fusion3
```

分割任务仍需通过 head 计算损失。此模式会读取同目录的配套 `best_miou.pth`，验证其中的 backbone 与所选导出文件完全匹配，再按所选层微调。

`backbone_last.pth` 对应 `last.pth`。也可以直接选择完整 `best_miou.pth` 或 `last.pth`。只有独立 backbone 且没有配套完整模型时，会要求提供含已训练 head 的完整 checkpoint。

微调后的完整模型单独保存，例如 `run2/custom`。以后选它的 `backbone_best_miou.pth` 训练 head，将保存到 `run2/head1`。

## 输出结构

```text
runs/ade20k_v2_v2_v1_2/
├── run1/
│   ├── pretrain/               # 选项 1 的联合训练阶段
│   ├── head1/                  # 选项 1 的冻结 backbone 阶段
│   ├── head2/                  # 选项 2 再次调用 run1 的 backbone
│   └── head3/
└── run2/
    ├── custom/                 # 选项 3 微调后保存完整模型和 backbone
    └── head1/                  # 选项 2 选择 run2/custom 的 backbone
```

每个阶段目录保存：

- `config.json`：实际模式、run、输出路径、初始化权重和训练范围。
- `model_profile.json`：训练前 Params/MACs、实际输入尺寸和分割头版本 `head_variant`。
- `pipeline.json` 记录用户选项、权重来源、输出目录、实际完成轮数 `epochs_completed` 和是否触发早停 `stopped_early`。
- `history.csv`、`samples.json`、`trainable_parameters.txt`。
- `best_miou.pth`、`best_accuracy.pth`、`last.pth`、定期 `epoch_XXX.pth`：完整模型及训练状态，包含 head 权重。
- `backbone_best_miou.pth`、`backbone_last.pth`：独立 backbone 权重。

`headN` 内的完整模型 checkpoint 包含该次训练的 head。训练 head 时逐 epoch 检查整个 backbone 的参数和 BN buffers 不变；训练 backbone 时对整个 head 作相同检查。

## 原始单阶段入口与续训

`main.py --mode pretrain/head/custom` 显式选择单阶段训练；不带这些选项时显示 pipeline 菜单。custom 的训练范围由 `Config.trainable_prefixes` 决定；pipeline 选项 3 使用本次输入的训练范围。

```bash
python main.py --mode head --model-checkpoint runs/ade20k_v2_v2_v1_2/run1/pretrain/best_miou.pth --run-name run1
```

此示例继承完整模型的 head，再冻结 backbone 训练；pipeline 选项 2 则新建 head。

```bash
python main.py --mode head --resume runs/ade20k_v2_v2_v1_2/run1/head1/last.pth
```

单阶段新实验默认训练 5 轮，最多取 1000 张训练图、200 张验证图，默认关闭早停。续训从 checkpoint 继承原阶段的轮数上限、样本限制和早停耐心值，并恢复已累计的等待轮数。达到轮数上限或早停条件的阶段不会重复训练。跨版本迁移请使用选项 3。

续训时学习率、数据、网络配置和可训练范围须与原实验一致。选项 3 续训时使用 `--mode custom --resume PATH`，并用 `--trainable-prefixes` 提供原实验记录的层名。输出目录默认取 checkpoint 的原目录。

`backbone_checkpoint` 仅初始化 backbone，`model_checkpoint` 初始化完整网络；二者不会恢复优化器。`resume` 恢复本训练器的完整状态。手动 checkpoint 应与 Config 的 attention/fusion/head/aux 等结构选项一致，加载时会严格校验。

## 网络、数据与依赖

stem 使用纯 `torch.nn` 实现原 MobileNetV2 `features[0:8]`，保留末级 depthwise stride=1，输出 64 通道、1/8 分辨率。预训练初始化通过 `torch.hub` 加载相同的官方 ImageNet 权重。项目无需 torchvision，图像读取使用 PIL.Image/NumPy。

V2 默认使用 original attention、enhanced fusion 和 multilevel 分割头。辅助头默认关闭，`--aux` 可启用，默认损失权重为 0.4。backbone 包括 stem、三个 context stage、两次 downscaling 和三次 fusion。启用辅助头时，head-only 会训练两个头，backbone-only 会冻结两个头。

数据目录为 ADEChallengeData2016 的 `images/training`、`images/validation`、`annotations/training`、`annotations/validation`。原标签 0 忽略，1..150 映射为类别。设置 `--no-pretrained-stem` 可离线测试新实验。

```bash
python profile_model.py --mode head --size 256
python load_checkpoint.py runs/ade20k_v2_v2_v1_2/run1/head1/best_miou.pth --image /path/to/image.jpg --output prediction.png
```

默认配置、输入 `[1,3,256,256]`：

| 设置 | 全网 Params | head-only 可训练 Params | MACs/图 |
| --- | ---: | ---: | ---: |
| use_aux=False（默认） | 855,354 | 97,494 | 477,938,688 |
| use_aux=True | 948,688 | 190,828 | 501,728,256 |

MACs 包含 Conv2d、Linear 和 SeaAttention 的 QKᵀ/AV，1 次乘加记为 1 MAC；启用 aux 时计入辅助头。不统计插值、归一化、softmax、池化、逐元素操作、loss 和反向传播。每个训练阶段都在首个 epoch 前用真实训练 batch 统计并保存。

## 验证

```bash
python -m pytest -q tests
```

测试覆盖原网络等价性、无 torchvision 导入、Params/MACs、权重加载、冻结状态、断点续训、三种 pipeline 选项、跨进程重启后的 head 归属、外部 checkpoint 持久绑定和并发目录编号。端到端训练使用合成 ADE20K 格式数据和 CPU；测试不代表真实 ADE20K 精度、用户数据或 Windows/CUDA 环境已经验证。

## 相关代码

```text
main.py                        默认 pipeline；--mode/--resume 单阶段训练
pipeline.py                    独立 pipeline 兼容入口
segmentation/cli.py            两个入口共享的菜单与命令行解析
segmentation/pipeline.py       三种流程、checkpoint 配对及归属
segmentation/run_paths.py      run/head 编号与续训目录
segmentation/config.py         网络、训练和路径配置
segmentation/trainer.py        统计、训练、验证、检查与保存
segmentation/freezing.py       梯度、BN/Dropout 与冻结状态检查
segmentation/checkpoints.py    权重初始化及续训兼容
tests/test_pipeline.py         pipeline 与跨进程回归验证
```

所有模型结构统一放在 `segmentation/models/`，包内使用相对导入。训练、统计和推理入口仍在工程根目录：

```text
Segmentation_V2_V2_v1.2/
├── main.py
├── pipeline.py
├── profile_model.py
├── load_checkpoint.py
└── segmentation/
    ├── config.py
    ├── trainer.py
    └── models/
        ├── __init__.py
        ├── segmentor.py
        ├── network.py
        ├── Stem_block.py
        ├── fusion_block.py
        ├── seaformer_attention.py
        ├── seaformer_attention_multiscale.py
        └── seaformer_attention_lepe.py
```

自定义脚本请使用 `from segmentation.models.network import main_network` 或
`from segmentation.models import build_model`。原有各层的参数名保持不变，新增权重见上方结构说明。
