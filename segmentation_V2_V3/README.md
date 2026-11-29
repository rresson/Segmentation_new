# V2 backbone 与单路 C3 / 三路 FPN 分割头

本目录由原仓库根目录工程迁入，与 `segmentation_V2` 并列。根目录 README 提供三套工程入口。请在本目录运行命令，避免同名 `segmentation` 包混用。

## 本次核对和修正

原版本不是 V2 的相同 backbone：context 深度为 `(1,2,2)`，只执行一次最终 fusion，且在 backbone 内增加了 64→128 的 stride-2 投影。

当前默认 `backbone_name="seaformer"` 已修正为 V2 原始结构：

- 相同纯 PyTorch MobileNetV2 stem，保留末级 stride 修改。
- 三个 context stage，每个包含两个 block；两次 context downscaling。
- fusion1、fusion2、fusion3 按原 V2 前向顺序全部执行。
- 单路沿用 V2 的 `(f1,f2,f3,c2)` 输出。三路额外读取已有 stem 的 stride-4 特征；两种读取方式使用同一套 backbone 参数和 BN buffers。
- 默认与 V2 提交 `b8036a4` 对齐：`seaformer_attention="original"`、`seaformer_learnable_squeeze=True`、enhanced fusion；dim=64、key_dim=16、num_heads=4、attn_ratio=2、pos_shape=16、ffn_ratio=2、expansion_ratio=2。与 V2 比较时需使用相同 attention 与 learnable squeeze 配置。

`seaformer_depths` 固定 `(2,2,2)`，避免误切回此前优化结构。其他遗留 demo/small_cnn/mobile_v3 模式仍保留，使用它们不属于“相同 V2 backbone”的实验。

## 分割头

保留 `mobile_v3_head.py` 中原 `MobileV3FPNHead`。实际默认使用其 C3 单路：

```text
V2 backbone 的 f3（64 通道，1/8）
  → head 内 DW stride-2 + PW 投影（128 通道，1/16）
  → 原 MobileV3 C3 context（两个 128→768→128 块）
  → lateral[2] 对应的 1×1 卷积
  → refine[2] 对应的可分离卷积
  → classifier
```

单路只给 decode_head 一张 f3 特征图。64→128 接口适配属于 **decode_head**。

三路同样使用 V2 backbone。C1 取 stem 第 3 号 block 输出（stride 4），C2 取第二次融合的 f2（stride 8），C3 取最终融合的 f3，经与单路相同的 head 内投影得到 stride 16。三路进入 `MobileV3FPNHead`，逐级上采样相加，再分别细化、拼接、融合和分类。两种 head 都可从同一份 V2 backbone 权重开始训练。

在单张 `256×256` 输入下，各组合实际进入 head 的特征和原始输出如下。尺寸按通道数、高、宽排列，输出为上采样回标签尺寸前的 logits。

| backbone / head | 进入 head 的特征 | head 输出 |
| --- | --- | --- |
| `seaformer / mobile_c3`（默认） | `64×32×32` | `150×16×16` |
| `seaformer / mobile_fpn`（菜单三路） | `24×64×64`、`64×32×32`、`64×32×32`（最后一路在 head 内投影为 `128×16×16`） | `150×64×64` |
| `mobile_v3 / mobile_fpn` | `32×64×64`、`64×32×32`、`128×16×16` | `150×64×64` |

表中最后一行是原有的另一套 backbone，可通过 `Config.backbone_name="mobile_v3"` 和 `head_name="mobile_fpn"` 配置。

## 运行

```bash
cd segmentation_V2_V3
python main.py
```

在 `segmentation/config.py` 设置数据路径和训练参数，PyCharm 直接运行 `main.py` 即可显示菜单。
首次运行 `main.py`、`pipeline.py` 或 `profile_model.py` 会在当前 Python 环境检查 `requirements-dev.txt` 及其引用的训练依赖，自动安装缺失或版本不符的包，再继续原命令。依赖齐全时可离线启动。ADE20K 数据路径通过 `--data-root` 指定。
旧的单阶段命令通过 `--mode` 选择；`python pipeline.py` 也是独立的菜单入口。
使用默认 V2 backbone 时，第一个菜单输入 **1** 选单路 C3，输入 **3** 选三路 FPN。回车采用配置中的 head，出厂默认为单路。第二个菜单再选择下表中的训练模式。每个阶段的 `config.json`、`pipeline.json` 记录所选 head，`model_profile.json` 保存实测 Params/MACs 和特征尺寸。

| 选项 | 训练流程 | 保存位置 |
| --- | --- | --- |
| 1 | pretrain 联合训练 → 加载本次最佳 backbone → 冻结 backbone、训练新 head | 同一 `runN/pretrain`、`runN/head1` |
| 2 | 手动指定 checkpoint，提取并冻结 backbone，训练新 head | 所选 backbone 所属 run 的下一个 `headN` |
| 3 | 手动指定完整模型和待训练层（custom） | 新的 `runN/custom`，记录权重来源 |

选 3 后，输入 checkpoint 路径，菜单会列出当前模型的可选模块。输入 `decode_head backbone.fusion3` 可同时微调分割头和最后一个融合模块；输入 `backbone` 可单独训练整个 backbone。多个层名可用空格或逗号分隔，输入 `?` 可查看全部参数名。输入无效时可以重新选择。非交互命令用 `--trainable-prefixes` 指定范围；旧脚本直接传 `--choice 3` 且省略层名时，沿用只训练 backbone 的行为。结果目录的 `config.json` 记录选定的范围，`trainable_parameters.txt` 记录参与优化的参数。

选项 2/3 在菜单中输入 checkpoint 文件路径；也可不显示菜单，直接指定参数：

```bash
python main.py --choice 1 --data-root /path/to/ADEChallengeData2016 --pretrain-epochs 50 --head-epochs 20
python main.py --head-branches 3 --choice 2 --checkpoint runs/ade20k_v2_v3/run1/pretrain/backbone_best_miou.pth
python main.py --choice 3 --checkpoint runs/ade20k_v2_v3/run1/pretrain/best_miou.pth --trainable-prefixes decode_head backbone.fusion3
```

指定 `--choice` 可直接启动，省略 `--head-branches` 时沿用配置。选项 1 的两个阶段都采用选定的 V2 head。选项 2 可用同一份 backbone 权重分别启动单路和三路实验。选项 3 加载 checkpoint 中已有的 head，所选路数必须与完整模型一致。

三个 pipeline 选项默认使用完整训练集和验证集，每阶段最多 100 轮。`--epochs` 可设置各阶段的上限，`--pretrain-epochs` 和 `--head-epochs` 优先设置相应阶段。可用 `--max-train-samples` 和 `--max-val-samples` 指定子集大小，0 表示使用全部样本。

每阶段以验证 mIoU 为早停指标，默认连续 10 轮未严格超过历史最佳值就结束该阶段。比较使用原始 mIoU 精度。`--early-stopping-patience N` 可调整等待轮数，0 可关闭早停。选项 1 的 pretrain 完成后，head 从本次 `backbone_best_miou.pth` 开始训练，并独立计算最佳值和等待轮数。每阶段的 `last.pth` 保存等待轮数，`pipeline.json` 记录实际完成轮数和早停状态。
选项 3 也可指定 `backbone_best_miou.pth` / `backbone_last.pth`，但同目录必须保留配套的 `best_miou.pth` / `last.pth`，程序会核对两份 backbone 张量完全一致后加载完整模型。
训练 head 时逐 epoch 检查 backbone 的参数和 BN buffers 不变；训练 backbone 时对整个 head 作相同检查。

默认输出结构：

```text
runs/ade20k_v2_v3/
├── run1/
│   ├── pretrain/
│   ├── head1/
│   └── head2/       # 重启后再次选择同一 backbone
└── run2/
    ├── custom/      # 选项 3 的微调结果
    └── head1/       # 随后选择 run2/custom 的 backbone
```

每个阶段保存 `config.json`、`model_profile.json`、`pipeline.json`、训练日志、完整模型 checkpoint 和独立 backbone 权重。
编号从磁盘读取，重复运行追加目录；完整模型 checkpoint 包含本次训练的 head。
标准 `runN/阶段/checkpoint.pth` 归属原 run，即使它在另一个输出根目录；普通外部权重则按绝对路径和内容指纹绑定到新的 run，重启后继续复用。

### 单阶段训练与断点续训

```bash
python main.py --mode pretrain --data-root /path/to/ADEChallengeData2016
python main.py --mode head --backbone-checkpoint runs/ade20k_v2_v3/run1/pretrain/backbone_best_miou.pth
python main.py --mode head --resume runs/ade20k_v2_v3/run1/head1/last.pth
python main.py --mode head --head-branches 3 --resume runs/ade20k_v2_v3/run1/head2/last.pth
python profile_model.py --size 256
```

`--mode` / `--resume` 与 pipeline 的 `--choice` / `--checkpoint` / 阶段轮数参数不能混用。
显式 `--mode` 启动的新训练默认使用 5 轮、1000 张训练图、200 张验证图，早停默认关闭。续训继承 checkpoint 的总轮数、样本上限、早停设置和等待轮数。旧 checkpoint 缺少早停设置时按关闭处理。省略 `--output-dir` 会恢复到原目录。已满足早停条件的 checkpoint 会直接返回。
续训时应指定原模式和相同的数据、网络及优化设置。custom backbone-only 的续训可指定 `--mode custom --trainable-prefixes backbone`。
`--model-checkpoint` 初始化整个模型，`--backbone-checkpoint` 只初始化 backbone，两者只能选一个。
单阶段 custom 保留按 Config 训练范围从头训练的用法；单阶段 head 未指定权重时使用最近的 `runN/pretrain/backbone_best_miou.pth`，pipeline 选项 2/3 则始终由用户选择权重。
显式输出目录已存在时会追加 `_2`、`_3`，避免覆盖旧实验；旧版不带 run 的 checkpoint 仍可通过显式路径加载或续训。

入口及流程文件：`main.py`、`pipeline.py`、`segmentation/cli.py`、`segmentation/pipeline.py`、`segmentation/run_paths.py`。

可直接加载 V2 导出的 backbone：

```bash
python main.py --mode head --backbone-checkpoint ../segmentation_V2/runs/ade20k/run1/pretrain/backbone_best_miou.pth --output-dir runs/ade20k_v2_v3/from_v2
```

两套工程的 backbone 导出权重支持双向严格加载，前提是结构和预处理参数一致。分割头不同，完整模型 checkpoint 不可互换；此前单次 fusion 版本的 checkpoint 也不能当作当前完整模型续训。

## 验证

```bash
python -m pytest -q tests
```

测试包括原 MobileV3FPNHead C3 运算路径等价性、六种 attention/squeeze 组合与 V2 的四张 backbone 输出逐元素一致、双向 backbone 权重加载、仅一路特征进入 head、冻结参数/BN、统计无副作用、训练及断点续训、三种 pipeline 选项、跨进程 head 编号、外部权重绑定、完整模型严格加载和旧单阶段入口。使用 CPU 和合成 ADE20K 格式数据，不代表真实数据精度或 Windows/CUDA 实机结果。

默认 original attention、learnable squeeze=True、enhanced fusion、输入 `[1,3,256,256]` 的实测统计：

| 部分 | Params | MACs/图 |
| --- | ---: | ---: |
| backbone（与 V2 一致） | 757,860 | 385,425,408 |
| C3 head（包含 64→128 接口适配） | 1,093,078 | 126,926,848 |
| 单路整个网络 | 1,850,938 | 512,352,256 |
| 三路 FPN head（含 C3 接口适配） | 1,194,326 | 526,893,056 |
| 三路整个网络 | 1,952,186 | 912,318,464 |

默认 C3 head 包含两个 IR context 块。小于 1M 参数的模型见并列的 `Segmentation_V2_V3_mini`。

旧版 multiscale / squeeze=False 权重仍可通过训练入口的 `--seaformer-attention multiscale --no-learnable-squeeze` 使用；相同参数也支持 `profile_model.py`，得到旧统计 2,040,790 Params / 561,627,136 MACs。完整续训必须保持来源模型的设置，不能把新默认配置套到旧权重上。

统计输出分别列出所选 backbone 的特征和实际进入 head 的特征。
MACs 包含卷积、线性层和 attention QKᵀ/AV；不含归一化、插值、池化、逐元素运算和反向传播。

历史单次 fusion attention 的实现保存在 `legacy_seaformer_attention.py`，仅供历史单元测试，当前默认 backbone 不使用它。`SEA_FORMER.md` 和 `instruction.md` 为历史资料。
