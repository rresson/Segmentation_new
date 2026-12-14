# 分割实验工程

仓库包含 24 个独立 Python 工程。先进入要训练的模型目录，再启动该目录中的 `main.py`。各目录都包含自己的 `segmentation` 包，请勿同时将多个工程加入 `PYTHONPATH`。下方模型表链接到各自的工程目录。

## 训练与续训

```bash
cd Segmentation_V2_LR-ASPP_V1.2.1.2
python -u main.py --data-root /path/to/ADEChallengeData2016
```

| 设置 | 新实验默认值 | 使用说明 |
|---|---|---|
| 训练批大小 | 8 | 显存充足时可试 `--batch-size 16`，显存不足时可退回 `--batch-size 4` |
| 验证批大小 | 1 | 各图标注尺寸不同，按原始分辨率计算混淆矩阵 |
| 数据加载进程 | 训练和验证各 2 个 | 分别常驻，两个加载器都启动后共 4 个。用 `--num-workers 0` 切换单进程并关闭常驻 |
| CPU 计算线程 | OMP 和 MKL 各 1 | 工程在导入 NumPy 和 PyTorch 前设置环境变量。交互式解释器已导入计算库时，建议用新进程启动 |
| 训练前统计 | 单进程预览 | 使用同一批采样器与数据增强，读取一批真实样本并恢复随机状态。预览不会启动正式训练的 worker |
| CUDA 传输 | 锁页内存和非阻塞拷贝 | 训练和验证均开启，CPU 环境不锁页 |
| 同步 | 训练每批保留一次显式损失读取 | 在 CPU 统计有效像素。反向传播前检查损失有限性，同一数值用于记录。验证指标、非有限值和冻结检查按轮汇总 |

每轮按原有的 `seed + epoch` 更新样本顺序和增强种子。多进程下，采样器同时传递本轮基础种子，常驻 worker 在首次读取该轮样本时重设随机状态。可复现对照应使用相同的 batch size、worker 数、训练轮数和种子。更改批大小会影响每轮优化步数和 BatchNorm 统计，本次没有自动缩放学习率。

- 恢复**中断训练**用 `--resume`，省略 `--batch-size` 和 `--num-workers` 时继承断点配置，包括旧版的 4 和 0。若手动指定不一致的值，原有配置检查会报错。阶段、数据、网络及可训练层等其他要求见各目录说明。
- **从已有权重开始新实验**时，选项 2 加载并冻结 backbone，训练新分割头。选项 3 加载完整模型，按你选择的层微调。两者默认训练批大小为 8、每个数据加载器使用 2 个常驻进程，即使旧权重来自 4/0 的训练也一样。手动指定的 `--batch-size` 和 `--num-workers` 优先。
- 选项 2、3 都会新建优化器和学习率计划。启动日志会显示本次批大小、进程数、常驻状态和初始学习率。若要沿用旧模型训练末期的小学习率，请显式设置 `--lr`，并确保 `--min-lr` 不大于它。
- `--batch-size 16` 用于新实验。若想比较 8 和 16，请固定相同的数据划分、种子和起始权重，并记录显存峰值、图像吞吐量和验证 mIoU。
- 各模型的命令行结构开关、训练预算和原有权重迁移规则见各自的 README。可从仓库根目录执行 `python -m pytest -q tests/test_training_runtime.py`，按独立进程验证各工程；各目录的完整测试仍从相应工程根目录运行。

## 24 个模型目录的分割头

下表按各工程新训练的默认配置整理，依据 `segmentation/config.py`、`segmentation/models/segmentor.py` 和各分割头的前向计算。默认任务是 ADE20K 150 类。相同结构的工程保留独立行，方便按目录查找。

- **F1、F2、F3** 分别表示 V2 的 Fusion1、Fusion2、Fusion3。输入为 256×256 时，三者都是 64×32×32。**S4** 是 24×64×64 的浅层 stem 特征，**C2、C3** 分别表示 Context2 和 Context3，尺寸为 64×16×16 和 64×8×8。
- **H** 表示 F3 经 2×2 平均池化得到的 64×16×16 高层输入。LR-ASPP 默认在 H 上做 168→552→168 残差细化和通道门控，两路类别分数相加。表中“先分类”指高路先在 16×16 分类再上采样。
- **辅助 CE** 一列给出新训练的额外交叉熵权重。所有模型都保留主预测交叉熵。LR-ASPP 的辅助 CE 复用高路分类器，V2 原生头可选独立辅助头。续训按相应版本的 checkpoint 规则处理。

参数与计算量按 CPU 前向统计，MACs 单位为百万次乘加，每张图计一次。只统计卷积、线性层和注意力矩阵乘法，未计入插值、池化、逐元素操作和反向传播。

| 工程目录 | 默认输入 | 分割头结构与关键变化 | 辅助 CE | Head 参数 | 全网参数 | 全网 MACs (M) |
|---|---|---|---|---:|---:|---:|
| [`segmentation_V2`](segmentation_V2/) | F1、F2、F3 | V2 三路 `segment_block2`，各投影到 32 通道，拼接后 96→128 融合，两个深度可分离残差块，再细化分类 | 关闭，可选 0.4 | 92,374 | 850,234 | 477.831 |
| [`Segmentation_V2_train`](Segmentation_V2_train/) | F1、F2、F3 | 与原始 V2 三路头相同 | 关闭，可选 0.4 | 92,374 | 850,234 | 477.831 |
| [`Segmentation_V2_V2_v1.1`](Segmentation_V2_V2_v1.1/) | F1、F2、F3 | 各投影取通道均值与最大值，3×3 卷积 6→3，三路 Softmax × 3，先逐像素加权再拼接 | 关闭，可选 0.4 | 92,536 | 850,396 | 477.997 |
| [`Segmentation_V2_V2_v1.2`](Segmentation_V2_V2_v1.2/) | F1、F2、F3、C2 | C2 池化至 1×1、2×2、4×4，共享 64→16→256 投影，插值取平均，生成 128 通道门值和偏置调制融合特征 | 关闭，可选 0.4 | 97,494 | 855,354 | 477.939 |
| [`Segmentation_V2_V2_v1.3`](Segmentation_V2_V2_v1.3/) | F1、F2、F3 | 只替换第二个残差细化块。并行 3×3 逐通道卷积使用膨胀率 1 和 2，相加后共享原 BN、ReLU6 和逐点卷积 | 关闭，可选 0.4 | 93,526 | 851,386 | 479.011 |
| [`segmentation_V2_V3`](segmentation_V2_V3/) | F3，可选 S4、F2、F3 | 默认单路 MobileV2C3Head，降采样后串联两个 128→768→128 的 V3 倒残差块。三路模式增加自顶向下 FPN 和拼接融合 | 无 | 1,093,078 | 1,850,938 | 512.352 |
| [`Segmentation_V2_V3_mini`](Segmentation_V2_V3_mini/) | F3 | MiniC3Head，降采样后使用一个 128→368→128 的 5×5 倒残差块和 SE 通道注意力，再做侧向投影、深度可分离细化和分类 | 无 | 239,318 | 997,178 | 427.812 |
| [`Segmentation_V2_V3_train`](Segmentation_V2_V3_train/) | F3 | 与 V3 mini 同为单路 MiniC3Head，默认扩展到 368 通道 | 无 | 239,318 | 997,178 | 427.812 |
| [`Segmentation_LR-ASPP`](Segmentation_LR-ASPP/) | F1、F3 | 原始 LR-ASPP，浅路直接分类，高路先上采样特征再分类 | 无 | 249,924 | 1,007,784 | 472.577 |
| [`Segmentation_V2_LR-ASPP_v1.1`](Segmentation_V2_LR-ASPP_v1.1/) | S4、F3 | 浅路改接 24 通道 stem，高路先分类，再上采样到 S4 | 无 | 243,924 | 1,001,784 | 458.138 |
| [`Segmentation_V2_LR-ASPP_V1.2`](Segmentation_V2_LR-ASPP_V1.2/) | F1、F3 | 维持原版主预测路径，训练时另用高路原始分辨率的类别分数计算辅助损失 | 0.1 | 249,924 | 1,007,784 | 472.577 |
| [`Segmentation_V2_LR-ASPP_V1.2.1`](Segmentation_V2_LR-ASPP_V1.2.1/) | F1、F3 | 浅路均值和最大值生成单通道空间注意力，高路先分类，两路分类偏置合并到浅路 | 无 | 249,792 | 1,007,652 | 453.241 |
| [`Segmentation_V2_LR-ASPP_V1.2.1.1`](Segmentation_V2_LR-ASPP_V1.2.1.1/) | F1、F3 | 保留 V1.2.1 的参数结构，恢复高路辅助监督 | 0.1 | 249,792 | 1,007,652 | 453.241 |
| [`Segmentation_V2_LR-ASPP_V1.2.1.2`](Segmentation_V2_LR-ASPP_V1.2.1.2/) | S4、F1、F2、F3 | H 生成 24 通道语义门控调制 S4。F1 经空间注意力后与 F2 分别投影至 24 通道，相加并上采样后加入 S4。高路先分类 | 0.1 | 248,550 | 1,006,410 | 461.695 |
| [`Segmentation_V2_LR-ASPP_V1.2.2`](Segmentation_V2_LR-ASPP_V1.2.2/) | F1、F3 | 在 V1.2 高路增加 1×1、2×2、4×4 池化，三路分别做 64→128→168 投影，插值求和后残差注入原门控前 | 0.1 | 339,012 | 1,096,872 | 473.200 |
| [`Segmentation_V2_LR-ASPP_V1.2.3`](Segmentation_V2_LR-ASPP_V1.2.3/) | S4、F3 | H 经 64→24 投影和 2×Sigmoid，门值上采样后调制 S4，高路先分类。局部空间注意力默认关闭 | 0.1 | 245,460 | 1,003,320 | 458.531 |
| [`Segmentation_V2_LR-ASPP_V1.2.4`](Segmentation_V2_LR-ASPP_V1.2.4/) | F1、F2、F3 | 三路拼接后经 192→16 投影、3×3 逐通道卷积、16→64 投影，残差加到 F1，再做空间注意力。高路先分类 | 0.1 | 254,224 | 1,012,084 | 457.583 |
| [`Segmentation_V2_LR-ASPP_V1.2.5`](Segmentation_V2_LR-ASPP_V1.2.5/) | F1、F2、F3 | 用 F1 + α×F2 + β×F3 替代卷积融合，α、β 各有 64 个可学习系数。保留浅路空间注意力，高路先分类 | 0.1 | 249,920 | 1,007,780 | 453.241 |
| [`Segmentation_V2_PP-LiteSeg`](Segmentation_V2_PP-LiteSeg/) | F3、C2、C3 | C3 经 SPPM 多尺度池化，两级空间 UAFM 依次融合 C2 和 F3，解码宽度 128→64→32 | 无 | 239,456 | 997,316 | 495.466 |
| [`Segmentation_V2_Bilateral_PFB`](Segmentation_V2_Bilateral_PFB/) | F3 | 局部空间注意力与 F3 池化后的倒残差、通道注意力并行，两路各 32 通道，平滑后拼接并做 64→32 融合 | 无 | 52,810 | 810,670 | 397.982 |
| [`Segmentation_V2_Bilateral_PFB_1.1`](Segmentation_V2_Bilateral_PFB_1.1/) | F3、C2、C3 | C3 经倒残差及投影，两级 PFB 依次融合 C2 和 F3，解码宽度 96→64→48 | 无 | 239,038 | 996,898 | 455.110 |
| [`bilateral1.2.1`](bilateral1.2.1/) | S4、F3、C2、C3 | 双级 PFB 的主预测上采样到 S4，与 24→16→150 的浅层细节分类分数相加 | 无 | 241,854 | 999,714 | 466.513 |
| [`bilateral1.2.2`](bilateral1.2.2/) | S4、F3 | LR-ASPP 浅路加入 Bilateral 空间注意力。高路残差改为 168→544→168，先分类再上采样 | 无 | 241,308 | 999,168 | 458.095 |
| [`bilateral1.2.3`](bilateral1.2.3/) | F3、C2、C3 | 双级 PFB，第一级保留通道注意力，第二级对投影后的 48 通道上下文应用 LR-ASPP 式门控 | 无 | 237,934 | 995,794 | 455.109 |

### 可选结构

- 原始 V2、V2_train 和三个 V2_V2 变体均默认 `--segment-type multilevel`。`--segment-type original` 切换至只用 F3 的 `segment_block`，跳过三路改动。`--aux` 启用 C2 辅助头。
- `segmentation_V2_V3` 的 V2 主干可用 `--head-branches 1` 或 `--head-branches 3`。该目录还保留了其他主干使用的 SimpleHead、FPNHead 和 MobileV3FPNHead。两份 MiniC3 工程只接 F3。
- LR-ASPP 的 V1.2.1、V1.2.1.1、V1.2.1.2、V1.2.4、V1.2.5 可用 `--detail-source fusion3` 替换默认浅路或残差输入。V1.2.1.2 可用 `--no-semantic-guidance` 关闭 S4 语义门控，旧 Guided 权重请用选项 2 提取 backbone。V1.2.3 可用 `--local-attention` 开启局部注意力。
- 四个使用 BilateralPFBHead 的工程可通过 `--context-source` 选择 `context3` 或 `pooled-fusion3`，上下文倒残差块数量默认 1，可选 0、1、2。
