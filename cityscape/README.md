# Cityscapes 精细标注分割

27 个模型共用一份数据。默认从本目录的 `leftImg8bit` 读取 RGB 图片，从 `gtFine` 读取单通道语义标签。数据沿用官方 `train`、`val`、`test` 三个划分。训练使用 `train`，选取最佳 checkpoint 和早停只使用 `val`。测试仅在指定工程中手动运行。数据需从 [Cityscapes](https://www.cityscapes-dataset.com/downloads/) 获取并解压。

## 数据布局

```text
cityscape/
├── leftImg8bit/
│   ├── train/aachen/aachen_000000_000019_leftImg8bit.png
│   ├── val/frankfurt/frankfurt_000000_000294_leftImg8bit.png
│   └── test/berlin/berlin_000000_000019_leftImg8bit.png
├── gtFine/
│   ├── train/aachen/aachen_000000_000019_gtFine_labelIds.png
│   ├── val/frankfurt/frankfurt_000000_000294_gtFine_labelIds.png
│   └── test/berlin/berlin_000000_000019_gtFine_labelIds.png
├── Segmentation_V2_train/
├── Segmentation_V2_V2_v1.2.1/
├── Segmentation_V2_LR-ASPP_V1.2.1.2/
└── ...
```

示例列出部分文件。两个目录使用相同的城市名、序列号和帧号。只有 `gtFine` 时缺少训练图片，需同时解压 `leftImg8bit_trainvaltest.zip`。官方完整划分应有 2,975 张训练图片、500 张验证图片和 1,525 张测试图片。加载器会检查已选图片的标注是否存在及尺寸是否一致。启动后可在控制台核对样本数量，并查看输出目录的 `samples.json`。

## 启动

如果图片和标注已经放在上图位置，从本目录进入任一工程即可启动。请使用与工程依赖兼容的独立环境。

```bash
cd Segmentation_V2_LR-ASPP_V1.2.1.2
python -u main.py
```

如果数据独立于代码，可将 `--data-root` 指向包含两个子目录的根目录、`gtFine` 或 `leftImg8bit`。建议使用绝对路径。以下命令在模型工程内运行。

```bash
python -u main.py --data-root /root/autodl-tmp/cityscape/gtFine
```

| 操作 | 使用场景 |
|---|---|
| 1 | 新实验，先联合训练 backbone 与 head，再加载最佳 backbone，冻结它并训练新 head |
| 2 | 加载匹配的 backbone 权重，可选 ADE20K 整模或独立 backbone，旧分类器不参与训练 |
| 3 | 加载匹配的 19 类完整模型，交互选择训练范围，如 `backbone decode_head` |
| `--resume` | 同工程同配置的断点续训，恢复优化器和学习率计划。省略批大小和进程数时沿用断点的值 |

例如，迁移已有 ADE20K 权重时使用下面的命令。请替换数据和权重路径，确保 backbone 架构及其开关匹配。

```bash
python -u main.py --choice 2 --data-root /root/autodl-tmp/cityscape --checkpoint /path/to/ade20k/pretrain/best_miou.pth
```

- 选项 2 和 3 会新建优化器与学习率计划。使用外部权重时，输出写入当前项目的输出根目录，避免修改权重来源目录。150 类整模与 19 类分类层形状不同，禁止用选项 3 或 `--resume` 跨类别续训。
- 默认种子 42，训练 batch size 为 8，训练和验证分别使用 2 个常驻 worker，验证 batch size 为 1。OMP 和 MKL 各使用一个线程。CUDA 启用锁页内存和非阻塞传输。正式训练前使用独立预览批次统计实际输入和计算量。
- 训练使用等比缩放、同步裁剪、随机水平翻转。默认 RGB 输入为 **512×1024**，`--crop-size` 指定高度，宽度为高度两倍。填充标签使用 255。验证时按短边 512、长边上限 1024 等比缩放图片，将类别分数插值回原始标签尺寸后评估 mIoU 与像素准确率。
- 默认 pipeline 读取完整训练与验证划分。保留各工程原有训练预算，`segmentation_V2` 与 `Segmentation_V2_V3_mini` 默认每阶段 5 轮，其余默认每阶段 100 轮，连续 10 轮验证 mIoU 未提高时早停。显式 `--mode` 的单阶段入口有独立的预算，跑全量时可指定 `--max-train-samples 0 --max-val-samples 0`。
- 显存不足可使用 `--batch-size 4`，也可加上 `--crop-size 256 --val-short-side 256 --val-max-side 512`。做消融对照时固定这些设置。数据加载进程遇到共享内存限制时可用 `--num-workers 0`。

## 独立测试

| 对比模型 | 工程目录 |
|---|---|
| V2_V2 基线 | [Segmentation_V2_train](Segmentation_V2_train/) |
| V2_V2 v1.2.1 | [Segmentation_V2_V2_v1.2.1](Segmentation_V2_V2_v1.2.1/) |
| V2_LR-ASPP V1.2.1.2 | [Segmentation_V2_LR-ASPP_V1.2.1.2](Segmentation_V2_LR-ASPP_V1.2.1.2/) |

进入任一工程，运行 `python -u main.py`，选择 **4**，输入本工程 19 类完整 `best_miou.pth` 或 `last.pth` 路径。V2_V2 基线也兼容原始 `segmentation_V2` 对应结构的 Cityscapes 整模。测试需要训练器保存的模型参数及 `config`，单独的 backbone、ADE20K 的 150 类模型不能直接测试。

从本目录运行以下示例时，请按实际位置修改权重路径和数据根目录。

```bash
cd Segmentation_V2_V2_v1.2.1
python -u main.py --choice 4 --checkpoint runs/cityscape_v2_v2_v1_2_1/run1/pretrain/best_miou.pth --data-root /root/autodl-tmp/cityscape/gtFine
```

`pipeline.py --choice 4` 和 `main.py --mode test` 提供同一测试入口。默认使用工程上一级的数据，支持 `--device`、`--num-workers`、`--output-root`。从权重恢复结构、归一化和验证缩放尺寸，必要时可用 `--val-short-side` 和 `--val-max-side` 指定测试缩放。逐张处理全部 `leftImg8bit/test`，不抽样，不做随机增强，也不修改权重或训练记录。

**公开 test 的语义真值由官方保留。** [Cityscapes 官方说明](https://github.com/mcordts/cityscapesScripts#readme)指出，公开 `gtFine/test` 只提供自车与校正边界等忽略区域。缺少标签或标签全为忽略值时仍能生成预测。只有每张测试图都有至少一个有效标注像素时，才计算本地测试指标。部分标注不会作为整套测试集的成绩。

每次测试在工程的输出根目录下新建 `test/`、`test_2/` 等独立目录。

| 输出文件 | 用途 |
|---|---|
| `predictions/<城市>/*_pred.png` | 先将 19 通道类别分数插值到原图尺寸，再取最大值并将 trainId 反映射为官方 labelId，保存单通道 8 位 PNG |
| `submission.zip` | 只收录本次预测 PNG，供自行提交至官方评测服务器。代码不上传图片。正式提交前请核对是否有 1,525 张预测 |
| `test_metrics.json` | 记录 checkpoint、样本数量、缺失与全忽略数量。完整标注时提供 `test_miou`、`test_accuracy` 和 `class_iou`，为 0–1 比例。无完整标注时指标为 `null` |

## 19 类标签

按 [官方标签定义](https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py) 转换 `*_gtFine_labelIds.png`。如果同一帧存在 `*_gtFine_labelTrainIds.png`，优先使用该文件并直接保留 0–18 与 255。其余合法原始 void 类和 255 均在损失与指标中忽略。原始 0 属于 void，转换后的 0 对应道路。加载器不使用彩色可视化、实例 ID 或多边形 JSON。

| trainId | labelId | 类别 |
|---:|---:|---|
| 0 | 7 | road |
| 1 | 8 | sidewalk |
| 2 | 11 | building |
| 3 | 12 | wall |
| 4 | 13 | fence |
| 5 | 17 | pole |
| 6 | 19 | traffic light |
| 7 | 20 | traffic sign |
| 8 | 21 | vegetation |
| 9 | 22 | terrain |
| 10 | 23 | sky |
| 11 | 24 | person |
| 12 | 25 | rider |
| 13 | 26 | car |
| 14 | 27 | truck |
| 15 | 28 | bus |
| 16 | 31 | train |
| 17 | 32 | motorcycle |
| 18 | 33 | bicycle |

## 分割头与开销

输入为一张 512×1024 RGB 图片。默认 V2 主干的 F1、F2、F3 均为 64×64×128，S4 为 24×128×256，C2、C3 分别为 64×32×64、64×16×32。H 是 F3 平均池化后的 64×32×64 特征。尺寸按通道、高、宽排列。

下表取自各工程默认的 `profile_model.py` CPU 前向统计。MACs 按每张图的百万次乘加计，包含卷积、线性层和注意力矩阵乘法，省略池化、插值、归一化、逐元素运算及反向传播。辅助 CE 列给出额外损失的权重。不同头的原生输出分辨率不同，训练和验证会按标签尺寸对齐。数字用于比较结构开销，不能直接预测训练速度或精度。

| 工程 | 主干特征 | 分割头结构 | 辅助 CE | Head 参数 | 全网参数 | 全网 MACs (M) |
|---|---|---|---|---:|---:|---:|
| [`segmentation_V2`](segmentation_V2/) | F1、F2、F3 | V2 三路 `segment_block2`，各投影到 32 通道，拼接后 96→128 融合，两个深度可分离残差块，再细化分类 | 关闭，可选 0.4 | 75,475 | 833,335 | 3,669.000 |
| [`Segmentation_V2_train`](Segmentation_V2_train/) | F1、F2、F3 | 与原始 V2 三路头相同 | 关闭，可选 0.4 | 75,475 | 833,335 | 3,669.000 |
| [`Segmentation_V2_V2_v1.1`](Segmentation_V2_V2_v1.1/) | F1、F2、F3 | 各投影取通道均值与最大值，3×3 卷积 6→3，三路 Softmax × 3，先逐像素加权再拼接 | 关闭，可选 0.4 | 75,637 | 833,497 | 3,670.327 |
| [`Segmentation_V2_V2_v1.2`](Segmentation_V2_V2_v1.2/) | F1、F2、F3、C2 | C2 池化至 1×1、2×2、4×4，共享 64→16→256 投影，插值取平均，生成 128 通道门值和偏置调制融合特征 | 关闭，可选 0.4 | 80,595 | 838,455 | 3,669.108 |
| [`Segmentation_V2_V2_v1.3`](Segmentation_V2_V2_v1.3/) | F1、F2、F3 | 只替换第二个残差细化块。并行 3×3 逐通道卷积使用膨胀率 1 和 2，相加后共享原 BN、ReLU6 和逐点卷积 | 关闭，可选 0.4 | 76,627 | 834,487 | 3,678.437 |
| [`Segmentation_V2_V2_v1.1.1`](Segmentation_V2_V2_v1.1.1/) | F1、F2、F3、S4 | 逐像素加权三路投影后拼接。三路各 64 通道，融合到 200 通道，增加门控 S4 分支 | 关闭，可选 0.4 | 188,773 | 946,633 | 4,603.429 |
| [`Segmentation_V2_V2_v1.2.1`](Segmentation_V2_V2_v1.2.1/) | F1、F2、F3、S4、C2 | 融合后用多尺度 C2 生成 200 通道门值和偏置。三路各 64 通道，融合到 200 通道，增加门控 S4 分支 | 关闭，可选 0.4 | 196,035 | 953,895 | 4,602.258 |
| [`Segmentation_V2_V2_v1.3.1`](Segmentation_V2_V2_v1.3.1/) | F1、F2、F3、S4 | 第二个残差块并联膨胀率 1 和 2 的逐通道卷积。三路各 64 通道，融合到 200 通道，增加门控 S4 分支 | 关闭，可选 0.4 | 190,411 | 948,271 | 4,616.847 |
| [`segmentation_V2_V3`](segmentation_V2_V3/) | F3，可选 S4、F2、F3 | 默认单路 MobileV2C3Head，降采样后串联两个 128→768→128 的 V3 倒残差块。三路模式增加自顶向下 FPN 和拼接融合 | 无 | 1,076,179 | 1,834,039 | 4,044.063 |
| [`Segmentation_V2_V3_mini`](Segmentation_V2_V3_mini/) | F3 | MiniC3Head，降采样后使用一个 128→368→128 的 5×5 倒残差块和 SE 通道注意力，再做侧向投影、深度可分离细化和分类 | 无 | 222,419 | 980,279 | 3,371.374 |
| [`Segmentation_V2_V3_train`](Segmentation_V2_V3_train/) | F3 | 与 V3 mini 同为单路 MiniC3Head，默认扩展到 368 通道 | 无 | 222,419 | 980,279 | 3,371.374 |
| [`Segmentation_LR-ASPP`](Segmentation_LR-ASPP/) | F1、F3 | 原始 LR-ASPP，浅路直接分类，高路先上采样特征再分类 | 无 | 219,270 | 977,130 | 3,515.280 |
| [`Segmentation_V2_LR-ASPP_v1.1`](Segmentation_V2_LR-ASPP_v1.1/) | S4、F3 | 浅路改接 24 通道 stem，高路先分类，再上采样到 S4 | 无 | 218,510 | 976,370 | 3,500.649 |
| [`Segmentation_V2_LR-ASPP_V1.2`](Segmentation_V2_LR-ASPP_V1.2/) | F1、F3 | 维持原版主预测路径，训练时另用高路原始分辨率的类别分数计算辅助损失 | 0.1 | 219,270 | 977,130 | 3,515.280 |
| [`Segmentation_V2_LR-ASPP_V1.2.1`](Segmentation_V2_LR-ASPP_V1.2.1/) | F1、F3 | 浅路均值和最大值生成单通道空间注意力，高路先分类，两路分类偏置合并到浅路 | 无 | 219,269 | 977,129 | 3,495.816 |
| [`Segmentation_V2_LR-ASPP_V1.2.1.1`](Segmentation_V2_LR-ASPP_V1.2.1.1/) | F1、F3 | 保留 V1.2.1 的参数结构，恢复高路辅助监督 | 0.1 | 219,269 | 977,129 | 3,495.816 |
| [`Segmentation_V2_LR-ASPP_V1.2.1.2`](Segmentation_V2_LR-ASPP_V1.2.1.2/) | S4、F1、F2、F3 | H 生成 24 通道语义门控调制 S4。F1 经空间注意力后与 F2 分别投影至 24 通道，相加并上采样后加入 S4。高路先分类 | 0.1 | 223,136 | 980,996 | 3,529.108 |
| [`Segmentation_V2_LR-ASPP_V1.2.2`](Segmentation_V2_LR-ASPP_V1.2.2/) | F1、F3 | 在 V1.2 高路增加 1×1、2×2、4×4 池化，三路分别做 64→128→168 投影，插值求和后残差注入原门控前 | 0.1 | 308,358 | 1,066,218 | 3,515.903 |
| [`Segmentation_V2_LR-ASPP_V1.2.3`](Segmentation_V2_LR-ASPP_V1.2.3/) | S4、F3 | H 经 64→24 投影和 2×Sigmoid，门值上采样后调制 S4，高路先分类。局部空间注意力默认关闭 | 0.1 | 220,046 | 977,906 | 3,503.795 |
| [`Segmentation_V2_LR-ASPP_V1.2.4`](Segmentation_V2_LR-ASPP_V1.2.4/) | F1、F2、F3 | 三路拼接后经 192→16 投影、3×3 逐通道卷积、16→64 投影，残差加到 F1，再做空间注意力。高路先分类 | 0.1 | 223,701 | 981,561 | 3,530.550 |
| [`Segmentation_V2_LR-ASPP_V1.2.5`](Segmentation_V2_LR-ASPP_V1.2.5/) | F1、F2、F3 | 用 F1 + α×F2 + β×F3 替代卷积融合，α、β 各有 64 个可学习系数。保留浅路空间注意力，高路先分类 | 0.1 | 219,397 | 977,257 | 3,495.816 |
| [`Segmentation_V2_PP-LiteSeg`](Segmentation_V2_PP-LiteSeg/) | F3、C2、C3 | C3 经 SPPM 多尺度池化，两级空间 UAFM 依次融合 C2 和 F3，解码宽度 128→64→32 | 无 | 235,264 | 993,124 | 3,912.951 |
| [`Segmentation_V2_Bilateral_PFB`](Segmentation_V2_Bilateral_PFB/) | F3 | 局部空间注意力与 F3 池化后的倒残差、通道注意力并行，两路各 32 通道，平滑后拼接并做 64→32 融合 | 无 | 48,487 | 806,347 | 3,133.198 |
| [`Segmentation_V2_Bilateral_PFB_1.1`](Segmentation_V2_Bilateral_PFB_1.1/) | F3、C2、C3 | C3 经倒残差及投影，两级 PFB 依次融合 C2 和 F3，解码宽度 96→64→48 | 无 | 232,619 | 990,479 | 3,572.991 |
| [`bilateral1.2.1`](bilateral1.2.1/) | S4、F3、C2、C3 | 双级 PFB 的主预测上采样到 S4，与 24→16→19 的浅层细节分类分数相加 | 无 | 233,339 | 991,199 | 3,595.535 |
| [`bilateral1.2.2`](bilateral1.2.2/) | S4、F3 | LR-ASPP 浅路加入 Bilateral 空间注意力。高路残差改为 168→544→168，先分类再上采样 | 无 | 215,894 | 973,754 | 3,500.305 |
| [`bilateral1.2.3`](bilateral1.2.3/) | F3、C2、C3 | 双级 PFB，第一级保留通道注意力，第二级对投影后的 48 通道上下文应用 LR-ASPP 式门控 | 无 | 231,515 | 989,375 | 3,572.990 |

### 可选结构


- V2_V2 v1.1.1、v1.2.1 和 v1.3.1 沿用对应的三路机制。可用 `--no-s4` 关闭细节分支，或加上 `--projection-width 32 --head-width 128` 恢复原宽度。三个工程都按全网参数执行 1,000,000 上限检查。
- 原始 V2、V2_train 和三个 V2_V2 变体均默认 `--segment-type multilevel`。`--segment-type original` 切换至只用 F3 的 `segment_block`，跳过三路改动。`--aux` 启用 C2 辅助头。
- `segmentation_V2_V3` 的 V2 主干可用 `--head-branches 1` 或 `--head-branches 3`。该目录还保留了其他主干使用的 SimpleHead、FPNHead 和 MobileV3FPNHead。两份 MiniC3 工程只接 F3。
- LR-ASPP 的 V1.2.1、V1.2.1.1、V1.2.1.2、V1.2.4、V1.2.5 可用 `--detail-source fusion3` 替换默认浅路或残差输入。V1.2.1.2 可用 `--no-semantic-guidance` 关闭 S4 语义门控，迁移 ADE20K 权重请用选项 2 提取 backbone。V1.2.3 可用 `--local-attention` 开启局部注意力。
- 四个使用 BilateralPFBHead 的工程可通过 `--context-source` 选择 `context3` 或 `pooled-fusion3`，上下文倒残差块数量默认 1，可选 0、1、2。
