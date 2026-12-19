# Cityscapes V2_LR-ASPP_v1.2.1.2 部署验证

本目录可独立运行，兼容原工程 `cityscape/Segmentation_V2_LR-ASPP_V1.2.1.2` 默认的 S4 语义门控、F1 空间注意力与 F2 残差投影头的完整 19 类 FP32 checkpoint。仅执行推理、对照评估和可选导出。不会下载权重、启动训练、修改 checkpoint 或自动安装依赖。

## 集中设置实验参数

直接编辑与 `main.py` 同级的 [config.py](config.py)。保存后重新运行 `python -u main.py` 即可。下面是 Windows 下的示例，请按实际数据和对应 19 类权重的位置填写。

```python
data_root = "F:/Segmentation_Project/cityscape/gtFine"
checkpoint = "F:/Segmentation_Project/Segmentation_V2_LR-ASPP_V1.2.1.2/runs/cityscape_lr_aspp_v1_2_1_guided/run1/pretrain/best_miou.pth"
output_root = "runs/cityscape"
split = "val"
device = "auto"
compare = True
```

只需填写想固定的项目。数据和权重路径留空时，程序会询问缺少的路径。设置好两个路径后，保留 `split = ""` 可继续使用原菜单。设为 `"val"` 或 `"test"` 则直接运行相应划分。

| 配置项 | 用法 |
|---|---|
| `data_root` | 数据根目录或其下的 `gtFine`、`leftImg8bit` |
| `checkpoint` | V2_LR-ASPP_v1.2.1.2 完整 .pth |
| `output_root` | 结果根目录，程序自动创建 `val/runN` 或 `test/runN` |
| `device` | `"auto"`、`"cuda"`、`"cpu"`，auto 优先使用 CUDA |
| `compare` | `True` 开启同权重 FP32 对照，`False` 关闭。`None` 仅在菜单选 1 时自动开启 |
| `val_short_side`、`val_max_side` | 默认为 `None`，分别继承权重中的验证短边与长边上限。覆盖时保持宽高比，两条路径共用同一尺寸，HEF 输入形状须匹配 |
| `export_onnx`、`hef` | 导出 ONNX 或指定 HEF 路径，两种模式互斥，默认均关闭 |
| `omp_num_threads`、`mkl_num_threads` | 进程默认线程数，已有同名环境变量优先 |

配置文件中的相对路径以 `config.py` 所在目录为基准，包括从 PyCharm 启动时。命令行和交互输入的相对路径以终端当前目录为基准。命令行参数仅覆盖本次运行。例如 `python -u main.py --split test --no-compare --pytorch-only` 会沿用已配置的路径，但关闭对照、ONNX 导出和 HEF 运行。也可使用 `--val-short-side` 与 `--val-max-side` 临时调整验证分辨率。

## 首次交互运行

在本目录下打开终端，使用已能运行原项目的 Python 环境。Python 3.10+，建议使用已有的 CUDA 版 PyTorch。首次新建环境时先按设备安装 PyTorch，再手动运行 `python -m pip install -r requirements.txt`。

```powershell
python -u main.py
```

- 选 **1** 在 val 上计算指标，同时对比原始 FP32 计算路径。建议先选这一项。
- 选 **2** 在 test 上导出预测和官方提交包。直接回车选择此项。
- 按提示输入完整 `best_miou.pth` 路径和数据根目录。已在配置文件填写的路径会自动跳过。Windows 盘符请写成 `D:/...`。

本目录的 `v2_npu/model.py` 同时包含 backbone、分割头和原始 FP32 参考路径。只需本目录、数据和对应的完整 `V2_LR-ASPP_v1.2.1.2` 权重，可以单独运行，无需迁移训练工程。加载使用 `weights_only=True` 并严格检查推理参数。请使用可信的 19 类完整模型，包含 backbone 和分割头。仅 backbone、ADE20K 或其他架构的权重无法加载。

## PowerShell 命令

将第一行替换为自己的 V2_LR-ASPP_v1.2.1.2 权重位置。以下数据目录为示例。

```powershell
$ckpt = "D:/Segmentation_Project/Segmentation_V2_LR-ASPP_V1.2.1.2/runs/cityscape_lr_aspp_v1_2_1_guided/run1/pretrain/best_miou.pth"
$data = "D:/Segmentation_Project/cityscape"
python -u main.py --checkpoint "$ckpt" --data-root "$data" --split val --compare --device cuda
```

命令行提供了数据或权重路径且省略 `--split` 时，优先采用配置中的划分，未设置则使用 test。显式指定 cuda 时如 CUDA 不可用将直接报错。

```powershell
python -u main.py --checkpoint "$ckpt" --data-root "$data" --split test
```

每次运行只读取所选 split，使用其全部图片。目录按 Cityscapes 官方结构组织。

```text
cityscape/
  leftImg8bit/{val,test}/<city>/*_leftImg8bit.png
  gtFine/{val,test}/<city>/*_gtFine_labelIds.png
```

支持 `*_gtFine_labelTrainIds.png`，两种编码同时存在时优先使用后者。val 必须提供对应标注。公开 test 通常只有忽略区域或缺少标注。

## 输出与分数

默认在本项目 `runs/cityscape/<split>/runN/` 下创建新目录，也可以指定 `--output-root`。不会覆盖已有实验。

| 文件 | 内容 |
|---|---|
| `val_metrics.json` 或 `test_metrics.json` | 设备、权重、输入分辨率、图片数、有效像素、mIoU、像素准确率和逐类 IoU |
| `predictions/<city>/*_pred.png` | 原图分辨率的单通道官方 labelId |
| `submission.zip` | 只在 test 全部推理成功后生成，供提交官方服务器 |
| `v2_cityscapes.onnx` | 仅在启用 `--export-onnx` 并通过检查后生成 |

`--compare` 使用同一份 checkpoint 和相同输入，额外计算原始 FP32 路径。原始分数记录在 `comparison.reference_fp32.miou`，验证时的部署分数记录在 `val_miou`。JSON 中的 mIoU、准确率和预测一致率为 0 到 1 的比例，`comparison.miou_delta_pp` 为部署版减同架构原版的 mIoU 百分点差。最大绝对误差在步幅 4 的特征图上对比两路 logits。预测一致率按恢复至原图后的全部像素统计，包括无真值区域。两路均关闭混合精度，分数可能与原训练日志中的 AMP 验证略有不同。

没有完整有效标注时，`status` 为 `predictions_only`，精度字段为 `null`。可以查看两路预测一致率，不能根据它推断真实准确率。[官方 test 说明](https://github.com/mcordts/cityscapesScripts/blob/master/README.md#L45)

## ONNX 与 Hailo

以下命令导出固定尺寸的 FP32 ONNX，同时执行正常的 PyTorch 验证。首张实际图片会通过 ONNX checker 和 ONNX Runtime CPU 数值对照，`onnx` 字段记录算子数与首图误差。整套分数来自 PyTorch。

```powershell
python -m pip install -r requirements-onnx.txt
python -u main.py --checkpoint "$ckpt" --data-root "$data" --split val --compare --export-onnx
```

| 接口 | 默认设置 |
|---|---|
| 输入 rgb | NCHW，FP32，1×3×512×1024，已做 RGB 归一化 |
| 输出 scores_s4 | NCHW，FP32，1×19×128×256，未做 softmax 或 argmax |
| 导出方式 | opset 18，静态 batch 1，按第一张图预处理后的尺寸固定 |
| 主机后处理 | 从步幅 4 的 FP32 分数直接双线性恢复到原图尺寸，最后 argmax |

使用 checkpoint 中的验证缩放与 mean/std。裸 state_dict 采用默认的短边 512、长边上限 1024、mean=(0.485, 0.456, 0.406)、std=(0.229, 0.224, 0.225)。若实际训练使用非默认参数，请优先使用包含 config 的完整 checkpoint。同一运行中的缩放后输入尺寸必须一致。

## 部署图的调整

加载权重后按固定输入尺寸预计算 24 张位置编码表，按行列分别合并 Q/K/V 的空间 Softmax，保留 6 个轴向注意力模块。移除 Fusion1 同尺寸插值，保留 Fusion2、Fusion3 的双线性插值和原始 `align_corners=False`。图输出步幅 4 的类别分数，主机按上表恢复到原图，再执行 argmax。

F3 平均池化后产生高层输入。保留 168→552→168 的残差细化、通道门控、高层先分类再上采样和 S4 语义引导。默认输入下，高层特征为 32×64，原模型通道门控的池化窗口只覆盖左侧 32×49。保留这个窗口，直接广播 1×1 的门控。更大输入产生多格门控时，继续按原步长池化并双线性插值。

F1 的均值和最大值仍从全部 64 个通道计算。由于空间掩码在通道间共享且 F1 投影没有偏置，部署时可先执行 64→24 投影，再施加掩码，减少逐元素乘法。与 F2 投影相加后双线性上采样，和门控后的 S4 相加，再做浅层分类。

整网保留 980,996 个参数。在 512×1024 输入下，本次静态 ONNX 检查得到 5 个 Resize、24 个 Softmax 和 24 个 MatMul。导出器版本和输入尺寸可能影响算子统计，详见报告的 `onnx.operators`。

## 实机运行

**Hailo 实机测试**需要先用目标芯片匹配的 Dataflow Compiler 解析、校准并编译为 HEF。使用与导出相同的归一化 RGB 分布从训练集准备校准输入，避免在编译脚本重复归一化。需保持单输入、单输出、19 通道步幅 4 分数。请确认实际编译器支持该图中的动态特征矩阵乘法、归约与 Softmax。ONNX 通过检查不能保证已可生成 HEF。

安装与设备、驱动匹配的 HailoRT Python 接口 `hailo_platform` 后执行以下命令。

```powershell
python -u main.py --checkpoint "$ckpt" --data-root "$data" --split val --hef "D:/models/V2_LR-ASPP_v1.2.1.2.hef" --compare
```

`--hef` 使用 HailoRT 的 VDevice 和 InferModel 进行板端推理。主机缓冲区使用 HWC FP32，由 HailoRT 负责量化边界转换。HEF 自带的模型参数决定设备输出，.pth 用于读取预处理设置和构建对照模型。请使用从同一份权重编译的 HEF。程序检查端口数量和形状，无法根据端口验证参数来源。缺少硬件或运行库时会报错，不会回退成模拟的板端结果。未提供 HEF 时使用 CPU 或 GPU 上的 FP32 部署计算路径，无法由此测得 INT8 精度和芯片速度。

## 回归测试

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q tests
```

测试使用合成数据与临时权重。完整仓库下还会直接导入对应的 Cityscapes 训练工程进行数值对照，单独下载时跳过该项。HailoRT 测试使用模拟接口检查缓冲区、尺寸与计分逻辑。实际编译和板端性能需要另行验证。
