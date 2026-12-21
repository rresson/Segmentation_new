# ADE20K · V2 模型部署验证

## 按模型选择独立工程

以下三个文件夹与 `npu optimization/cityscape/` 的同名目录一一对应。单独下载所需文件夹，进入该目录后编辑其 `config.py` 并运行 `python -u main.py`。每个入口只接受对应模型的完整 150 类 checkpoint，默认将结果写到本目录的 `runs/ade20k/`。

| 独立目录 | 对应的 ADE20K 训练工程 | 部署分数形状（输入 256 × 256） |
|---|---|---|
| [V2_V2](V2_V2/) | `Segmentation_V2_train` | 1 × 150 × 32 × 32 |
| [V2_V2_v1.2.1_npu](V2_V2_v1.2.1_npu/) | `Segmentation_V2_V2_v1.2.1` | 1 × 150 × 64 × 64 |
| [V2_LR-ASPP_v1.2.1.2_npu](V2_LR-ASPP_v1.2.1.2_npu/) | `Segmentation_V2_LR-ASPP_V1.2.1.2` | 1 × 150 × 64 × 64 |

## 兼容原统一入口

下面的说明适用于本层的 `main.py`。可沿用原配置和命令，运行时不依赖上述子文件夹。只需下载本目录，准备数据和对应模型的**完整 150 类 checkpoint**。运行时按分类器形状识别模型，再严格检查推理参数名、尺寸和配置。无需迁移训练工程，无需填写历史 mIoU。

| 支持的 ADE20K 训练工程 | 自动识别的模型 | 推理参数 | 默认导出分数形状 NCHW |
|---|---|---:|---|
| `Segmentation_V2_train` 默认三路头 | `V2_V2` | 850,234 | 1 × 150 × 32 × 32 |
| `Segmentation_V2_V2_v1.2.1` | `V2_V2_v1.2.1` | 983,370 | 1 × 150 × 64 × 64 |
| `Segmentation_V2_LR-ASPP_V1.2.1.2` | `V2_LR-ASPP_v1.2.1.2` | 1,006,410 | 1 × 150 × 64 × 64 |

使用默认 V2 backbone、原始轴向注意力、可学习压缩及增强 Fusion。第三个模型使用 S4 语义门控、F1 空间注意力与 F2 残差投影。仅 backbone、Cityscapes 19 类、其他分割头或改变上述结构的消融权重无法直接使用。支持 `model`、`model_state_dict`、`state_dict`、裸参数字典及 `module.` 前缀。只加载可信权重。程序使用 `weights_only=True`，忽略仅训练时的辅助分类器，不恢复优化器，不修改 checkpoint。

## 第一次运行

可沿用已有的 Python 3.10+、PyTorch 2.9+ 训练环境。新环境请先安装与设备匹配的 PyTorch，随后执行 `python -m pip install -r requirements.txt`。入口不会自动安装、卸载或替换环境中的包。

在本目录运行以下命令，选择 **1** 或直接回车。输入完整的 `best_miou.pth` 路径和 `ADEChallengeData2016` 根目录。

```powershell
python -u main.py
```

也可以在 [config.py](config.py) 中固定路径和选项，再通过 PyCharm 运行 `main.py`。以下为示例路径，实际 run 号和阶段按权重位置填写。

```python
data_root = "F:/Segmentation_Project/ADEChallengeData2016"
checkpoint = "F:/Segmentation_Project/Segmentation_V2_V2_v1.2.1/runs/ade20k_v2_v2_v1_2_1/run4/custom/best_miou.pth"
output_root = "runs/ade20k"
split = "val"
device = "auto"
compare = True
input_height = 256
input_width = 256
max_samples = 0
```

- `config.py` 的相对路径以配置文件所在目录为准。终端参数、交互输入的相对路径以当前工作目录为准。命令行仅覆盖本次设置。
- `split = ""` 保留菜单。配置为 `"val"` 时自动验证，`"test"` 时读取额外测试集。通过命令行提供路径且未指定划分时，采用配置划分或默认 val。
- `device = "auto"` 优先 CUDA，无法使用 CUDA 时选 CPU。若要确认 GPU 可用，显式加 `--device cuda`，不可用时程序会报错。`host` 表示 PyTorch 与后处理设备，`backend` 表示推理后端。
- 默认验证整个本地划分，忽略训练时的子集上限。运行 `python -u main.py --split val --max-samples 5` 可快速检查。正数上限使用与原验证代码相同的 `seed + 10000` 抽样规则，报告目录的 `images.txt` 列出实际处理顺序。
- `compare = None` 时 val 默认打开对照，test 默认关闭。单次可用 `--compare` 或 `--no-compare` 覆盖。对照需要额外计算原始路径。

## 数据与评分

```text
ADEChallengeData2016/
  images/validation/ADE_val_00000001.jpg
  annotations/validation/ADE_val_00000001.png
```

1. **本地评估选 validation**。使用官方 2,000 张验证图时，保留原图尺寸的单通道标签。类别 1～150 映射为 0～149，0 与 255 忽略。按整套有效像素累计混淆矩阵，汇总 mIoU、像素准确率和各类 IoU。缺失对应标注会报错。若使用这套图选过训练权重，应将成绩标为验证集结果。
2. **选项 2 仅用于另备的测试图片**。读取 `images/testing/` 或 `images/test/` 下的 JPG、JPEG、PNG，按相同子目录名在 `annotations/` 中查找同名 PNG。标注不完整或有全忽略标注时，只导出预测，报告标记 `predictions_only`，准确率和 mIoU 为 `null`。不会从训练集拆分图片或把 validation 当作 test。

每次运行新建 `runs/ade20k/val/runN/` 或 `runs/ade20k/test/runN/`。输出包含 `images.txt`、`predictions/<原文件名>.png` 和 `val_metrics.json` 或 `test_metrics.json`。预测 PNG 与原图同尺寸，保存 1～150 的类别索引。报告中的逐类 IoU 也使用 1～150 编号。

## 如何判断部署影响

默认输入画布为 **256 × 256**，可在配置中更改高宽，或使用 `--input-height 256 --input-width 512`。验证对照使用同一批图片、同一 checkpoint 和原始分辨率的标签。mIoU、准确率、一致率均为 0～1 比例，带 `_pp` 的差值为百分点。

| 路径 | 验证报告字段 | 计算方法 |
|---|---|---|
| A 原始模型 FP32 | `comparison.native_fp32.miou` | 原训练工程的按比例验证缩放，默认短边 256、长边最多 512 |
| B 固定输入原始模型 FP32 | `comparison.reference_fp32.miou` | 用与部署完全相同的固定画布重新计算 |
| C 部署路径 | `val_miou` | PyTorch 优化图，或指定 HEF 的 HailoRT 输出 |
| 固定输入影响 | `comparison.preprocessing_delta_pp` | 100 × (B − A) |
| 同输入部署影响 | `comparison.miou_delta_pp` | 100 × (C − B) |
| 总变化 | `comparison.total_delta_pp` | 100 × (C − A) |

A 使用 checkpoint 的 `val_short_side`、`val_max_side` 和 RGB mean/std，缺省时采用原工程默认值。两条固定输入路径在原缩放尺寸超出画布时进一步等比例缩小，从原图一次插值，在右侧和下侧补归一化后的零。若 B 明显低于 A，优先测试更大的画布。使用新尺寸运行 HEF 需要重新编译。

两种 V2_V2 头将低分辨率类别分数双线性恢复至网络输入尺寸，再裁去填充并恢复到标签尺寸。LR-ASPP 在步幅 4 的网格上保留有效区域，按原模型直接恢复到标签尺寸。均使用 `align_corners=False`，先插值分数再取 argmax。大图分块处理类别以控制内存占用，类别相同时取最小索引。

`comparison.pixel_agreement_all_pixels` 与 `different_pixels` 对比 B 和 C 的全部输出像素，含忽略区。最大分数误差按模型记录为 `max_abs_error_at_input_size` 或 `max_abs_error_at_stride4`。FP32 重排可能在分数几乎并列时改变个别像素。训练日志如使用 AMP 或不同图片子集，可能与 A 有差异。

## 静态 ONNX 与 Hailo

固定尺寸部署图预计算位置编码，合并同轴 Q/K/V 的 Softmax，移除 Fusion1 同尺寸插值，保留 Fusion2、Fusion3 的双线性插值和可学习注意力。宽头在小通道数下对齐多尺度特征，再执行共享的线性通道扩展。LR-ASPP 对单格门控使用广播，保留训练时的池化窗口。

配置好路径后可执行以下命令。

```powershell
python -m pip install -r requirements-onnx.txt
python -u main.py --split val --compare --export-onnx --max-samples 5
```

导出静态 batch 1、opset 18 的 `<模型名>_ade20k.onnx`。输入 `rgb` 为已归一化 NCHW FP32，输出 `scores_s8` 或 `scores_s4` 为 150 通道类别分数。首张图片使用 ONNX checker 和 ONNX Runtime CPU 检查，算子数及误差写入 `onnx`。该命令的整套精度来自 PyTorch FP32。

Hailo 实机需要匹配芯片的 Dataflow Compiler、HEF、驱动和 HailoRT Python 包。请用训练集按同一缩放、补边和归一化方式准备校准样本，避免重复归一化。保留单 RGB 输入和单分数输出，检查目标编译器对矩阵乘法、Softmax 及归约的支持。端口尺寸相同的模型也可能使用不同权重，请确认 HEF 和 .pth 来自同一模型。

```powershell
python -u main.py --split val --compare --hef "F:/models/v2_ade20k.hef"
```

HailoRT 主机使用 HWC FP32 缓冲区，芯片实际计算精度由 HEF 决定。无 HEF 时的 PyTorch FP32 结果无法代表 INT8 精度或板端速度。导出 ONNX 和运行 HEF 互斥，可用 `--pytorch-only` 临时关闭配置中的两项。

## 回归测试

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q tests
```

测试使用合成图片和临时权重。完整仓库中会对照三个训练工程的前向输出和验证指标，单独下载时自动跳过这些跨工程用例。HailoRT 接口测试采用模拟缓冲区。实际编译及板端精度需另行验证。
