# NPU 部署验证

## ADE20K

三个 ADE20K 独立工程的目录名与 Cityscapes 一致。进入对应文件夹，设置 `config.py` 中的完整 150 类权重和数据路径后，运行 `python -u main.py`。选 1 对比原始验证、固定输入原模型和部署路径的 mIoU。

| 独立目录 | 对应的 ADE20K 训练工程 | 部署分数形状（输入 256 × 256） |
|---|---|---|
| [V2_V2](ADE20K/V2_V2/) | `Segmentation_V2_train` | 1 × 150 × 32 × 32 |
| [V2_V2_v1.2.1_npu](ADE20K/V2_V2_v1.2.1_npu/) | `Segmentation_V2_V2_v1.2.1` | 1 × 150 × 64 × 64 |
| [V2_LR-ASPP_v1.2.1.2_npu](ADE20K/V2_LR-ASPP_v1.2.1.2_npu/) | `Segmentation_V2_LR-ASPP_V1.2.1.2` | 1 × 150 × 64 × 64 |

[ADE20K 统一入口](ADE20K/) 继续支持自动识别这三个分割头。

## Cityscapes

下列 Cityscapes 工程都可以单独下载，均使用各自模型的完整 19 类 FP32 checkpoint。运行 `python -u main.py` 后选 1 即可用同一份权重在 val 上对照原始路径和部署路径。

| 工程 | 分割头 | 默认部署图输出（NCHW） |
|---|---|---|
| [V2_V2](cityscape/V2_V2/) | 原版三路融合 | 1×19×64×128 |
| [V2_V2_v1.2.1_npu](cityscape/V2_V2_v1.2.1_npu/) | 多尺度语义注入与 S4 细节 | 1×19×128×256 |
| [V2_LR-ASPP_v1.2.1.2_npu](cityscape/V2_LR-ASPP_v1.2.1.2_npu/) | S4 语义门控、F1 空间注意力与 F2 残差 | 1×19×128×256 |

各目录的 `config.py` 集中设置数据、权重、输出和设备。默认在 GPU 或 CPU 上验证部署图，可选导出静态 ONNX。Hailo 实机运行还需要与模型和目标芯片匹配的 HEF、驱动及 HailoRT。

训练工程、checkpoint 和数据划分保持原样。此目录没有训练入口。

## 评估口径

- Cityscapes 本地精度对比使用完整的 500 张 val。公开 test 的 1,525 张图用于导出官方提交文件。没有完整真值时仍可比较原版与部署版预测的一致率。
- ADE20K 本地评估使用官方 validation 的 2,000 张图片。固定画布默认 256 × 256，报告分别量化缩放补边的影响和同一输入下的部署差异。选项 2 仅用于另备的测试图片。
- 校准样本只从训练集抽取，保留样本清单。已用于早停和选权重的 validation 成绩应明确标为验证结果，独立泛化结论需要另行保留从未参与训练或选模的有标注样本。
