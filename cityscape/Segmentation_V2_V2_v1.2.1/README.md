# Segmentation_V2_V2_v1.2.1 · Cityscapes

**主干特征**　F1、F2、F3、S4、C2

融合后用多尺度 C2 生成 200 通道门值和偏置。三路各 64 通道，融合到 200 通道，增加门控 S4 分支。辅助 CE 默认关闭，启用后权重为 0.4。

| 默认配置 | 数值 |
|---|---|
| RGB 输入（高 × 宽） | 512 × 1024 |
| 原生主输出（类别 × 高 × 宽） | 19 × 512 × 1024 |
| 分割头参数 | 196,035 |
| 全网参数 | 953,895 |
| 单图全网 MACs | 4,602.258 M |
| 实验输出根目录 | `runs/cityscape_v2_v2_v1_2_1/` |

## 运行

在本工程目录中执行。默认从上一级的 `leftImg8bit/{train,val}/<城市>/` 读取图片，按帧名匹配 `gtFine/{train,val}/<城市>/` 下的 `*_gtFine_labelIds.png` 或 `*_gtFine_labelTrainIds.png`。训练使用 19 个类别，忽略 255。验证时在原标注分辨率上计算指标。

```bash
python -u main.py
```

数据在其他目录时可以直接指定 `gtFine` 的绝对路径。它的同级目录必须有 `leftImg8bit`。

```bash
python -u main.py --data-root /root/autodl-tmp/cityscape/gtFine
```

选项 1 联合训练后再训练分割头。选项 2 可从兼容的 ADE20K 权重提取并冻结 backbone，训练新的 19 类分割头。选项 3 从匹配的 Cityscapes 整模选择训练层。断点续训请用本工程同配置的 `--resume`。默认每阶段最多 100 轮。验证 mIoU 连续 10 轮未提升时早停。

默认批大小为 8，每个加载器有 2 个常驻 worker。显存紧张时可以指定 `--batch-size 4`。若使用更小尺寸，可加上 `--crop-size 256 --val-short-side 256 --val-max-side 512`。

```bash
python main.py --help
python profile_model.py --size 512 --batch-size 1
```

## 独立测试

运行 `python -u main.py` 选择 **4**，输入本工程保存的完整 19 类模型路径。也可在本目录执行下列命令，路径中的 `run1/pretrain` 请按实际实验替换。

```bash
python -u main.py --choice 4 --checkpoint runs/cityscape_v2_v2_v1_2_1/run1/pretrain/best_miou.pth --data-root /root/autodl-tmp/cityscape/gtFine
```

加载 checkpoint 中的结构与验证缩放参数，对 `leftImg8bit/test` 逐张推理，不更新权重。结果保存在 `runs/cityscape_v2_v2_v1_2_1/test/`，再次运行时自动分配新目录。

- `submission.zip` 包含原图尺寸的官方 labelId 预测，可用于 Cityscapes 评测。
- `test_metrics.json` 记录图片与有效标注数量。公开版 `gtFine/test` 缺少有效语义真值，mIoU 和像素准确率会显示为 `null`。每张图片都有有效真值时，额外计算整套 mIoU、像素准确率和各类别 IoU。

[测试划分与结果说明](../README.md#独立测试)

[数据布局、类别映射与全部模型](../README.md) · [模型实现](segmentation/models/) · [训练设置](segmentation/config.py)
