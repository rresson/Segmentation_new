# Segmentation_V2_V2_v1.2 · Cityscapes

**主干特征**　F1、F2、F3、C2

C2 池化至 1×1、2×2、4×4，共享 64→16→256 投影，插值取平均，生成 128 通道门值和偏置调制融合特征。辅助 CE 默认关闭，启用后权重为 0.4。

| 默认配置 | 数值 |
|---|---|
| RGB 输入（高 × 宽） | 512 × 1024 |
| 原生主输出（类别 × 高 × 宽） | 19 × 512 × 1024 |
| 分割头参数 | 80,595 |
| 全网参数 | 838,455 |
| 单图全网 MACs | 3,669.108 M |
| 实验输出根目录 | `runs/cityscape_v2_v2_v1_2/` |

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

[数据布局、类别映射与全部模型](../README.md) · [模型实现](segmentation/models/) · [训练设置](segmentation/config.py)
