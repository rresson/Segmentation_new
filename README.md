# 语义分割实验

按数据集选择目录。两套目录下各有 **27 个独立工程**，同名工程使用相同的 backbone 和分割头设计。每次只进入一个工程执行 `main.py`，避免在同一个 Python 进程中导入多个同名的 `segmentation` 包。

| 目录与模型清单 | 类别数 | 默认训练尺寸（高 × 宽） | 数据文件 |
|---|---:|---|---|
| [ADE20K](ADE20K/) | 150 | 256 × 256 | `ADEChallengeData2016/images` 与 `annotations` |
| [cityscape](cityscape/) | 19 | 512 × 1024 | Cityscapes 的 `leftImg8bit` 与精细标注 `gtFine` |

## 快速开始

从仓库根目录选择一组命令。数据文件和本地训练产生的权重由使用者自行保存。

```bash
cd cityscape/Segmentation_V2_LR-ASPP_V1.2.1.2
python -u main.py --data-root /path/to/cityscape/gtFine
```

```bash
cd ADE20K/Segmentation_V2_LR-ASPP_V1.2.1.2
python -u main.py --data-root /path/to/ADEChallengeData2016
```

保留原训练菜单。选项 1 先联合训练，再冻结 backbone 训练分割头。选项 2 从权重文件提取匹配的 backbone，重新训练分割头。选项 3 加载同结构完整模型，再选择要训练的层。跨数据集迁移请选择 **选项 2**。各目录的模型表列出了分割头、参数量和计算量。

Cityscapes 的 V2_V2 基线、V2_V2 v1.2.1 和 LR-ASPP V1.2.1.2 另有[选项 4 独立测试](cityscape/README.md#独立测试)。可加载 19 类完整模型导出官方评测用的预测图片。选项 1–3 不读取测试集。

## 从旧目录迁移

- 以前根目录下的模型工程已移至 `ADE20K/<原工程名>/`。更新 IDE 工作目录、启动脚本、相对数据路径和外部脚本中的引用。
- Git 不迁移本地忽略的 `runs/`、数据集、虚拟环境和检查点。原有实验可以继续保留在原处，使用绝对路径指定权重。精确续训时保持原数据和训练配置，并确保已有实验目录仍可访问。
- 请在独立环境中检查对应工程的 `requirements.txt` 和 `requirements-dev.txt`。部分工程的启动脚本会自动按清单安装依赖。当前清单限制 PyTorch 为 2.9.x，使用其他版本的现有 CUDA 环境时请避免直接运行自动安装。
- 在仓库根目录执行 `python -m pytest -q tests` 可用合成样本验证两套工程的训练配置、数据读取和权重加载。单个工程的完整测试从该工程目录执行。
