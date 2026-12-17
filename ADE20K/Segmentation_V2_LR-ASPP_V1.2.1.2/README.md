# LR-ASPP V1.2.1.2 · S4 语义门控与 F1、F2 残差融合

本目录已按 V1.2.7 结构提案更新，沿用原工程路径、V2 SeaFormer backbone、训练菜单和实验根目录 `runs/ade20k_lr_aspp_v1_2_1_guided`。新模型在配置和训练记录中标记为 `lr_aspp_s4_f1_f2`。如需复现原 Guided 模型，可查看[更新前的代码](https://github.com/rresson/Segmentation_new/tree/0117e12a4149328a5348c21ba67c50a744a123ef/Segmentation_V2_LR-ASPP_V1.2.1.2)。

## 使用旧模型开始训练

在本目录执行下列命令，把最后的路径改为原 V2 或 Guided 模型的实际文件路径。

```bash
python -u main.py --choice 2 --checkpoint runs/ade20k_lr_aspp_v1_2_1_guided/run1/pretrain/best_miou.pth
```

也可以运行 `python -u main.py`，选择 **2** 并输入权重路径。数据集默认位于工程下的 `ADEChallengeData2016`，可用 `--data-root` 指定。新实验默认训练批大小 8，训练和验证各使用 2 个常驻 worker。训练开始前自动统计参数量与 MACs。

| 入口 | 可用权重 | 训练范围 |
|---|---|---|
| 选项 1 | 新实验 | 先联合预训练，再冻结 backbone 训练新头 |
| 选项 2 | V2 的独立 backbone 或含匹配 backbone 的完整 checkpoint | 仅提取和冻结 backbone，重新训练整个新头 |
| 选项 3 | 新结构的完整模型 | 交互选择训练层，重建优化器和学习率计划 |
| `--resume` | 新结构、相同阶段与相同训练范围的完整断点 | 恢复模型、优化器和调度器等训练状态 |

旧 Guided 头的浅层分类器输入为 64 通道，语义门输出也是 64 通道。新头两处均为 24 通道，且新增两组投影。选项 3 和 `--resume` 会拒绝旧头，以免误用旧优化器或留下一部分未经训练的层。已有训练记录和权重可保留。

## 结构

默认输入为 256×256 RGB，ADE20K 共 150 类。S4 取自 `stem.backbone[3]`，与 F1、F2、F3 在同一次前向中取得。backbone 参数名和默认返回值保持不变。分割头用 `return_s4_fusions=True` 取得四路输入。

| 特征 | 通道 × 高 × 宽 | 处理方式 |
|---|---|---|
| S4 | 24 × 64 × 64 | 乘以由 H 生成的逐位置、逐通道门值 |
| F1 | 64 × 32 × 32 | 沿通道取均值和最大值，拼接后经 3×3 卷积及 2σ 产生空间掩码，乘回 F1 后投影到 24 通道 |
| F2 | 64 × 32 × 32 | 独立的 1×1 卷积投影到 24 通道 |
| F3 | 64 × 32 × 32 | 2×2 平均池化生成 H，供 S4 门控和原 LR-ASPP 高路使用 |
| H | 64 × 16 × 16 | 高路保留 64→168 投影、168→552→168 残差细化和 LR-ASPP 通道门控 |

$$
A_h=U_4(2\sigma(\operatorname{Conv}_{1\times1}^{64\to24}(H))),\qquad
A_s=2\sigma(\operatorname{Conv}_{3\times3}^{2\to1}([\operatorname{Mean}_c(F_1),\operatorname{Max}_c(F_1)]))
$$

$$
D=S_4\odot A_h+U_2\left[P_1(F_1\odot A_s)+P_2(F_2)\right]
$$

两个门控卷积初始权重为零，对应倍率为 1。F1、F2 使用独立的无偏置 1×1 投影，先在 32×32 相加，再共同上采样。所有插值均为双线性，`align_corners=False`，奇数边长按目标特征实际尺寸对齐。

浅路分类器把 D 从 24 通道映射到 150 类。高路先在 16×16 上分类，再上采样与浅路分数相加。模型默认返回 `[B,150,64,64]`，评估时把类别分数插值到标签分辨率后再取 argmax。训练时复用高路的 `[B,150,16,16]` 分类结果，主、辅分数分别上采样到标签尺寸，损失为主 CE 加 0.1 倍高路 CE，忽略标签 255。

## 开销与检查

| 模型 | Head 参数 | 全网参数 | Head MACs | 全网 MACs |
|---|---:|---:|---:|---:|
| 原 Guided | 254,038 | 1,011,898 | 68,864,512 | 454,289,920 |
| S4 + F1/F2 | 248,550 | 1,006,410 | 76,270,080 | 461,695,488 |

按单张 256×256 输入统计卷积、线性层和注意力矩阵乘法。新头减少 5,488 个参数，全网增加约 1.63% MACs。浅路分类从 32×32 移到 64×64，训练时的显存占用可能增加。上述数据不代表验证集精度。

```bash
python profile_model.py --size 256
python -m pytest -q tests
```

消融实验可用 `--no-semantic-guidance` 让 S4 直接通过，`--no-spatial-attention` 关闭 F1 空间门控，`--detail-source fusion3` 仅替换 P1 的输入，`--aux-loss-weight 0` 关闭辅助监督。选项 3 可选 `decode_head.f1_proj`、`decode_head.f2_proj`、`decode_head.semantic_guidance` 和 `decode_head.spatial_attention` 等模块。
