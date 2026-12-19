r"""Cityscapes V2_LR-ASPP_v1.2.1.2 部署实验设置。保存后运行 python -u main.py。

相对路径以本文件所在目录为准。Windows 可写 r"F:\Segmentation_Project\cityscape"。
命令行参数只覆盖本次运行的设置。空的数据或权重路径会在启动时询问。
"""

# 路径。data_root 可指向数据根目录、gtFine 或 leftImg8bit。
data_root = ""
checkpoint = ""                   # V2_LR-ASPP_v1.2.1.2 完整 19 类 .pth
output_root = "runs/cityscape"    # 自动追加 val/runN 或 test/runN

# 验证。split 留空保留交互菜单，固定为 "val" 或 "test" 可跳过菜单。
split = ""
device = "auto"                   # "auto"、"cuda" 或 "cpu"
compare = None                    # True 对照原版，False 关闭，None 沿用原菜单行为

# 输入尺寸。None 沿用 checkpoint。设置 512 和 1024 可恢复标准 Cityscapes 输入。
val_short_side = None
val_max_side = None

# 可选部署方式。导出 ONNX 与使用 HEF 互斥。默认直接使用 PyTorch FP32。
export_onnx = False
hef = ""                          # 已编译的 Hailo .hef 路径

# 进程线程数。若系统已设置 OMP_NUM_THREADS 或 MKL_NUM_THREADS，则沿用环境变量。
omp_num_threads = 1
mkl_num_threads = 1
