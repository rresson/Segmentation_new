r"""ADE20K V2_LR-ASPP_v1.2.1.2 部署测试设置。相对路径从本文件所在目录计算，命令行设置优先。"""

# 数据根目录应包含 images/validation 和 annotations/validation。
data_root = ""                     # 例如 "F:/Segmentation_Project/ADEChallengeData2016"
checkpoint = ""                    # V2_LR-ASPP_v1.2.1.2 完整 150 类 best_miou.pth
output_root = "runs/ade20k"        # 自动追加 val/runN 或 test/runN

split = ""                         # 空字符串显示菜单，"val" 或 "test" 跳过菜单
device = "auto"                    # "auto" 优先使用 CUDA，也可指定 "cpu" 或 "cuda"
compare = None                     # None 时 val 默认开启对照，test 默认仅导出预测
max_samples = 0                    # 0 使用全部图片，快速检查可设为 5

# 固定部署尺寸（高 × 宽），只影响固定输入路径。HEF 必须匹配这两个值。
input_height = 256
input_width = 256
# 原验证按比例缩放的参数。None 继承 checkpoint，默认短边 256、长边上限 512。
val_short_side = None
val_max_side = None

# 不自动安装依赖。默认执行 PyTorch FP32，下面两种模式互斥。
export_onnx = False
hef = ""                           # 同一模型和预处理方式编译得到的 Hailo HEF

omp_num_threads = 1
mkl_num_threads = 1
