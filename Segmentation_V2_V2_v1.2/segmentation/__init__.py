"""对 main.py 暴露稳定的公共接口，导入不会启动训练。"""

import os

# Config 间接导入 NumPy 和 PyTorch，需先限制每个进程的 CPU 计算线程。
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from .config import Config


def run_experiment(config: Config) -> dict:
    # 模型及统计工具可独立导入；实际训练时才加载 trainer，避免循环导入。
    from .trainer import run_experiment as run
    return run(config)

__all__ = ["Config", "run_experiment"]
