"""Optional, static FP32 ONNX export with a real-image CPU runtime check."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch


@torch.no_grad()
def export_checked(model, sample, path: Path):
    try:
        import onnx
        import onnxruntime as ort
        import onnxscript  # noqa: F401 - required by the PyTorch exporter
    except ImportError as exc:
        raise RuntimeError("请安装 requirements-onnx.txt 中的可选验证依赖。") from exc

    # Run once on CPU before placing the model on the requested evaluation device.
    key = f"scores_s{model.stride}"
    expected = model(sample).numpy()
    temporary = path.with_suffix(".tmp.onnx")
    torch.onnx.export(
        model, (sample,), str(temporary), input_names=["rgb"], output_names=[key],
        dynamo=True, opset_version=18, external_data=False, verbose=False,
    )
    graph = onnx.load(str(temporary))
    onnx.checker.check_model(graph)
    ops = Counter(n.op_type for n in graph.graph.node)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(temporary), options, providers=["CPUExecutionProvider"])
    actual = session.run([key], {"rgb": sample.numpy()})[0]
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise FloatingPointError("ONNX 验证遇到非有限分数。")
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
    del session
    temporary.rename(path)
    return {
        "file": path.name, "output_name": key, "opset": 18, "input": list(sample.shape),
        "output": list(actual.shape), "operators": dict(ops),
        "first_image_cpu_max_abs_error": float(np.abs(actual - expected).max()),
    }
