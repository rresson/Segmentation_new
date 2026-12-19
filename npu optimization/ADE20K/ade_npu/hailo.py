"""Optional HailoRT backend for a compiled, single-input/single-output V2 HEF."""
from contextlib import contextmanager

import numpy as np
import torch


@contextmanager
def hailo_runner(hef, size, stride):
    """Expose the same normalized NCHW FP32 → stride-4 or stride-8 scores contract as V2."""
    if not hef.is_file():
        raise FileNotFoundError(f"找不到 HEF 文件 {hef}")
    try:
        from hailo_platform import FormatOrder, FormatType, VDevice
    except ImportError as exc:
        raise RuntimeError("--hef 需要与硬件、驱动匹配的 HailoRT Python 包。") from exc

    h, w = size
    output_shape = ((h + stride - 1) // stride, (w + stride - 1) // stride, 150)
    with VDevice() as device:
        model = device.create_infer_model(str(hef))
        model.set_batch_size(1)
        if len(model.inputs) != 1 or len(model.outputs) != 1:
            raise ValueError(f"HEF 需要一个 RGB 输入和一个步幅 {stride} 的 150 类分数输出。")
        for stream, shape in ((model.input(), (h, w, 3)), (model.output(), output_shape)):
            stream.set_format_order(FormatOrder.NHWC)
            stream.set_format_type(FormatType.FLOAT32)
            if tuple(stream.shape) != shape:
                raise ValueError(f"HEF 端口 {stream.name} 需要 {shape}，实际为 {stream.shape}")

        with model.configure() as configured:
            bindings = configured.create_bindings()
            output = np.empty(output_shape, dtype=np.float32)
            bindings.output().set_buffer(output)

            def predict(rgb):
                # Float buffers are host formats. HailoRT handles the quantization boundary.
                image = rgb[0].permute(1, 2, 0).contiguous().numpy()
                bindings.input().set_buffer(image)
                configured.run([bindings], 30000)
                return torch.from_numpy(output).permute(2, 0, 1).contiguous().unsqueeze(0)

            yield predict
