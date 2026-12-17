"""CNRT/PyTorch stream and input checks; no operator-library dispatch."""
def check(status):
    if status:
        raise RuntimeError(f"Unary native status {status}")


def queue():
    import torch_mlu
    return torch_mlu._MLUC._mlu_getCurrentRawStream(0)


def validate(x, output):
    import torch
    if (x.dtype not in {torch.float32, torch.float16} or x.ndim != 1 or x.numel() <= 0
            or not x.is_contiguous() or not output.is_contiguous()
            or x.shape != output.shape or x.dtype != output.dtype
            or x.device != output.device or x.device.type != "mlu" or x.data_ptr() == output.data_ptr()):
        raise ValueError("Expected distinct contiguous 1-D fp32/fp16 tensors on the same MLU")
    return int(x.dtype == torch.float16)

