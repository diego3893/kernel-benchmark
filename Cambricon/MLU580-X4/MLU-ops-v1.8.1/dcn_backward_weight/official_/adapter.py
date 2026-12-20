from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mixed_official_runtime import run as run_native


def run(input, offset, mask, grad_output, grad_weight, grad_bias):
    return run_native(Path(__file__).resolve().parents[1], input, offset, mask, grad_output, grad_weight, grad_bias)
