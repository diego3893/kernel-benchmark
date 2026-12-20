from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mixed_official_runtime import run as run_native


def run(input, offset, weight, grad_output, grad_input, grad_offset):
    return run_native(Path(__file__).resolve().parents[1], input, offset, weight, grad_output, grad_input, grad_offset)
