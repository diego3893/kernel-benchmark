from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mixed_custom_runtime import run as run_native


def run(input, offset, mask, weight, bias, output):
    return run_native(Path(__file__).resolve().parents[1], input, offset, mask, weight, bias, output)
