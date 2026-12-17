"""DPS entry with a dedicated native library; no solution selector."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from unary_official_runtime import run as run_native

def run(x, output):
    return run_native(Path(__file__).resolve().parents[1], x, output)
