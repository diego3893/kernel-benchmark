from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparse_official_runtime import run as run_native


def run(a, b, pairs, counts, output):
    return run_native(Path(__file__).resolve().parents[1], a, b, pairs, counts, output)
