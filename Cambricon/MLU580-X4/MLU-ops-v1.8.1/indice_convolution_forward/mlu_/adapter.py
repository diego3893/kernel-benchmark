from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from sparse_migration import adapter_run

def run(a, b, pairs, counts, output):
    return adapter_run(Path(__file__).resolve().parents[1], 1, a, b, pairs, counts, output)
