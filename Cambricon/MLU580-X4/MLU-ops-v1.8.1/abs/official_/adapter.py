"""DPS adapter: input and output follow the shared Definition."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from migration import adapter_run


def run(x, output):
    return adapter_run(Path(__file__).resolve().parents[1], 0, x, output)
