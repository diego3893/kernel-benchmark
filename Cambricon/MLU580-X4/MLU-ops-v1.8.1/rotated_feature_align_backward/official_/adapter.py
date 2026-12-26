from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from case_native import dispatch


def run(*tensors, case_id):
    return dispatch(ROOT, "official.so", tensors, case_id)
