"""Copy one operator's Prototxt files into its immutable run directory."""

import argparse
import json
import shutil
from pathlib import Path


def stage_cases(source, manifest, destination, operator):
    cases = json.loads(manifest.read_text(encoding="utf-8"))
    source = source.resolve(strict=True)
    files = {}
    for case in cases:
        relative = Path(case["case_path"])
        if not relative.parts or relative.is_absolute() or relative.parts[0] != operator:
            raise ValueError(f"Invalid {operator} case path: {relative}")
        path = (source / relative).resolve(strict=True)
        if (case["operator"] != operator
                or not path.is_relative_to(source) or path.suffix != ".prototxt"
                or path.stem != case["case_id"] or relative in files):
            raise ValueError(f"Invalid {operator} case: {relative}")
        files[relative] = path
    if not files:
        raise ValueError(f"No cases for {operator}")
    destination.mkdir()
    for relative, path in files.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    shutil.copyfile(manifest, destination / "manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("operator")
    stage_cases(**vars(parser.parse_args()))
