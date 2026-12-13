"""Expose the original combined MLU-OPS official data by operator."""

import argparse
import csv
import json
import os
from pathlib import Path


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def split_results(root):
    index = json.loads((root / "results" / "official.json").read_text(encoding="utf-8"))
    original = (root / "results" / index["labels"]).parent
    cases = json.loads((original / "manifest.json").read_text(encoding="utf-8"))
    tables = {}
    for name in ("labels.csv", "observations.csv", "excluded.csv"):
        with (original / name).open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            tables[name] = reader.fieldnames, list(reader)

    for operator in sorted({case["operator"] for case in cases}):
        directory = root / operator
        results = directory / "results"
        official = results / "official.json"
        output = results / index["run_id"]
        if official.exists():
            continue
        selected = [case for case in cases if case["operator"] == operator]
        manifest = directory / "cases.json"
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != selected:
            raise ValueError(f"Existing cases differ from historical cases: {manifest}")
        output.mkdir(parents=True, exist_ok=False)
        if not manifest.exists():
            write_json(manifest, selected)
        write_json(output / "cases.json", selected)
        counts = {}
        for name, (columns, rows) in tables.items():
            subset = [row for row in rows if row["operator"] == operator]
            counts[name] = len(subset)
            if name == "observations.csv":
                for row in subset:
                    row["raw_xml"] = Path(os.path.relpath(original / row["raw_xml"], output)).as_posix()
            with (output / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, columns, lineterminator="\n")
                writer.writeheader()
                writer.writerows(subset)
        summary = {
            "cases": len(selected), "physical_cards": index["physical_cards"],
            "valid_labels": counts["labels.csv"], "observations": counts["observations.csv"],
            "excluded_labels": counts["excluded.csv"],
        }
        write_json(output / "summary.json", summary)
        write_json(official, {
            "run_id": index["run_id"], "operation": operator, "cases": len(selected),
            "physical_cards": index["physical_cards"], "valid_labels": counts["labels.csv"],
            "batch_records": counts["observations.csv"],
            "source_run": Path(os.path.relpath(original, results)).as_posix(),
            "manifest": f"{index['run_id']}/cases.json",
            "labels": f"{index['run_id']}/labels.csv",
            "observations": f"{index['run_id']}/observations.csv",
            "summary": f"{index['run_id']}/summary.json",
        })
        print(f"{operator}: {counts['labels.csv']} labels, {counts['observations.csv']} observations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    split_results(parser.parse_args().root)
