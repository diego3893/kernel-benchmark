"""Regression checks for migrated workloads, CPU references and trace attribution."""
import importlib.util
from pathlib import Path
import sys
import unittest
import tempfile

ROOT = Path(__file__).resolve().parents[1] / "Cambricon/MLU580-X4/MLU-ops-v1.8.1"
sys.path.insert(0, str(ROOT))
import migration


class MigrationTests(unittest.TestCase):
    def test_cases_preserve_all_original_workloads(self):
        for operator, count in (("abs", 15), ("sqrt", 16)):
            config = migration.config_for(ROOT / operator)
            self.assertEqual(config["cases"], migration.read(ROOT / operator / "cases.json"))
            self.assertEqual(len(config["cases"]), count)

    def test_yaml_generates_identical_official_gtest_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            for op in ("abs", "sqrt"):
                operator = ROOT / op
                config = migration.config_for(operator)
                output = Path(folder) / op
                manifest = migration.stage_gtest_inputs(operator, config, output)
                self.assertEqual(migration.read(manifest), config["cases"])
                for case in config["cases"]:
                    self.assertEqual((output / case["case_path"]).read_bytes(), (ROOT / "cases" / case["case_path"]).read_bytes())

    def test_cpu_marker_is_not_confused_with_duplicate_gpu_annotation(self):
        name = "migration:sample:custom"
        events = [
            {"ph": "X", "cat": "user_annotation", "name": name, "ts": 10, "dur": 20},
            {"ph": "X", "cat": "gpu_user_annotation", "name": name, "ts": 11, "dur": 18},
            {"ph": "X", "cat": "kernel", "name": "zcx_abs_vector", "ts": 12, "dur": 3},
            {"ph": "X", "cat": "cnrt_runtime", "name": "cnrtInvokeKernel", "ts": 11, "dur": 4},
            {"ph": "X", "cat": "kernel", "name": "unrelated_kernel", "ts": 100, "dur": 2},
        ]
        self.assertEqual(migration.dispatch_names({"traceEvents": events}, "sample", "custom", "abs"), {"zcx_abs_vector": 1})

    def test_missing_kernel_never_counts_as_a_passing_trace(self):
        marker = {"ph": "X", "cat": "user_annotation", "name": "migration:sample:custom", "ts": 10, "dur": 20}
        for events in ([marker], [marker, {"ph": "X", "cat": "kernel", "name": "other_operator", "ts": 12}]):
            with self.assertRaisesRegex(ValueError, "Missing actual kernel"):
                migration.dispatch_names({"traceEvents": events}, "sample", "custom", "abs")

    def test_references_cover_zero_and_dtype_boundary_values(self):
        import torch
        for dtype in (torch.float32, torch.float16):
            x = torch.tensor([-65504, -1, -0.0, 0, 1, 65504], dtype=dtype)
            self.assertTrue(torch.equal(migration.reference_for(ROOT / "abs")(x), x.abs()))
            x = torch.tensor([0, 2**-14, 0.125, 1, 2, 4, 65504], dtype=dtype)
            self.assertTrue(torch.equal(migration.reference_for(ROOT / "sqrt")(x), x.sqrt()))

    def test_solution_entry_points_match_definition_signature(self):
        import inspect
        for operator in ("abs", "sqrt"):
            for folder in ("official_", "mlu_"):
                spec = importlib.util.spec_from_file_location(operator + folder, ROOT / operator / folder / "adapter.py")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                self.assertEqual(list(inspect.signature(module.run).parameters), ["x", "output"])


if __name__ == "__main__":
    unittest.main()
