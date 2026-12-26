"""Regression checks for migrated workloads, CPU references and trace attribution."""
import importlib.util
from pathlib import Path
import sys
import unittest
import tempfile
import types
from unittest.mock import patch
import re

ROOT = Path(__file__).resolve().parents[1] / "Cambricon/MLU580-X4/MLU-ops-v1.8.1"
sys.path.insert(0, str(ROOT))
import migration


class MigrationTests(unittest.TestCase):
    def test_unary_adapters_forward_to_dedicated_runtime(self):
        for op in ("abs", "sqrt"):
            for folder, runtime in (("mlu_", "unary_custom_runtime"), ("official_", "unary_official_runtime")):
                calls = []
                fake = types.ModuleType(runtime)
                fake.run = lambda *args: calls.append(args) or args[-1]
                with patch.dict(sys.modules, {runtime: fake}):
                    spec = importlib.util.spec_from_file_location("adapter_probe", ROOT / op / folder / "adapter.py")
                    adapter = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(adapter)
                    x, output = object(), object()
                    self.assertIs(adapter.run(x, output), output)
                    self.assertEqual(calls, [(ROOT / op, x, output)])

    def test_custom_kernel_and_runtime_have_no_operator_library_calls(self):
        for op in ("abs", "sqrt"):
            paths = [ROOT / op / "mlu_/kernel.mlu", ROOT / op / "mlu_/adapter.py",
                     ROOT / "unary_custom_runtime.py", ROOT / "unary_runtime.py"]
            for path in paths:
                text = path.read_text(encoding="utf-8")
                self.assertNotRegex(text, r"mluOp|cnnl|MLUOP|BENCH_OFFICIAL|migration_native|OfficialKernel|official\.so")
            with patch.dict("os.environ", {"NEUWARE_HOME": "/sdk"}):
                custom, official = migration.build_commands(ROOT / op, Path("/workspace"))
            self.assertIn("-lcnrt", custom)
            self.assertNotIn("-lmluops", custom)
            self.assertNotIn("-lcnnl", custom)
            self.assertNotIn("-lmluops", custom)
            self.assertTrue(str(custom[-1]).endswith("custom.so"))
            self.assertIn("-lmluops", official)
            self.assertTrue(str(official[-1]).endswith("official.so"))

    def test_elf_audit_rejects_direct_import_and_transitive_dependency(self):
        good_dynamic = "Shared library: [libcnrt.so]"
        good_symbols = "T bench_custom_launch\nU cnrtGetLastError"
        good_ldd = "libcnrt.so => /sdk/libcnrt.so"
        for outputs in (["Shared library: [libmluops.so.1]", good_symbols],
                        [good_dynamic, good_symbols + "\nU cnnlAbs"],
                        [good_dynamic, good_symbols, good_ldd + "\nlibcnnl.so => /sdk/libcnnl.so"]):
            with patch.object(migration.subprocess, "check_output", side_effect=outputs):
                with self.assertRaises(ValueError):
                    migration.isolation_report(Path("custom.so"))
        with patch.object(migration.subprocess, "check_output", side_effect=[good_dynamic, good_symbols, good_ldd]):
            self.assertEqual(migration.isolation_report(Path("custom.so"))["status"], "PASSED")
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
            {"ph": "X", "cat": "kernel", "name": "bench_abs_vector", "ts": 12, "dur": 3},
            {"ph": "X", "cat": "cnrt_runtime", "name": "cnrtInvokeKernel", "ts": 11, "dur": 4},
            {"ph": "X", "cat": "kernel", "name": "unrelated_kernel", "ts": 100, "dur": 2},
        ]
        self.assertEqual(migration.dispatch_names({"traceEvents": events}, "sample", "custom", "abs"), {"bench_abs_vector": 1})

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
