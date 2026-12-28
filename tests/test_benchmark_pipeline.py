"""Exercise publication and trace recovery without GPU/MLU hardware."""

import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import benchmark

MLUOPS = REPO / "Cambricon/MLU580-X4/MLU-ops-v1.8.1"
sys.path.insert(0, str(MLUOPS))
import active_pool
spec = importlib.util.spec_from_file_location("kernel_backfill", MLUOPS / "backfill_kernel_traces.py")
trace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trace)


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class PipelineTests(unittest.TestCase):
    def test_resume_after_interrupted_worker(self):
        folder = self.workspace / "nms_rotated"
        folder.mkdir()
        status = folder / "status.json"
        labels = folder / "labels.jsonl"
        rows = [json.dumps(dict(operator=folder.name, case_id="one", solution=solution,
                                kernel_active_samples_us=[1] * 32, kernel_active_p50_us=1,
                                correctness="passed")) for solution in ("official", "custom")]
        valid = "\n".join(rows).encode()
        labels.write_bytes(valid)
        status.write_bytes(b"")
        self.assertFalse(active_pool.complete(folder))
        write_json(status, dict(status="passed", expected=2))
        self.assertTrue(active_pool.complete(folder))
        for tail in (b"\n\n", b'\n{"case_id":', b"\n\xff", b"\n{}", b"\n"+valid):
            labels.write_bytes(valid+tail)
            self.assertFalse(active_pool.complete(folder))

    def test_bad_run_plan_reports_filename(self):
        plan = self.workspace / "plan.json"
        plan.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "plan.json"):
            active_pool.read_object(plan)

    def test_fft_capture_reuses_only_the_read_only_plan(self):
        import case_native
        from unittest.mock import Mock

        root = MLUOPS / "fft"
        with patch.object(case_native, "_cache", {}), patch.object(case_native, "Native", side_effect=lambda *args: Mock()) as create:
            for case in case_native.cases(root).values():
                with self.subTest(case=case["case_id"]):
                    warmup = case_native.native_for(root, "custom.so", case, 10)
                    create.reset_mock()
                    capture = case_native.native_for(root, "custom.so", case, 20)
                    self.assertIs(warmup, capture)
                    create.assert_not_called()
                    for folder, library in [(root, "official.so"), (MLUOPS / "voxelization", "custom.so")]:
                        self.assertIsNot(case_native.native_for(folder, library, case, 10),
                                         case_native.native_for(folder, library, case, 20))
                    case_native.release()
                    warmup.close.assert_called_once()
                    self.assertFalse(case_native._cache)

    def test_custom_kernels_are_self_contained(self):
        for manifest in MLUOPS.glob("*/cases.json"):
            with self.subTest(operator=manifest.parent.name):
                source = (manifest.parent / "mlu_/kernel.mlu").read_text(encoding="utf-8")
                self.assertNotRegex(source, r'(?m)^\s*#\s*include\s*["<]\.\.')
                self.assertIn("__mlu_global__", source)
                self.assertIn("bench_custom_launch", source)
                self.assertIn("<<<", source)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.workspace = Path(self.temp.name)
        self.root = self.workspace / "mluops"
        self.operator = self.root / "abs"
        self.run = self.operator / "results" / "new-run"
        self.run.mkdir(parents=True)
        self.cases = [{"case_id": "sample", "operator": "abs", "case_path": "abs/test_case/sample.prototxt"}]
        write_json(self.operator / "cases.json", self.cases)
        write_json(self.run / "cases.json", self.cases)
        snapshot = self.run / "cases/abs/test_case/sample.prototxt"
        snapshot.parent.mkdir(parents=True)
        snapshot.write_bytes(b"sample-input")
        self.build = self.workspace / "build"
        environment = []
        for relative, name in (("test/mluop_gtest", "mluop_gtest"), ("lib/libmluops.so.1", "libmluops.so.1")):
            path = self.build / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
            environment.append(f"{trace.digest(path)}  {name}")
        (self.run / "environment.txt").write_text("\n".join(environment))
        (self.run / "protocol.txt").write_text("devices=3\nbatches=5\nrepeat=100\n")
        self.labels = [{"case_id": "sample", "operator": "abs", "physical_card": "3", "correctness": "passed",
                        "device_latency_us": "2.5", "batch_means_us": "[2, 2.5, 3, 2.5, 2]",
                        "kernel_trace": "", "kernel_trace_source": ""}]
        write_csv(self.run / "labels.csv", self.labels)
        self.observations = [{"case_id": "sample", "physical_card": "3", "batch": i, "status": "passed"}
                             for i in range(1, 6)]
        write_csv(self.run / "observations.csv", self.observations)
        write_json(self.run / "summary.json", {"valid_labels": 1, "observations": 5, "labels_with_kernel_trace": 0})
        self.official = self.run.parent / "official.json"
        write_json(self.official, {"run_id": "older", "labels": "older/labels.csv",
                                  "manifest": "older/cases.json", "observations": "older/observations.csv"})
        self.old_official = self.official.read_bytes()
        self.job = benchmark.Job("mluops", self.operator)
        self.env = {"NEUWARE_HOME": str(self.workspace), "MLUOPS_BUILD": str(self.build)}
        self.argv = ["backfill", "--workspace", str(self.workspace), "--devices", "3", "--run-dir", str(self.run)]

    def fake_collect(self, task, case, card, workspace):
        base = task["run"] / "kernel-backfill" / f"card-{card}" / case["case_id"]
        base.mkdir(parents=True, exist_ok=True)
        write_json(base / "evidence.json", {"classification": "exclude_gtest_fill_ram_v1",
                   "all_device_kernels": {"MLUBlockKernelFillRam(nram_value)[U1]": 1, "AbsKernel": 1},
                   "kernels": {"AbsKernel": 1}})
        self.assertEqual(case["case_sha256"], hashlib.sha256(b"sample-input").hexdigest())

    def collect(self, collector):
        with patch.object(trace, "ROOT", self.root), patch.dict(os.environ, self.env), \
                patch.object(sys, "argv", self.argv), patch.object(trace, "collect", side_effect=collector):
            return trace.main()

    def test_failed_trace_can_resume_without_retiming_or_premature_publication(self):
        originals = {name: (self.run / name).read_bytes()
                     for name in ("labels.csv", "observations.csv", "summary.json")}
        with self.assertRaisesRegex(ValueError, "Missing actual kernel"):
            benchmark.record_index(self.job, self.run, self.cases, [3], 5, "observations.csv")
        with self.assertRaisesRegex(ValueError, "profiler failed"):
            self.collect(lambda *args: (_ for _ in ()).throw(ValueError("profiler failed")))
        self.assertFalse((self.run / "index.json").exists())
        self.assertEqual(self.official.read_bytes(), self.old_official)
        self.assertEqual(self.collect(self.fake_collect), 0)
        self.assertFalse((self.run / "index.json").exists())
        for name, value in originals.items():
            self.assertEqual((self.run / name).read_bytes(), value)
        derived = trace.table(self.run / "labels.with-traces.csv")
        self.assertEqual(json.loads(derived[0]["kernel_trace"]), {"AbsKernel": 1})
        for key, value in self.labels[0].items():
            if key not in {"kernel_trace", "kernel_trace_source"}:
                self.assertEqual(derived[0][key], value)
        benchmark.record_index(self.job, self.run, self.cases, [3], 5, "observations.csv",
                               labels_name="labels.with-traces.csv")
        index = benchmark.read_json(self.run / "index.json")
        self.assertTrue(index["protocol_complete"])
        self.assertEqual(index["summary"], "summary.with-traces.json")
        self.assertEqual(self.official.read_bytes(), self.old_official)
        self.assertTrue(benchmark.complete(self.job, self.cases))

    def test_missing_timing_case_rejected_before_tracing(self):
        write_csv(self.run / "labels.csv", [{**self.labels[0], "case_id": "wrong-case"}])
        with self.assertRaisesRegex(ValueError, "Incomplete or mismatched"):
            self.collect(lambda *args: self.fail("must not invoke device collector"))
        self.assertFalse((self.run / "index.json").exists())

    def test_missing_batch_prevents_publication(self):
        write_csv(self.run / "observations.csv", self.observations[:-1])
        write_csv(self.run / "labels.with-traces.csv", [{**self.labels[0], "kernel_trace": '{"AbsKernel":1}',
                                                       "kernel_trace_source": "cnperf_activity"}])
        with self.assertRaisesRegex(ValueError, "Incomplete observations"):
            benchmark.record_index(self.job, self.run, self.cases, [3], 5, "observations.csv",
                                   labels_name="labels.with-traces.csv")
        self.assertFalse((self.run / "index.json").exists())

    def test_normal_runner_disables_empty_cnpapi_and_traces_before_publication(self):
        env = {"BENCH_WORKSPACE": str(self.workspace)}
        with patch.object(benchmark, "command") as command, patch.object(benchmark, "validate_records"), \
                patch.object(benchmark, "trace_mlu_run", side_effect=ValueError("trace failure")), \
                patch.object(benchmark, "record_index") as publish:
            with self.assertRaisesRegex(ValueError, "trace failure"):
                benchmark.run_job(self.job, "mlu580-x4", "new-run", [3], self.cases, env)
            publish.assert_not_called()
            timing = next(call for call in command.call_args_list if len(call.args)>1 and str(call.args[1]).endswith("run.sh"))
            self.assertEqual(timing.kwargs["env"]["TRACE_KERNELS"], "0")
            self.assertEqual(timing.kwargs["env"]["REQUIRE_IDLE"], "1")

    def test_trace_run_cli_uses_original_cards_and_keeps_older_official(self):
        argv = ["benchmark", "--platform", "mlu580-x4", "--trace-only", "--trace-run", str(self.run),
                "--devices", "0", "3", "--workspace", str(self.workspace)]
        def finish(output, devices, env, **kwargs):
            self.assertEqual(devices, [3])
            self.collect(self.fake_collect)
        with patch.object(sys, "argv", argv), patch.object(benchmark, "jobs_for", return_value=[self.job]), \
                patch.object(benchmark, "trace_mlu_run", side_effect=finish):
            self.assertEqual(benchmark.main(), 0)
        self.assertTrue(benchmark.read_json(self.run / "index.json")["protocol_complete"])
        self.assertEqual(self.official.read_bytes(), self.old_official)

    def test_normal_run_publishes_derived_labels_after_trace_collection(self):
        phases = []
        def execute(*args, env):
            if len(args)>1 and str(args[1]).endswith("run.sh"):
                phases.append("timing")
            elif "--run-dir" in list(map(str, args)):
                phases.append("trace")
                self.assertEqual(self.collect(self.fake_collect), 0)
            else:
                phases.append("preflight")
        with patch.object(benchmark, "command", side_effect=execute):
            benchmark.run_job(self.job, "mlu580-x4", "new-run", [3], self.cases,
                              {"BENCH_WORKSPACE": str(self.workspace)})
        self.assertEqual(phases, ["preflight", "timing", "trace"])
        index = benchmark.read_json(self.run / "index.json")
        self.assertEqual(index["labels"], "labels.with-traces.csv")
        self.assertEqual(index["trace_collector"], "cnperf_activity")

    def test_repair_updates_official_only_when_it_points_to_same_run(self):
        self.collect(self.fake_collect)
        write_json(self.official, {"run_id": self.run.name})
        benchmark.record_index(self.job, self.run, self.cases, [3], 5, "observations.csv",
                               labels_name="labels.with-traces.csv")
        self.assertEqual(benchmark.read_json(self.official)["labels"], "new-run/labels.with-traces.csv")

    def test_mlu_workers_still_run_on_distinct_cards_concurrently(self):
        barrier = threading.Barrier(2)
        cards = []
        def execute(job, platform, run_id, devices, cases, env):
            cards.append(devices)
            barrier.wait(timeout=5)
        args = SimpleNamespace(platform="mlu580-x4", replicate_mlu=False, devices=[3, 5], run_id="parallel")
        jobs = [(benchmark.Job("mluops", self.root/name), self.cases) for name in ("first", "second")]
        with patch.object(benchmark, "run_job", side_effect=execute):
            self.assertEqual(benchmark.run_pending(jobs, args, {}), [])
        self.assertEqual(sorted(cards), [[3], [5]])

    def test_invalid_trace_cards_rejected_before_subprocess(self):
        for devices in ([3, 3], [-1], [8]):
            argv = ["benchmark", "--platform", "mlu580-x4", "--trace-only", "--devices", *map(str, devices)]
            with self.subTest(devices=devices), patch.object(sys, "argv", argv), \
                    patch.object(benchmark, "mlu_trace_command") as command:
                with self.assertRaises(SystemExit) as error:
                    benchmark.main()
                self.assertEqual(error.exception.code, 2)
                command.assert_not_called()

    def test_nonfinite_and_boolean_kernel_counts_are_not_evidence(self):
        for count in (True, float("inf"), float("nan"), 0, -1):
            self.assertFalse(benchmark.has_kernel_trace({"kernel_trace_source": "cnperf_activity",
                                                       "kernel_trace": json.dumps({"kernel": count})}))


if __name__ == "__main__":
    unittest.main()
