import importlib.util
import inspect
from pathlib import Path
import sys
import tempfile
import unittest
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "Cambricon/MLU580-X4/MLU-ops-v1.8.1"
sys.path.insert(0, str(ROOT))
import mixed_migration as mixed
from mixed_common import OPS, MsdaNative, _validate, dcn_dims, msda_dims

SIGNATURES = {
    "dcn_forward": ["input", "offset", "mask", "weight", "bias", "output"],
    "dcn_backward_data": ["input", "offset", "weight", "grad_output", "grad_input", "grad_offset"],
    "dcn_backward_weight": ["input", "offset", "mask", "grad_output", "grad_weight", "grad_bias"],
    "ms_deform_attn_forward": ["value", "spatial_shapes", "level_start_index", "sampling_loc", "attn_weight", "output"],
    "ms_deform_attn_backward": ["value", "spatial_shapes", "level_start_index", "sampling_loc", "attn_weight",
                                "grad_output", "grad_value", "grad_sampling_loc", "grad_attn_weight"],
}


class MixedTests(unittest.TestCase):
    def test_gtest_staging_supports_legacy_cases_and_checks_present_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            for op in OPS:
                cases = mixed.read(ROOT / op / "cases.json")
                mixed.stage_gtest_inputs({"cases": cases}, target / op)
                for case in cases:
                    self.assertEqual((target / op / case["case_path"]).read_bytes(),
                                     (ROOT / "cases" / case["case_path"]).read_bytes())
            case = dict(cases[0], case_sha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                mixed.stage_gtest_inputs({"cases": [case]}, target / "invalid")

    def test_real_tensor_contract_validation_uses_global_operator_roles(self):
        device = types.SimpleNamespace(type="mlu")
        fake_torch = types.SimpleNamespace(float32="float32", int32="int32")
        for role, op in enumerate(OPS):
            operator = ROOT / op
            case = mixed.read(operator / "cases.json")[0]
            shapes = case["input_shapes"] + case["output_shapes"]
            dtypes = mixed.INPUT_DTYPES[op] + ["float32"] * len(case["output_shapes"])
            tensors = [types.SimpleNamespace(shape=shape, dtype=dtype, device=device,
                       is_contiguous=lambda: True, data_ptr=lambda i=i: 100+i)
                       for i, (shape, dtype) in enumerate(zip(shapes, dtypes))]
            with patch.dict(sys.modules, {"torch": fake_torch}):
                actual, dims = _validate(operator, role, tensors)
            self.assertEqual(actual["input_shapes"], case["input_shapes"])
            self.assertEqual(actual["output_shapes"], case["output_shapes"])

    def test_msda_native_abi_keeps_unused_forward_slots_and_queue(self):
        for prefix in ("bench_custom", "bench_official"):
            for role, op in enumerate(OPS[3:]):
                calls = []
                def create(*args):
                    return 0
                def invoke(*args):
                    calls.append(args)
                    return 0
                def destroy(*args):
                    return 0
                library = types.SimpleNamespace(**{prefix+"_create": create,
                           prefix+"_launch": invoke, prefix+"_destroy": destroy})
                class Bound(MsdaNative):
                    pass
                Bound.prefix = prefix
                case = mixed.read(ROOT / op / "cases.json")[0]
                inputs = [types.SimpleNamespace(data_ptr=lambda i=i: 100+i)
                          for i in range(len(case["input_shapes"]))]
                outputs = [types.SimpleNamespace(data_ptr=lambda i=i: 200+i)
                           for i in range(len(case["output_shapes"]))]
                fake_mlu = types.SimpleNamespace(_MLUC=types.SimpleNamespace(
                           _mlu_getCurrentRawStream=lambda _: 300))
                with patch("mixed_common.ctypes.CDLL", return_value=library), patch.dict(sys.modules, {"torch_mlu": fake_mlu}):
                    native = Bound("mock.so", case, role)
                    native.launch(inputs, outputs)
                expected = [100, 101, 102, 103, 104, None, 200, None, None, 300] if role == 0 else [100, 101, 102, 103, 104, 105, 200, 201, 202, 300]
                self.assertEqual(list(calls[0][1:]), expected)
                self.assertEqual(len(invoke.argtypes), 11)
                self.assertEqual(len(calls[0]), 11)

    def test_yaml_preserves_original_cases_and_layouts(self):
        for role, op in enumerate(OPS):
            operator = ROOT / op
            config = mixed.config_for(operator)
            old = mixed.read(operator / "cases.json")
            self.assertEqual(len(config["cases"]), len(old))
            for case, original in zip(config["cases"], old):
                for key, value in original.items():
                    self.assertEqual(case[key], value)
                self.assertTrue(set(case) - set(original) <= {"input_distribution"})
            dims = mixed.dimensions(config["cases"][0], role)
            self.assertGreater(dims["N"] if role < 3 else dims["B"], 0)

    def test_inputs_are_deterministic_and_match_case_metadata(self):
        import torch
        for role, op in enumerate(OPS):
            operator = ROOT / op
            config = mixed.config_for(operator)
            for case in config["cases"]:
                tensors = mixed.inputs_for(operator, case)
                self.assertEqual([list(t.shape) for t in tensors], case["input_shapes"])
                expected = [torch.int32 if dtype == "int32" else torch.float32
                            for dtype in mixed.INPUT_DTYPES[operator.name]]
                self.assertEqual([t.dtype for t in tensors], expected)
                again = mixed.inputs_for(operator, case)
                for left, right in zip(tensors, again):
                    self.assertTrue(torch.equal(left, right))
                for index, tensor in enumerate(tensors):
                    if expected[index] == torch.float32 and tensors:
                        self.assertGreaterEqual(tensor.min().item(), -10.0)
                        self.assertLessEqual(tensor.max().item(), 10.0)

    def test_dcn_references_match_autograd_and_boundary_offsets(self):
        import torch
        def load(op):
            spec = importlib.util.spec_from_file_location(op, ROOT / op / "torch_/ref.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
        forward = load("dcn_forward")
        backward_data = load("dcn_backward_data")
        backward_weight = load("dcn_backward_weight")
        generator = torch.Generator().manual_seed(19)
        n, hi, wi, ci, co, kh, kw = 1, 4, 4, 4, 4, 3, 3
        x = torch.rand(n, hi, wi, ci, generator=generator)
        offsets = torch.empty(n, hi, wi, kh*kw*2).uniform_(-2.5, 2.5, generator=generator)
        mask = torch.rand(n, hi, wi, kh*kw, generator=generator)
        weight = torch.rand(co, kh, kw, ci, generator=generator)
        bias = torch.rand(co, generator=generator)
        x_req = x.clone().requires_grad_()
        off_req = offsets.clone().requires_grad_()
        w_req = weight.clone().requires_grad_()
        b_req = bias.clone().requires_grad_()
        y = forward.forward_core(x_req, off_req, torch.ones_like(mask), w_req, b_req)
        grad = torch.rand_like(y)
        y.backward(grad)
        gi, go = backward_data.backward_data_core(x, offsets, weight, grad)
        torch.testing.assert_close(gi, x_req.grad, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(go, off_req.grad, atol=1e-4, rtol=1e-4)
        gw = torch.empty_like(weight)
        gb = torch.empty_like(bias)
        backward_weight.run(x, offsets, torch.ones_like(mask), grad, gw, gb)
        torch.testing.assert_close(gw, w_req.grad, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(gb, b_req.grad, atol=1e-4, rtol=1e-4)
        masked = forward.run(x, offsets, mask, weight, bias, torch.empty_like(y))
        self.assertTrue(torch.isfinite(masked).all())

    def test_msda_references_match_autograd_on_multilevel_boundaries(self):
        import torch
        def load(op):
            spec = importlib.util.spec_from_file_location(op, ROOT / op / "torch_/ref.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
        forward = load("ms_deform_attn_forward")
        backward = load("ms_deform_attn_backward")
        torch.manual_seed(13)
        b, s, h, c, l, q, p = 1, 14, 2, 2, 2, 5, 2
        value = torch.randn(b, s, h, c)
        spatial = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
        start = torch.tensor([0, 2], dtype=torch.int32)
        loc = torch.empty(b, q, h, l, p, 2).uniform_(0.05, 0.95)
        attn = torch.empty(b, q, h, l, p).uniform_(0.05, 0.95)
        out = forward.run(value, spatial, start, loc, attn, torch.empty(b, q, h, c))
        self.assertTrue(torch.isfinite(out).all())
        v_req, l_req, a_req = value.clone().requires_grad_(), loc.clone().requires_grad_(), attn.clone().requires_grad_()
        y = forward.forward_core(v_req, spatial, start, l_req, a_req)
        grad = torch.randn_like(y)
        y.backward(grad)
        gv, gsl, gaw = backward.backward_core(value, spatial, start, loc, attn, grad)
        torch.testing.assert_close(gv, v_req.grad, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(gsl, l_req.grad, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(gaw, a_req.grad, atol=1e-4, rtol=1e-4)
        gv_out, gsl_out, gaw_out = torch.empty_like(value), torch.empty_like(loc), torch.empty_like(attn)
        backward.run(value, spatial, start, loc, attn, grad, gv_out, gsl_out, gaw_out)
        torch.testing.assert_close(gv_out, gv)
        torch.testing.assert_close(gsl_out, gsl)
        torch.testing.assert_close(gaw_out, gaw)

    def test_custom_sources_are_isolated_and_use_matrix_instructions(self):
        for op in OPS:
            for relative in ("mlu_/kernel.mlu", "mlu_/adapter.py"):
                text = (ROOT / op / relative).read_text(encoding="utf-8")
                self.assertNotRegex(text, r"mluOp|cnnl|MLUOP|mixed_official|dcn_official|msda_official|official\.so")
            adapter = (ROOT / op / "mlu_/adapter.py").read_text(encoding="utf-8")
            self.assertIn("mixed_custom_runtime", adapter)
            text = (ROOT / op / "mlu_/kernel.mlu").read_text(encoding="utf-8")
            if op == "ms_deform_attn_forward":
                self.assertIn("bench_msda_small_channel<float><<<", text)
            else:
                self.assertIn("__bang_conv" if op == "ms_deform_attn_backward" else "__bang_matmul", text)
                self.assertIn("__wram__", text)
            self.assertNotRegex(text, r"mluOp|cnnl|MLUOP")

    def test_build_commands_keep_custom_library_separate(self):
        with patch.dict("os.environ", {"NEUWARE_HOME": "/sdk"}):
            for op in OPS:
                commands = mixed.build_commands(ROOT / op, Path("/workspace"))
                self.assertIn("-lcnrt", commands["custom"])
                self.assertNotIn("-lmluops", commands["custom"])
                self.assertNotIn("-lcnnl", commands["custom"])
                self.assertTrue(commands["custom"][-1].endswith("custom.so"))
                self.assertIn("-lmluops", commands["official"])
                self.assertTrue(commands["official"][-1].endswith("official.so"))

    def test_adapters_forward_and_signatures(self):
        for op in OPS:
            for folder, variant in (("mlu_", "custom"), ("official_", "official")):
                runtime = "mixed_"+variant+"_runtime"
                fake = types.ModuleType(runtime)
                calls = []
                fake.run = lambda *args: calls.append(args) or args[-1]
                with patch.dict(sys.modules, {runtime: fake}):
                    spec = importlib.util.spec_from_file_location("probe", ROOT / op / folder / "adapter.py")
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    self.assertEqual(list(inspect.signature(module.run).parameters), SIGNATURES[op])
                    args = tuple(object() for _ in SIGNATURES[op])
                    self.assertIs(module.run(*args), args[-1])
                    self.assertEqual(calls, [(ROOT / op, *args)])

    def test_dispatch_requires_matrix_and_vector_for_custom_and_dcn_official(self):
        marker = {"name": "case", "cat": "user_annotation", "ph": "X", "ts": 0, "dur": 50}
        def document(names):
            return {"traceEvents": [marker] + [{"name": name, "cat": "kernel", "ph": "X", "ts": i+1, "dur": 1}
                                                for i, name in enumerate(names)]}
        valid_custom = {
            "dcn_forward": ["bench_dcn_gather", "bench_dcn_matmul", "bench_dcn_bias_add"],
            "dcn_backward_data": ["bench_dcn_zero", "bench_dcn_matmul", "bench_dcn_scatter"],
            "dcn_backward_weight": ["bench_dcn_gather", "bench_dcn_matmul", "bench_dcn_bwd_bias"],
            "ms_deform_attn_forward": ["bench_msda_small_channel"],
            "ms_deform_attn_backward": ["bench_msda_zero", "bench_msda_backward_fast"],
        }
        for op, names in valid_custom.items():
            self.assertEqual(set(mixed.collect_dispatch(document(names), "case", op, "custom", True)), set(names))
            with self.assertRaises(ValueError):
                mixed.collect_dispatch(document(names[:-1] + ["cnnl_gemm"]), "case", op, "custom", True)
        with self.assertRaises(ValueError):
            mixed.collect_dispatch(document(valid_custom["dcn_forward"][:1]), "case", "dcn_forward", "custom", True)
        self.assertEqual(set(mixed.collect_dispatch(document(["MLUFusedMatMulGebp", "MluUnion1DcnIm2ColWithRemapDld"]),
                                                    "case", "dcn_forward", "official")),
                         {"MLUFusedMatMulGebp", "MluUnion1DcnIm2ColWithRemapDld"})
        with self.assertRaises(ValueError):
            mixed.collect_dispatch(document(["MLUFusedMatMulGebp"]), "case", "dcn_forward", "official")

    def test_official_msda_dispatch_evidence_is_not_overclaimed(self):
        marker = {"name": "case", "cat": "user_annotation", "ph": "X", "ts": 0, "dur": 20}
        def document(names):
            return {"traceEvents": [marker] + [{"name": name, "cat": "kernel", "ph": "X", "ts": 1, "dur": 1} for name in names]}
        forward_names = mixed.collect_dispatch(document(["MLUKernelMsDeformAttnForwardSmallChannel"]),
                                               "case", "ms_deform_attn_forward", "official")
        self.assertEqual(mixed.dispatch_classification("ms_deform_attn_forward", "official", forward_names),
                         mixed.OFFICIAL_VECTOR_ONLY)
        backward_names = mixed.collect_dispatch(document(["MLUUnion1KernelMsDeformAttnBackwardFastKernel"]),
                                                "case", "ms_deform_attn_backward", "official")
        self.assertEqual(mixed.dispatch_classification("ms_deform_attn_backward", "official", backward_names),
                         "matrix+vector")
        with self.assertRaises(ValueError):
            mixed.collect_dispatch(document(["unrelated_kernel"]), "case", "ms_deform_attn_backward", "official")

    def test_run_migration_and_benchmark_wire_mixed_operators(self):
        script = (ROOT / "run_migration.sh").read_text(encoding="utf-8")
        for op in OPS:
            self.assertIn(op, script)
        benchmark = (ROOT.parents[2] / "benchmark.py").read_text(encoding="utf-8")
        for op in OPS:
            self.assertIn(op, benchmark)


if __name__ == "__main__":
    unittest.main()
