import importlib.util
from pathlib import Path
import sys
import unittest
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "Cambricon/MLU580-X4/MLU-ops-v1.8.1"
sys.path.insert(0, str(ROOT))
import sparse_migration as sparse


class SparseTests(unittest.TestCase):
    def test_yaml_preserves_twelve_cases_per_operator(self):
        for op in sparse.OPS:
            operator = ROOT / op
            config = sparse.config_for(operator)
            self.assertEqual(config['cases'], sparse.read(operator / 'cases.json'))
            self.assertEqual(len(config['cases']), 12)

    def test_reference_handles_permutations_partial_pairs_and_offset_accumulation(self):
        import torch
        generator = torch.Generator().manual_seed(55)
        n, ci, co, offsets = 7, 3, 5, 2
        features = torch.randn(n, ci, generator=generator)
        filters = torch.randn(offsets, ci, co, generator=generator)
        grad = torch.randn(n, co, generator=generator)
        counts = [5, 3]
        pairs = torch.stack([torch.stack([torch.randperm(n, generator=generator), torch.randperm(n, generator=generator)]) for _ in range(offsets)]).int()
        expected = [torch.zeros(n, co), torch.zeros(n, ci), torch.zeros(offsets, ci, co)]
        for o, count in enumerate(counts):
            for i in range(count):
                src, dst = pairs[o, :, i]
                for c in range(ci):
                    for d in range(co):
                        expected[0][dst, d] += features[src, c]*filters[o, c, d]
                        expected[1][src, c] += grad[dst, d]*filters[o, c, d]
                        expected[2][o, c, d] += features[src, c]*grad[dst, d]
        inputs = [(features, filters.view(1, 1, offsets, ci, co)), (grad, filters.view(1, offsets, ci, co)), (features, grad)]
        for role, op in enumerate(sparse.OPS):
            result = sparse.reference(ROOT/op)(*inputs[role], pairs, counts, torch.empty_like(expected[role]))
            torch.testing.assert_close(result, expected[role])

    def test_dispatch_requires_both_matrix_and_vector_stages(self):
        marker = {'name':'case', 'cat':'user_annotation', 'ph':'X', 'ts':0, 'dur':20}
        kernels = [{'name':name, 'cat':'kernel', 'ph':'X', 'ts':i+1, 'dur':1}
                   for i,name in enumerate(['zcx_sparse_gather', 'cnnl_gemm_float', 'zcx_sparse_scatter'])]
        self.assertEqual(len(sparse.collect_dispatch({'traceEvents':[marker,*kernels]}, 'case', True)), 3)
        for subset in ([kernels[0],kernels[2]], [kernels[1]]):
            with self.assertRaises(ValueError):
                sparse.collect_dispatch({'traceEvents':[marker,*subset]}, 'case', True)

    def test_isolated_source_bundles_and_matrix_primitive(self):
        for op in sparse.OPS:
            for path in [ROOT/op/'mlu_/kernel.mlu', ROOT/op/'mlu_/adapter.py', ROOT/'sparse_custom.h', ROOT/'sparse_custom_runtime.py', ROOT/'sparse_common.py']:
                self.assertNotRegex(path.read_text(), r'cnnl|mluOp|sparse_official|sparse_native')
            text=(ROOT/'sparse_custom.h').read_text()
            self.assertIn('__bang_matmul', text)
            self.assertIn('__wram__', text)

    def test_adapters_forward_all_inputs(self):
        for op in sparse.OPS:
            for folder, variant in [('mlu_', 'custom'), ('official_', 'official')]:
                runtime='sparse_'+variant+'_runtime'; fake=types.ModuleType(runtime); calls=[]
                fake.run=lambda *args: calls.append(args) or args[-1]
                with patch.dict(sys.modules, {runtime:fake}):
                    spec=importlib.util.spec_from_file_location('probe', ROOT/op/folder/'adapter.py')
                    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
                    args=tuple(object() for _ in range(5))
                    self.assertIs(module.run(*args), args[-1]);self.assertEqual(calls, [(ROOT/op, *args)])

    def test_isolated_dispatch_rejects_library_matrix_kernel(self):
        marker={'name':'case', 'cat':'user_annotation', 'ph':'X', 'ts':0, 'dur':20}
        def doc(matrix):
            return {'traceEvents':[marker]+[{'name':name, 'cat':'kernel', 'ph':'X', 'ts':i+1, 'dur':1} for i,name in enumerate(['zcx_sparse_gather', matrix, 'zcx_sparse_scatter'])]}
        self.assertEqual(len(sparse.collect_dispatch(doc('zcx_sparse_matmul'), 'case', True, True)), 3)
        with self.assertRaises(ValueError): sparse.collect_dispatch(doc('cnnl_gemm'), 'case', True, True)

    def test_entry_point_signatures(self):
        import inspect
        for op in sparse.OPS:
            for folder in ['official_', 'mlu_']:
                spec = importlib.util.spec_from_file_location(op+folder, ROOT/op/folder/'adapter.py')
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                self.assertEqual(list(inspect.signature(module.run).parameters), ['a','b','pairs','counts','output'])


if __name__ == '__main__':
    unittest.main()
