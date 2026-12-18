"""Device acceptance of exported DPS adapters, including irregular sparse workloads."""
import os,sys,json,ctypes,importlib.util
from pathlib import Path
base=Path.cwd()/"Cambricon/MLU580-X4/MLU-ops-v1.8.1"
sys.path.insert(0,str(base))
import sparse_migration as s
s.wait_idle(0,base/"results/mixed-isolated-adapter-idle.log")
import torch,torch_mlu
torch.mlu.set_device(0)
original=ctypes.CDLL;opened=[]
def guarded(name,*args,**kw):
    value=str(name)
    if any(x in value.lower() for x in ("official.so","mluops","cnnl")):raise RuntimeError("Forbidden library "+value)
    opened.append(value);return original(name,*args,**kw)
ctypes.CDLL=guarded
checks=[]
for role,opname in enumerate(s.OPS):
    op=base/opname
    spec=importlib.util.spec_from_file_location(opname+"_adapter",op/"mlu_/adapter.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    ref=s.reference(op)
    def check(tensors,counts,shape,case_id):
        expected=ref(*tensors,counts,torch.empty(shape))
        device=[t.to("mlu") for t in tensors];y=torch.empty(shape,device="mlu")
        module.run(*device,counts,y);torch.mlu.synchronize()
        torch.testing.assert_close(y.cpu(),expected,atol=.003,rtol=.003)
        checks.append({"operator":opname,"case_id":case_id,"status":"PASS","max_absolute_error":(y.cpu()-expected).abs().max().item()})
    for case in s.config_for(op)["cases"]:
        tensors,counts=s.inputs_for(op,case);check(tensors,counts,case["output_shapes"][0],case["case_id"])
    for n,ci,co in [(7,3,5),(17,17,65),(67,65,17),(129,8,16)]:
        torch.manual_seed(55);offsets=2;counts=[n-1,max(1,n//2)]
        a=torch.randn(n,ci);w=torch.randn(offsets,ci,co);g=torch.randn(n,co)
        pairs=torch.stack([torch.stack([torch.randperm(n),torch.randperm(n)]) for _ in range(offsets)]).int()
        inputs=([a,w.view(1,1,offsets,ci,co),pairs] if role==0 else
                [g,w.view(1,offsets,ci,co),pairs] if role==1 else [a,g,pairs])
        shape=(n,co) if role==0 else (n,ci) if role==1 else (1,offsets,ci,co)
        check(inputs,counts,shape,f"irregular_n{n}_ci{ci}_co{co}")
assert "sparse_official_runtime" not in sys.modules
report={"status":"PASS","mode":"custom-only-fresh-process","checks":checks,"ctypes_libraries_opened":opened,"official_runtime_imported":False}
(base/"results/mixed-isolated-adapter-audit-20261218.json").write_text(json.dumps(report,indent=2)+"\n")
print("CUSTOM_DPS_PASS",len(checks),flush=True)
