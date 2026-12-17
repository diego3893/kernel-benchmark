import os,sys,json,ctypes,importlib.util
from pathlib import Path
base=Path.cwd()/"Cambricon/MLU580-X4/MLU-ops-v1.8.1"
sys.path.insert(0,str(base))
from backfill_kernel_traces import wait_idle
wait_idle(0,Path(os.environ["BENCH_WORKSPACE"])/"logs/unary-custom-only-idle.log")
import torch,torch_mlu,yaml
torch.mlu.set_device(0)
original=ctypes.CDLL
opened=[]
def guarded(name,*a,**kw):
    value=str(name)
    if any(x in value.lower() for x in ("official.so","mluops","cnnl")):
        raise RuntimeError("forbidden library: "+value)
    opened.append(value)
    return original(name,*a,**kw)
ctypes.CDLL=guarded
checks=[]
for op in ("abs","sqrt"):
    spec=importlib.util.spec_from_file_location("custom_adapter_"+op,base/op/"mlu_/adapter.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for case in yaml.safe_load((base/op/"cases.yaml").read_text())["cases"]:
        dtype=torch.float16 if case["dtype"]=="fp16" else torch.float32
        torch.manual_seed(23)
        cpu=torch.rand(case["num_elements"],dtype=torch.float32)*4-2
        if op=="sqrt":cpu=cpu.abs()
        cpu=cpu.to(dtype); x=cpu.to("mlu");out=torch.empty_like(x)
        module.run(x,out)
        torch.mlu.synchronize()
        ref=cpu.abs() if op=="abs" else cpu.sqrt()
        tol=0.002 if dtype==torch.float16 else 1e-5
        torch.testing.assert_close(out.cpu(),ref,atol=tol,rtol=tol)
        checks.append({"operator":op,"case_id":case["case_id"],"status":"PASS"})
assert "unary_official_runtime" not in sys.modules
report={"status":"PASS","mode":"fresh-process-custom-only","device":0,"checks":checks,"ctypes_libraries_opened":opened,"official_runtime_imported":False}
path=base/"results/unary-custom-only-audit-20261218.json"
path.write_text(json.dumps(report,indent=2)+"\n")
print("CUSTOM_ONLY_PASS",len(checks),opened,flush=True)
