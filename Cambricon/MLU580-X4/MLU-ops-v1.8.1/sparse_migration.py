"""Sparse convolution suites: own vector kernels and CNNL GEMM vs official MLU-OPS."""
import argparse
import ctypes
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import time
import uuid

from migration import ROOT, REPO, UPSTREAM, DeviceMonitor, wait_idle, digest, write, read, jsonl, measure, audit_gtest
from backfill_kernel_traces import kernel_names

OPS = ("indice_convolution_forward", "indice_convolution_backward_data", "indice_convolution_backward_filter")


def config_for(operator):
    import yaml
    config = yaml.safe_load((operator / "cases.yaml").read_text())
    if config["operator"] != operator.name or operator.name not in OPS or not config["cases"]:
        raise ValueError("Invalid sparse suite")
    if len({c["case_id"] for c in config["cases"]}) != len(config["cases"]):
        raise ValueError("Duplicate case IDs")
    for c in config["cases"]:
        params = next(iter(c["parameters"].values()))
        if c["operator"] != operator.name or int(params["inverse"]) or int(params["sub_m"]):
            raise ValueError("Only inverse=0, sub_m=0 supported")
        if any(t["dtype"] != "fp32" for t in c["inputs"][:2]):
            raise ValueError("Sparse migration currently supports fp32")
        if len(params["indice_num"]) != c["input_shapes"][2][0] or any(int(v)<=0 for v in params["indice_num"]):
            raise ValueError("Require positive active pairs per offset")
    return config


def dimensions(case, role):
    n = case["input_shapes"][2][2]
    ci = case["output_shapes"][0][-1] if role == 1 else case["input_shapes"][0][-1]
    co = case["input_shapes"][0][-1] if role == 1 else case["output_shapes"][0][-1]
    if role == 2:
        co = case["input_shapes"][1][-1]
    counts = list(map(int, next(iter(case["parameters"].values()))["indice_num"]))
    return n, ci, co, counts


def inputs_for(operator, case):
    import torch
    tensors = []
    # Preserve exact explicit integer inputs from the immutable Prototxt.
    text = (ROOT / "cases" / case["case_path"]).read_text()
    values = list(map(int, re.findall(r"value_l:\s*(-?\d+)", text)))
    for i, shape in enumerate(case["input_shapes"]):
        if i == 2:
            tensor = torch.tensor(values, dtype=torch.int32).reshape(shape)
        else:
            # Record this generator explicitly; official GTest has its own RNG.
            tensor = torch.empty(shape).uniform_(0.125, 0.875, generator=torch.Generator().manual_seed(23+i))
        tensors.append(tensor.contiguous())
    n, ci, co, counts = dimensions(case, OPS.index(operator.name))
    for offset, count in enumerate(counts):
        for side in (0, 1):
            indices = tensors[2][offset, side, :count]
            if indices.numel()!=indices.unique().numel() or indices.min()<0 or indices.max()>=n:
                raise ValueError("Invalid or duplicate active sparse indices")
    return tensors, counts


def reference(operator):
    spec = importlib.util.spec_from_file_location(operator.name + "_reference", operator / "torch_/ref.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run


def build(operator, workspace):
    source = Path(os.environ.get("ZCX_MLU_OPS_SOURCE", workspace / "mlu-ops-v1.8.1"))
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM:
        raise ValueError("Wrong upstream commit")
    subprocess.run(["git", "-C", str(source), "diff", "--quiet", "HEAD", "--"], check=True)
    upstream = workspace / ".checks/mlu-ops-v1.8.1-configure"
    target = workspace / "build/migration" / operator.name
    target.mkdir(parents=True, exist_ok=True)
    library = target / "kernel.so"
    cnnl_headers = list((workspace / "tools").rglob("cnnl.h"))
    if not cnnl_headers:
        raise ValueError("Missing CNNL header")
    command = ["cncc", "--bang-mlu-arch=mtp_613", "-O3", "-shared", "-fPIC", "-std=c++14",
               str(operator / "mlu_/kernel.mlu"), "-I" + str(source), "-I" + str(cnnl_headers[0].parent),
               "-L" + str(upstream / "lib"), "-lmluops", "-lcnnl", "-lcnrt", "-o", str(library)]
    if os.environ.get("CAMBRICON_GCC_TOOLCHAIN"):
        command.append("--gcc-toolchain=" + os.environ["CAMBRICON_GCC_TOOLCHAIN"])
    with (target / "build.log").open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    metadata = {"command": command, "library_sha256": digest(library), "upstream_commit": revision,
                "upstream_library_sha256": digest(upstream / "lib/libmluops.so.1"),
                "source_sha256": {"mlu_/kernel.mlu": digest(operator / "mlu_/kernel.mlu"), "../sparse_native.h": digest(ROOT / "sparse_native.h")},
                "custom_matrix_backend": "CNNL FP32 MatMul; TF32 disabled", "custom_vector_backend": "independent BANG C gather/scatter/zero"}
    linked = subprocess.check_output(["ldd", str(library)], text=True)
    if "not found" in linked:
        raise ValueError("Unresolved native runtime library")
    metadata["linked_libraries"] = {name: {"path": path, "sha256": digest(Path(path))}
                                     for name, path in re.findall(r"(lib(?:cnnl|cnrt|mluops)[^\s]*)\s+=>\s+(/\S+)", linked)}
    metadata["cncc_version"] = subprocess.check_output(["cncc", "--version"], text=True).strip()
    write(target / "build.json", metadata)
    return library, metadata


class Native:
    def __init__(self, library, case, role):
        self.lib = ctypes.CDLL(str(library))
        p = ctypes.c_void_p
        self.lib.sparse_create.argtypes = [ctypes.POINTER(p), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
        self.lib.sparse_launch.argtypes = [p, ctypes.c_int, p, p, p, p, p]
        self.lib.sparse_destroy.argtypes = [p]
        self.context = p()
        n, ci, co, counts = dimensions(case, role)
        self.counts = (ctypes.c_int64 * len(counts))(*counts)
        self.check(self.lib.sparse_create(ctypes.byref(self.context), n, ci, co, len(counts), self.counts))

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"Sparse native status {status}")

    def launch(self, selector, tensors, output):
        import torch_mlu
        queue = torch_mlu._MLUC._mlu_getCurrentRawStream(0)
        self.check(self.lib.sparse_launch(self.context, selector, *(t.data_ptr() for t in tensors), output.data_ptr(), queue))

    def close(self):
        self.check(self.lib.sparse_destroy(self.context))


_CACHE = {}


def adapter_run(operator, selector, a, b, pairs, counts, output):
    import torch
    if hasattr(counts, "device"):
        if counts.device.type != "cpu":
            raise ValueError("counts is host metadata; pass a CPU int64 tensor or list")
        counts = counts.tolist()
    if a.dtype!=torch.float32 or b.dtype!=torch.float32 or pairs.dtype!=torch.int32 or output.dtype!=torch.float32:
        raise ValueError("Expected fp32 tensors and int32 indices")
    if any(not t.is_contiguous() or t.device!=a.device or t.device.type!="mlu" for t in (a,b,pairs,output)):
        raise ValueError("Expected contiguous tensors on one MLU device")
    case = {"input_shapes": [list(a.shape),list(b.shape),list(pairs.shape)], "output_shapes": [list(output.shape)],
            "parameters": {"param": {"indice_num": counts}}}
    key = (operator.name, str(a.device), tuple(a.shape),tuple(b.shape),tuple(output.shape),tuple(counts))
    if key not in _CACHE:
        workspace = Path(os.environ.get("BENCH_WORKSPACE", REPO.parent))
        _CACHE[key] = Native(workspace / "build/migration" / operator.name / "kernel.so", case, OPS.index(operator.name))
    _CACHE[key].launch(selector, [a,b,pairs], output)
    return output


def collect_dispatch(document, marker, custom):
    events = document["traceEvents"]
    ranges = [e for e in events if e.get("name")==marker and e.get("cat")=="user_annotation" and e.get("ph")=="X"]
    if len(ranges)!=1:
        raise ValueError("Missing unique trace marker")
    w = ranges[0]
    names = dict(kernel_names({"traceEvents": [e for e in events if w["ts"]<=e.get("ts",-1)<=w["ts"]+w["dur"]]}))
    matrix = any(re.search(r"gemm|matmul|gemv", name, re.I) for name in names)
    vector = any(re.search(r"gather|scatter|fill|zero|transpose|add", name, re.I) for name in names)
    if not names or not matrix or not vector:
        raise ValueError(f"Mixed matrix/vector dispatch not established: {names}")
    if custom and not all(any(prefix in name for name in names) for prefix in ["zcx_sparse_gather", "zcx_sparse_scatter"]):
        raise ValueError("Missing custom vector kernels")
    return names


def evaluate(operator, args):
    config = config_for(operator)
    output = operator / "results" / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    monitor = None
    try:
        if os.environ.get("MLU_VISIBLE_DEVICES") != str(args.device):
            raise ValueError("Set exactly the selected physical card in MLU_VISIBLE_DEVICES")
        write(output / "config.json", config)
        (output / "cases.yaml").write_bytes((operator / "cases.yaml").read_bytes())
        for i in range(3):
            wait_idle(args.device, output / f"idle-before-{i}.log"); time.sleep(1)
        library, metadata = build(operator, args.workspace)
        write(output / "build.json", metadata)
        (output / "build.log").write_bytes(library.with_name("build.log").read_bytes())
        import benchmark
        job = benchmark.Job("mluops", operator)
        if args.official_gtest_index:
            index = args.official_gtest_index.resolve()
            old = read(index)
            if read(index.parent / old["manifest"]) != config["cases"] or list(map(int, old["physical_cards"])) != [args.device]:
                raise ValueError("Reused GTest identity mismatch")
        else:
            staged = args.workspace / "build/migration" / operator.name / ("gtest-inputs-" + args.run_id)
            staged.mkdir(parents=True, exist_ok=True)
            for case in config["cases"]:
                relative = Path(case["case_path"])
                if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != operator.name:
                    raise ValueError("Unsafe sparse case path")
                original = ROOT / "cases" / relative
                if digest(original) != case["case_sha256"]:
                    raise ValueError("YAML/Prototxt fingerprint mismatch")
                target = staged / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(original.read_bytes())
            write(staged / "manifest.json", config["cases"])
            env = dict(os.environ, BENCH_WORKSPACE=str(args.workspace), CASE_DIR=str(staged), CASE_MANIFEST=str(staged / "manifest.json"))
            benchmark.run_job(job, "mlu580-x4", args.run_id+"-gtest", [args.device], config["cases"], env)
            index = operator / "results" / (args.run_id+"-gtest") / "index.json"
        write(output / "official-gtest.json", {"index": os.path.relpath(index,output).replace(os.sep,"/"), "sha256": digest(index)})
        wait_idle(args.device, output / "idle-after-gtest.log")
        # GTest has its own idle gates and monitor. Start the direct-run monitor
        # after short-lived profiler children exit, so a CNMon/ps race cannot
        # misclassify an already exited GTest child as a foreign process.
        monitor = DeviceMonitor(args.device, output / "device-monitor.jsonl"); monitor.start()
        import torch
        import torch_mlu
        from safetensors.torch import save_file
        ref = reference(operator)
        role, protocol = config["role"], config["protocol"]
        environment = {"hardware":torch.mlu.get_device_name(),"libs":{"torch":torch.__version__,"torch_mlu":torch_mlu.__version__,"mlu_ops":"1.8.1"}}
        write(output / "environment.json", {**environment,"physical_card":args.device,"protocol":protocol,"pid":os.getpid()})
        labels, observations, traces, workloads = [], [], [], []
        definition = {"name":operator.name+"_fp32", "op_type":operator.name,"tags":["compute:matrix+vector"],
                      "axes": {k:{"type":"var"} for k in ["N","CI","CO","OFFSETS"]},
                      "reference":(operator / "torch_/ref.py").read_text(),
                      "inputs":{"a":{"shape":None,"dtype":"float32"},"b":{"shape":None,"dtype":"float32"},"pairs":{"shape":["OFFSETS","TWO","N"],"dtype":"int32"},"counts":{"shape":None,"dtype":"int64"}},
                      "outputs":{"output":{"shape":None,"dtype":"float32"}},
                      "mlu_extension":{"host_inputs":["counts"],"scope":"inverse=0, sub_m=0, positive unique indices; FP32"}}
        definition["axes"]["TWO"]={"type":"const","value":2}
        # Fix tensor contracts for each role; filter spatial axes are [1,1,OFFSETS] or [1,OFFSETS].
        definition["axes"]["ONE"]={"type":"const","value":1}
        definition["inputs"]["a"]["shape"]=["N","CO" if role==1 else "CI"]
        definition["inputs"]["b"]["shape"]=["N","CO"] if role==2 else (["ONE","ONE","OFFSETS","CI","CO"] if role==0 else ["ONE","OFFSETS","CI","CO"])
        definition["inputs"]["counts"]["shape"]=["OFFSETS"]
        definition["outputs"]["output"]["shape"]=["ONE","OFFSETS","CI","CO"] if role==2 else ["N","CO" if role==0 else "CI"]
        write(output / "definitions" / (definition["name"]+".json"),definition)
        trace_jobs=[]
        for case in config["cases"]:
            monitor.check()
            tensors, counts = inputs_for(operator,case)
            n,ci,co,_ = dimensions(case,role)
            blob=output / "blob" / (case["case_id"]+".safetensors");blob.parent.mkdir(exist_ok=True)
            save_file(dict(zip(["a","b","pairs"],tensors),counts=torch.tensor(counts,dtype=torch.int64)),str(blob))
            workload={"uuid":str(uuid.uuid5(uuid.NAMESPACE_URL,operator.name+":"+case["case_id"]+":"+digest(blob))),
                      "axes":{"N":n,"CI":ci,"CO":co,"OFFSETS":len(counts)},
                      "inputs":{name:{"type":"safetensors","path":blob.relative_to(output).as_posix(),"tensor_key":name} for name in ["a","b","pairs","counts"]}}
            workloads.append({"definition":definition["name"],"workload":workload,"solution":None,"evaluation":None})
            expected=ref(*tensors,counts,torch.empty(case["output_shapes"][0]))
            device=[t.to("mlu") for t in tensors]; y=torch.empty(case["output_shapes"][0],device="mlu")
            native=Native(library,case,role)
            reference_means=measure(lambda:ref(*device,counts,y),protocol)
            for selector,solution in enumerate(["official","custom"]):
                call=lambda selector=selector:native.launch(selector,device,y)
                call();torch.mlu.synchronize();actual=y.cpu()
                torch.testing.assert_close(actual,expected,atol=protocol["atol"],rtol=protocol["rtol"])
                error=(actual-expected).abs(); absolute=error.max().item();relative=(error/expected.abs().clamp_min(1e-30)).max().item()
                means=measure(call,protocol);name=operator.name+"_"+solution+"_mlu580"
                row={"case_id":case["case_id"],"operator":operator.name,"solution":solution,"solution_id":name,"definition":definition["name"],"physical_card":args.device,
                     "device_latency_us":statistics.median(means),"device_mean_latency_us":statistics.mean(means),"batch_means_us":means,"reference_batch_means_us":reference_means,
                     "reference_latency_us":statistics.mean(reference_means),"max_absolute_error":absolute,"max_relative_error":relative,"correctness":"passed","workload":workload}
                labels.append(row)
                for i,value in enumerate(means,1):observations.append({"case_id":case["case_id"],"solution":solution,"batch":i,"calls":protocol["calls_per_batch"],"device_mean_us":value,"reference_mean_us":reference_means[i-1],"correctness":"passed"})
                trace_jobs.append((case,solution,selector))
                print(f"PASSED {case['case_id']} {solution} {statistics.median(means):.4f} us",flush=True)
            native.close()
        jsonl(output/"observations.jsonl",observations);jsonl(output/"workloads.jsonl",workloads)
        activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.PrivateUse1]
        with torch.profiler.profile(activities=activities) as profiler:
            for case,solution,selector in trace_jobs:
                tensors,counts=inputs_for(operator,case);device=[t.to("mlu") for t in tensors];y=torch.empty(case["output_shapes"][0],device="mlu");native=Native(library,case,role)
                torch.mlu.synchronize()
                with torch.profiler.record_function("mixed:"+case["case_id"]+":"+solution):native.launch(selector,device,y);torch.mlu.synchronize()
                native.close()
        profiler.export_chrome_trace(str(output/"dispatch.chrome.json"));document=read(output/"dispatch.chrome.json")
        for row in labels:
            row["kernel_trace"]=collect_dispatch(document,"mixed:"+row["case_id"]+":"+row["solution"],row["solution"]=="custom")
            row["kernel_trace_source"]="pytorch_mlu_activity"
            traces.append({"definition":definition["name"],"solution":row["solution_id"],"workload":row["workload"],"evaluation":{"status":"PASSED","log":"CPU reference and independent mixed-kernel dispatch passed; "+row["case_id"],
                           "correctness":{"max_absolute_error":row["max_absolute_error"],"max_relative_error":row["max_relative_error"]},
                           "performance":{"latency_ms":row["device_mean_latency_us"]/1000,"reference_latency_ms":row["reference_latency_us"]/1000,"speedup_factor":row["reference_latency_us"]/row["device_mean_latency_us"]},
                           "environment":environment,"timestamp":datetime.now(timezone.utc).isoformat()}})
        jsonl(output/"labels.jsonl",labels);jsonl(output/"traces.jsonl",traces)
        for selector,solution in enumerate(["official","custom"]):
            sources=[]
            for p in [operator/"mlu_/kernel.mlu",operator/("official_" if selector==0 else "mlu_")/"adapter.py",ROOT/"sparse_native.h",Path(__file__),ROOT/"migration.py",ROOT/"backfill_kernel_traces.py",ROOT/"summarize.py",REPO/"benchmark.py"]:
                if p == REPO / "benchmark.py":
                    sources.append({"path":"benchmark.py","content":p.read_text()})
                    continue
                sources.append({"path":p.relative_to(ROOT).as_posix(),"content":p.read_text()})
            write(output/"solutions"/(operator.name+"_"+solution+"_mlu580.json"),{"name":operator.name+"_"+solution+"_mlu580","definition":definition["name"],"author":"Cambricon" if selector==0 else "kernel-benchmark",
                  "spec":{"language":"python","target_hardware":["CAMBRICON_MLU580_X4"],"entry_point":operator.name+"/"+("official_" if selector==0 else "mlu_")+"/adapter.py::run","destination_passing_style":True,"dependencies":["CNNL","MLU-OPS==1.8.1"]},
                  "sources":sources,"mlu_extension":{"custom_matrix_backend":"CNNL FP32 MatMul, TF32 disabled","custom_vector_backend":"independent BANG C","upstream_runner_supported":False}})
        monitor.stop();monitor.check()
        write(output/"protocol.json",{**protocol,"timing_method":"mlu_graph_events","latency_ms_statistic":"mean_of_batch_means","device_latency_us_statistic":"median_of_batch_means","refresh_cache":False,"allocation_in_timing":False})
        write(output/"artifacts.sha256.json",{p.relative_to(output).as_posix():digest(p) for p in output.rglob('*') if p.is_file()})
        report=verify(operator,output);write(output/"acceptance.json",report)
        write(operator/"migration.json",{"status":"accepted","run_id":args.run_id,"index":f"results/{args.run_id}/acceptance.json","labels":f"results/{args.run_id}/labels.jsonl","traces":f"results/{args.run_id}/traces.jsonl"})
        return 0
    except Exception as error:
        write(output/"failure.json",{"status":"FAILED","error":repr(error)});raise
    finally:
        if monitor and monitor.thread.is_alive():monitor.stop()


def verify(operator,output):
    config=read(output/"config.json")
    def rows(name):return [json.loads(line) for line in (output/name).read_text().splitlines()]
    hashes=read(output/"artifacts.sha256.json")
    for name,value in hashes.items():
        if Path(name).is_absolute() or '..' in Path(name).parts or digest(output/name)!=value:raise ValueError("Artifact hash mismatch")
    labels=rows("labels.jsonl");obs=rows("observations.jsonl");traces=rows("traces.jsonl")
    expected={(c['case_id'],s) for c in config['cases'] for s in ['official','custom']}
    if {(r['case_id'],r['solution']) for r in labels}!=expected or len(labels)!=len(expected) or len(obs)!=len(labels)*5 or len(traces)!=len(labels):raise ValueError("Incomplete sparse result grid")
    document=read(output/"dispatch.chrome.json")
    for row,trace in zip(labels,traces):
        matches=[o for o in obs if (o['case_id'],o['solution'])==(row['case_id'],row['solution'])];means=[o['device_mean_us'] for o in matches]
        if len(means)!=5 or statistics.median(means)!=row['device_latency_us'] or statistics.mean(means)!=row['device_mean_latency_us']:raise ValueError("Timing inconsistency")
        if {o['batch'] for o in matches}!=set(range(1,6)) or any(o['calls']!=100 or o['correctness']!='passed' or not math.isfinite(o['device_mean_us']) or o['device_mean_us']<=0 for o in matches):raise ValueError('Invalid batch protocol')
        if collect_dispatch(document,'mixed:'+row['case_id']+':'+row['solution'],row['solution']=='custom')!=row['kernel_trace']:raise ValueError("Mixed dispatch mismatch")
        if trace['workload']!=row['workload'] or trace['solution']!=row['solution_id'] or trace['evaluation']['performance']['latency_ms']!=statistics.mean(means)/1000:raise ValueError("Trace link mismatch")
        if trace['evaluation']['status']!='PASSED' or row['correctness']!='passed':raise ValueError('Incorrect solution status')
        if not all(math.isfinite(row[k]) and row[k]>=0 for k in ['max_absolute_error','max_relative_error']):raise ValueError('Invalid error metrics')
        if row['max_absolute_error']>config['protocol']['atol'] and row['max_relative_error']>config['protocol']['rtol']:raise ValueError("Numerical check failed")
        solution=read(output/'solutions'/(row['solution_id']+'.json'));definition=read(output/'definitions'/(row['definition']+'.json'))
        if trace['definition']!=definition['name'] or solution['definition']!=definition['name']:raise ValueError('Definition linkage mismatch')
        blobs={desc['path'] for desc in row['workload']['inputs'].values()}
        if len(blobs)!=1:raise ValueError('Expected one immutable tensor bundle')
        blob=next(iter(blobs))
        if blob not in hashes:raise ValueError('Input bundle is not hashed')
        with (output/blob).open('rb') as stream:
            size=struct.unpack('<Q',stream.read(8))[0];header=json.loads(stream.read(size))
        case=next(c for c in config['cases'] if c['case_id']==row['case_id'])
        n,ci,co,counts=dimensions(case,config['role'])
        shapes=dict(zip(['a','b','pairs','counts'],case['input_shapes']+[[len(counts)]]))
        for name,shape in shapes.items():
            expected_dtype='I32' if name=='pairs' else 'I64' if name=='counts' else 'F32'
            if header[name]['shape']!=shape or header[name]['dtype']!=expected_dtype:raise ValueError('Input shape/dtype mismatch')
        if row['workload']['axes']!={'N':n,'CI':ci,'CO':co,'OFFSETS':len(counts)}:raise ValueError('Workload axes mismatch')
    samples=rows('device-monitor.jsonl')
    if not samples or any(s['foreign_on_test_card'] for s in samples):raise ValueError("Device monitor invalid")
    g=read(output/'official-gtest.json');index=(output/g['index']).resolve()
    if digest(index)!=g['sha256']:raise ValueError("GTest index changed")
    count=audit_gtest(index,config)
    return {'status':'PASSED','operator':operator.name,'cases':len(config['cases']),'labels':len(labels),'batch_records':len(obs),'traces':len(traces),'mixed_dispatch_labels':len(labels),'gtest_trace_artifacts_hashed':count,'monitor_samples':len(samples),'foreign_process_samples':0,'custom_matrix_backend':'CNNL FP32 MatMul','custom_vector_backend':'independent BANG C','upstream_flashinfer_runner_supported':False}


def main(operator):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,default=Path(os.environ.get('BENCH_WORKSPACE',REPO.parent)))
    parser.add_argument('--device',type=int,default=0);parser.add_argument('--run-id',default=datetime.now(timezone.utc).strftime('mixed-%Y%m%dT%H%M%SZ'))
    parser.add_argument('--verify',type=Path);parser.add_argument('--list',action='store_true');parser.add_argument('--official-gtest-index',type=Path)
    args=parser.parse_args()
    if args.verify:print(json.dumps(verify(operator,args.verify.resolve()),indent=2));return 0
    config=config_for(operator)
    if args.list:print(json.dumps({'operator':operator.name,'cases':len(config['cases']),'compute':'matrix+vector'}));return 0
    if args.device not in range(8) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',args.run_id):parser.error('Invalid card or run ID')
    args.workspace=args.workspace.resolve()
    return evaluate(operator,args)
