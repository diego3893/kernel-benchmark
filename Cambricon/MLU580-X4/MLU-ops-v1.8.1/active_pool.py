"""Physical MLU card scheduler. No torch imports in the parent process."""
import json
import os
from pathlib import Path
import re
import subprocess
import time
from contextlib import ExitStack

ROOT = Path(__file__).resolve().parent


def idle_cards(snapshot):
    table, _, processes = snapshot.partition("Processes:")
    lines = table.splitlines()
    free = set()
    for i, line in enumerate(lines[:-1]):
        match = re.match(r"^\|\s*(\d+)\s+.*MLU580-X4\b", line)
        if not match or not re.search(r"\|\s*0%\s", line):
            continue
        card = int(match[1])
        if re.search(r"\|\s*0\s+MiB\s*/", lines[i+1]) and not re.search(
                rf"^\|\s*{card}\s+\S+\s+\d+\s", processes, re.M):
            free.add(card)
    return free


def snapshot():
    return subprocess.check_output(["cnmon"], text=True, timeout=15)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(path)


def lock(stack, key):
    import fcntl
    file = stack.enter_context(open(f"/tmp/kernel-benchmark-mlu580-{key}.lock", "a"))
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def read_object(path):
    try:
        value = json.loads(path.read_text(encoding="utf8"))
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value
    except (FileNotFoundError, ValueError) as exc:
        raise ValueError(f"Invalid file {path}: {exc}") from exc


def worker_status(path):
    try:
        return read_object(path)
    except ValueError as exc:
        print(f"Incomplete worker status: {exc}", flush=True)
        return {}


def complete(folder):
    status = folder/"status.json"
    labels = folder/"labels.jsonl"
    if not status.is_file() or not labels.is_file():
        return False
    info = worker_status(status)
    if info.get("status") != "passed" or not info.get("expected"):
        return False
    keys = set()
    with labels.open("rb") as source:
        for number, line in enumerate(source, 1):
            try:
                row = json.loads(line.decode("utf8"))
                key = (row["case_id"], row["solution"])
                if (key in keys or row["operator"] != folder.name or len(row["kernel_active_samples_us"]) != 32
                        or row["correctness"] != "passed" or not row["kernel_active_p50_us"] > 0):
                    return False
                keys.add(key)
            except (ValueError, KeyError, TypeError) as exc:
                print(f"Incomplete label {labels}:{number}: {exc}", flush=True)
                return False
    return (len(keys) == info["expected"] and
            keys == {(case, s) for case, _ in keys for s in ("official", "custom")})


def schedule(args):
    ports = set(read_object(ROOT/"local_ports.json")["operators"])
    yaml_ops = {p.parent.name for p in ROOT.glob("*/cases.yaml")}
    names = ports | yaml_ops
    if names != {p.parent.name for p in ROOT.glob("*/cases.json")} or ports & yaml_ops:
        raise ValueError("Migration manifests disagree with operator directories")
    selected = set(args.operator or ["mluops/"+op for op in names])
    unknown = selected - {"mluops/"+op for op in names}
    if unknown:
        raise ValueError(f"Unconfigured operators: {sorted(unknown)}")
    ops = sorted(key.split("/")[1] for key in selected)
    cards = set(args.devices or range(8))
    workspace = args.workspace.resolve()
    dest = ROOT/"results"/"active"/args.run_id
    print(f"Active run {args.run_id}, operators={len(ops)}, eligible={sorted(cards)}, output={dest}", flush=True)
    if args.dry_run:
        print(" ".join(ops))
        return 0
    if args.resume and not dest.is_dir():
        raise ValueError("Cannot resume missing run")
    dest.mkdir(parents=True, exist_ok=args.resume)
    with ExitStack() as stack:
        if not lock(stack, "run-"+args.run_id):
            raise ValueError("This run ID is already active")
        manifest = dest/"plan.json"
        if args.resume:
            saved = read_object(manifest)
            if not isinstance(saved.get("operators"), list) or not saved["operators"]:
                raise ValueError(f"Invalid operator list in {manifest}")
            if not args.operator:
                ops = saved["operators"]
            if sorted(ops) != saved["operators"] or not set(ops) <= names:
                raise ValueError("Resume requires the same operator selection")
        else:
            save(manifest, {"operators": ops, "metric": "kernel_active_p50_us", "samples": 32,
                            "warmup": 50, "event_batches": 5, "calls_per_batch": 100, "pmu": False})
        if args.build:
            subprocess.run(["bash", str(ROOT/"build_upstream.sh")], check=True,
                           env=dict(os.environ, BENCH_WORKSPACE=str(workspace), MLUOPS_OPERATORS=";".join(ops)))
        statuses = {}
        for op in ops:
            if args.resume and complete(dest/op):
                statuses[op] = "passed"
        pending = [op for op in ops if op not in statuses]
        if args.resume:
            print(f"Resume: {len(statuses)}/{len(ops)} complete, pending: {pending}", flush=True)
        active = {}
        last = time.monotonic()
        try:
            while pending or active:
                for card, (proc, op, resources) in list(active.items()):
                    code = proc.poll()
                    if code is None:
                        continue
                    resources.close()
                    del active[card]
                    passed = code == 0 and complete(dest/op)
                    if not passed and code:
                        path = dest/op/"status.json"
                        if worker_status(path).get("status") in (None, "running"):
                            save(path, {"status": "failed", "returncode": code, "card": card})
                    statuses[op] = "passed" if passed else "failed"
                    print(f"{statuses[op]} {op} card={card} code={code}", flush=True)
                    last = time.monotonic()
                if pending and cards - active.keys():
                    free = (idle_cards(snapshot()) & cards) - active.keys()
                    for card in sorted(free):
                        if not pending:
                            break
                        with ExitStack() as resources:
                            if not lock(resources, f"card-{card}"):
                                continue
                            op = next((name for name in pending if lock(resources, "op-"+name)), None)
                            if not op or card not in idle_cards(snapshot()):
                                continue
                            folder = dest/op
                            folder.mkdir(exist_ok=True)
                            log = resources.enter_context((folder/"worker.log").open("a"))
                            save(folder/"status.json", {"status": "running", "card": card})
                            env = dict(os.environ, BENCH_WORKSPACE=str(workspace), MLU_VISIBLE_DEVICES=str(card))
                            proc = subprocess.Popen(["bash", str(ROOT/"active_worker.sh"), op, str(card), str(folder)],
                                                    env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                            active[card] = (proc, op, resources.pop_all())
                            pending.remove(op)
                            print(f"START {op} card={card}", flush=True)
                if not active and pending and time.monotonic()-last >= args.idle_timeout:
                    print(f"Idle card timeout, pending: {pending}", flush=True)
                    break
                if pending or active:
                    time.sleep(2 if active else 5)
        finally:
            import signal
            for proc, op, resources in active.values():
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                    except ProcessLookupError:
                        pass
                resources.close()
            failed = [op for op in ops if statuses.get(op) != "passed"]
            total = 0
            combined = dest/"labels.tmp"
            with combined.open("w", encoding="utf8") as target:
                for op in ops:
                    if statuses.get(op) == "passed":
                        with (dest/op/"labels.jsonl").open(encoding="utf8") as source:
                            for line in source:
                                target.write(line.rstrip("\n")+"\n")
                                total += 1
            combined.replace(dest/"labels.jsonl")
            save(dest/"summary.json", {"passed": len(ops)-len(failed), "total": len(ops),
                                       "labels": total, "failed_or_pending": failed, "statuses": statuses})
        print(f"Passed {len(ops)-len(failed)}/{len(ops)}. Failed or pending: {failed}", flush=True)
        return int(bool(failed))
