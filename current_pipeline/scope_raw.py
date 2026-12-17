#!/usr/bin/env python3
"""Validated raw RGB(+D) SCOPE inference. All artifacts stay on the new server."""
import argparse, os, json, hashlib, importlib, time
from pathlib import Path

def tensor_hashes(values):
    result = {}
    for key, value in sorted(values.items()):
        if hasattr(value, "detach"):
            a = value.detach().cpu().contiguous().numpy()
            result[key] = hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["MVGT", "GFIE", "EgoBody"], required=True)
    parser.add_argument("--fold", help="MVGT: Commons/Kitchen/Lab/Shop; GFIE: official; EgoBody: wearer10")
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--sample-list", type=Path, help="JSON array of sample IDs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0:
        parser.error("repeats must be positive; warmup cannot be negative")
    ids = list(args.sample_id)
    if args.sample_list:
        more = json.loads(args.sample_list.read_text())
        if not isinstance(more, list) or not all(isinstance(x, str) for x in more):
            parser.error("sample-list must contain a JSON array of strings")
        ids.extend(more)
    if not ids or len(set(ids)) != len(ids):
        parser.error("provide nonempty, unique sample IDs")
    if args.dataset == "MVGT" and args.fold not in ["Commons", "Kitchen", "Lab", "Shop"]:
        parser.error("MVGT requires an explicit --fold")
    server = Path("/mnt/nas/users/zhuzhenghan/SCOPE")
    output = args.output.resolve()
    if not output.is_relative_to(server):
        parser.error("output must be under the active server SCOPE directory")
    here = Path(__file__).resolve().parent
    release = json.loads((here/"release.json").read_text())
    if not release.get("verified", False):
        raise RuntimeError("Release is not verified")
    for filename, expected in release["code_sha256"].items():
        actual = hashlib.sha256((here/filename).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError("Release file changed after verification: "+filename)
    for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import runtime_bootstrap
    import torch, cv2, numpy as np
    from bench import Timer
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    if "4090" not in torch.cuda.get_device_name():
        raise RuntimeError("This release was authorized and validated on RTX 4090")
    module = importlib.import_module("optimized_roi_"+args.dataset)
    output.mkdir(parents=True, exist_ok=False)
    arrays = output/"predictions"
    arrays.mkdir()
    started = time.perf_counter()
    records = []
    setup = []
    with torch.inference_mode(), (output/"frames.jsonl").open("w", buffering=1) as stream:
        for fold, selected, run, info in module.groups(args.dataset, sample_ids=ids, selected_fold=args.fold):
            if selected != ids:
                raise RuntimeError("Adapter changed requested sample order")
            warmstart = time.perf_counter()
            for _ in range(args.warmup):
                run(selected[0], Timer())
            setup.append(dict(fold=fold, warmup_seconds=time.perf_counter()-warmstart, metadata=info))
            for repeat in range(args.repeats):
                for sid in selected:
                    torch.cuda.reset_peak_memory_stats()
                    timer = Timer()
                    before = time.perf_counter()
                    result = run(sid, timer)
                    wall_ms = (time.perf_counter()-before)*1000
                    allocated = torch.cuda.max_memory_allocated()/2**20
                    reserved = torch.cuda.max_memory_reserved()/2**20
                    inputs = result.pop("_inputs")
                    predictions = result.pop("_prediction")
                    filename = hashlib.sha256(sid.encode()).hexdigest()[:24]+f"_r{repeat}.npz"
                    np.savez_compressed(arrays/filename, **{k:v.detach().cpu().numpy() for k,v in predictions.items() if isinstance(v,torch.Tensor)})
                    row = dict(sample_id=sid, fold=fold, repeat=repeat, stages_ms=timer.values,
                               total_ms=sum(timer.values.values()), wall_ms=wall_ms,
                               peak_allocated_mib=allocated, peak_reserved_mib=reserved,
                               input_hashes=tensor_hashes(inputs), prediction_hashes=tensor_hashes(predictions),
                               prediction_file=str(arrays/filename), **result)
                    stream.write(json.dumps(row)+"\n")
                    records.append(row)
                    del inputs, predictions, result
                    print(fold, sid, repeat, f"{wall_ms:.4f} ms", flush=True)
    def stats(a):
        return dict(mean_ms=float(np.mean(a)), median_ms=float(np.median(a)), p95_ms=float(np.percentile(a,95)))
    summary = dict(dataset=args.dataset, seed=42, frames=len(ids), records=len(records), repeats=args.repeats,
                   gpu=torch.cuda.get_device_name(), node=os.uname().nodename, job=os.getenv("SLURM_JOB_ID"),
                   setup=setup, stages={k:stats([r["stages_ms"].get(k,0) for r in records]) for k in records[0]["stages_ms"]},
                   total=stats([r["total_ms"] for r in records]), wall=stats([r["wall_ms"] for r in records]),
                   peak_allocated_mib=max(r["peak_allocated_mib"] for r in records),
                   peak_reserved_mib=max(r["peak_reserved_mib"] for r in records),
                   elapsed_seconds=time.perf_counter()-started,
                   note="Single pipeline resident. Loading/warmup, serialization and validation hashes excluded from per-frame timing. Raw RGB/depth reread, networks rerun and candidates regenerated each call. Only calibration maps reused.",
                   release=str(here))
    (output/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)

if __name__ == "__main__":
    main()
