"""MVGT official released weights restricted to the frames another method predicts (same-frame comparison)."""
import json
from protocol import OUT, ROOT, FOLDS, load_pairs, grouped, macro
def frames(kind, fold):
    if kind == "c0500":
        p = ROOT / f"outputs/c0500_ray_v1/runs/MVGT/{fold}/R7/seed42/evaluation_best_loss/predictions_global_mean.jsonl"
        return {json.loads(l)["sample_id"] for l in open(p) if json.loads(l).get("status") == "predicted"}
    p = ROOT / f"experiments/unified_2x2/runs/loso_gt3d/{fold}/seed42/predictions.json"
    return set(json.load(open(p)))
res = {}
for kind in ["c0500", "selfmvgte2150"]:
    per = {}
    for fold in FOLDS:
        pairs = load_pairs(fold); S = frames(kind, fold)
        pp = [json.loads(l) for l in open(OUT / "mvgt_official" / fold / "pairs_pred.jsonl")]
        keep = [p["sample_id"] in S for p in pairs]
        nz = lambda x: None if x == -1 else float(x)
        per[fold] = dict(dist=grouped(pairs, [nz(q["dist"]) if k else None for q, k in zip(pp, keep)], "dist"),
                         ap=grouped(pairs, [nz(q["inout"]) if k else None for q, k in zip(pp, keep)], "ap"),
                         angle=grouped(pairs, [nz(q["ang"]) if k else None for q, k in zip(pp, keep)], "angle"))
    res[kind] = dict(per_fold=per, macro={m: macro({f: per[f][m] for f in FOLDS}) for m in ["dist", "ap", "angle"]})
    print(kind, {m: {c: round(v, 4) for c, v in r.items()} for m, r in res[kind]["macro"].items()})
json.dump(res, open(OUT / "mvgt_official" / "same_frames.json", "w"), indent=1)
