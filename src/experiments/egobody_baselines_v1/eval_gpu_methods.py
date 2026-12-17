"""Score Gaze-LLE (2D Dist/AP) and UniGaze-H (angle) EgoBody outputs under protocol.py."""
import json
from collections import Counter, defaultdict
import numpy as np
from protocol import OUT, load, grouped, angle_deg, COLS
mains = load(); res = {}
G = {(q["sample_id"], q["camera"]): q for q in map(json.loads, open(OUT / "gazelle/views.jsonl"))}
dist, ap = {}, {}
for m in mains:
    q = G.get((m["sample_id"], m["primary"]))
    if q is None: continue
    ap[m["main_id"]] = q["inout"]
    if m["tgt_in"] == 1 and m["gt_uv_norm"] is not None:
        dist[m["main_id"]] = float(np.linalg.norm(np.array(q["pred_uv_norm"]) - np.array(m["gt_uv_norm"])))
res["GazeLLE_dist"] = grouped(mains, dist); res["GazeLLE_ap"] = grouped(mains, ap, "ap")
U, st = {}, Counter()
for q in map(json.loads, open(OUT / "unigaze/views.jsonl")):
    st[q["status"]] += 1
    if q["status"] == "ok": U[tuple(q["key"])] = np.array(q["dir_world"])
gt = {m["sample_id"]: m["gaze_vec"] for m in mains}
bys = defaultdict(list)
for (s, c), d in U.items(): bys[s].append(angle_deg(d, gt[s]))
prim = {m["main_id"]: angle_deg(U[(m["sample_id"], m["primary"])], m["gaze_vec"]) for m in mains if (m["sample_id"], m["primary"]) in U}
res["UniGaze_primary"] = grouped(mains, prim)
res["UniGaze_min_over_views"] = grouped(mains, {m["main_id"]: min(bys[m["sample_id"]]) if bys[m["sample_id"]] else None for m in mains})
cov = dict(gazelle_views=len(G), unigaze_status=dict(st), unigaze_main_views_with_pred=len(prim), unigaze_frames_with_pred=len(bys), main_views=len(mains), frames=len(gt))
json.dump(dict(results=res, coverage=cov, columns=COLS), open(OUT / "gpu_methods.json", "w"), indent=1)
for k, r in res.items(): print(k.ljust(24), " ".join(format(r[c]["value"], "8.3f") if r[c]["value"] is not None else "      NA" for c in COLS), [r[c]["n_main"] for c in COLS])
print(json.dumps(cov))
