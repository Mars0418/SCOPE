"""Independent delivery validation; no training or candidate changes."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
ROOT=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
sys.path.insert(0,str(ROOT/"src"))
from cvgte.w3_sampling import inside
from cvgte.training import atomic_json
def lines(p):return [json.loads(s) for s in p.read_text().splitlines() if s]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
out=ROOT/"outputs/surface_wse_v1"
audit=ROOT/"outputs/cone_surface_audit_v1"
inputs=lines(audit/"input_manifest.jsonl")
directions=lines(audit/"records.jsonl")
selected=json.loads((audit/"selection.json").read_text())
eligible=sorted(r["sample_id"] for r in directions if not r["w1_inside_angle"])
want=np.random.default_rng(42).choice(eligible,20,replace=False).tolist()
assert want==selected["selected_ids"]
assert len(inputs)==len(set(r["sample_id"] for r in inputs))==2150
assert len(directions)==1770 and len(eligible)==412
assert all("gt" not in x for x in inputs)
rescued=[r for r in directions if not r["w1_inside_angle"] and r["w2_inside_angle"]]
assert len(rescued)==266 and all(r["radial_inside"] for r in rescued)
assert sum(r["w2_candidate5"] for r in rescued)==101
assert sum(r["w2_candidate5"] and not r["w1_candidate5"] for r in rescued)==37
def angle(a,b):
 a=np.asarray(a);b=np.asarray(b)
 return float(np.degrees(np.arccos(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b),-1,1))))
checked_views=0
for r in directions:
 v=r["views"]
 assert abs(sum(x["alpha"] for x in v)-1)<1e-8
 assert abs(sum(x["s2_alpha"] for x in v)-1)<1e-6
 g=sum(x["alpha"]*np.asarray(x["direction_world"]) for x in v)
 if np.linalg.norm(g)>1e-8:assert angle(g,r["direction"])<1e-4
 for i,x in enumerate(v):
  assert abs(angle(x["direction_world"],r["gt_direction"])-x["error_deg"])<1e-5
  if len(v)>1:
   rest=sum(y["alpha"]*np.asarray(y["direction_world"]) for j,y in enumerate(v) if j!=i)
   if np.linalg.norm(rest)>1e-8:assert abs(angle(rest,r["gt_direction"])-x["leave_out_error_deg"])<1e-5
  checked_views+=1
protocol=json.loads((out/"protocol.json").read_text())
assert protocol["input_manifest_sha256"]==digest(audit/"input_manifest.jsonl")
for p,h in protocol["sources"].items():assert digest(ROOT/p)==h
for p,h in protocol["upstream"].items():assert digest(ROOT/"src/third_party/cyCodeBase_wse"/p)==h
count=0
for fold in ["Commons","Kitchen","Lab","Shop"]:
 records=lines(out/fold/"records.jsonl")
 expected={x["sample_id"] for x in inputs if x["fold"]==fold}
 assert {r["sample_id"] for r in records}==expected
 assert not lines(out/fold/"failures.jsonl")
 byid={x["sample_id"]:x for x in inputs if x["fold"]==fold}
 for r in records:
  inp=byid[r["sample_id"]]
  with np.load(inp["cache_path"]) as z:cloud=z["proposal_cloud"]
  for name,theta in [("fixed12",12),("adaptive_W2",inp["theta"])]:
   m=r["variants"][name];p=Path(m["candidate_file"])
   assert digest(p)==m["file_sha256"]
   with np.load(p) as z:
    pts=z["points"];ids=z["source_indices"]
    assert np.array_equal(pts,cloud[ids])
    assert np.isfinite(pts).all()
    assert len(pts)==min(1200,m["unique_cone_points"])
    assert len(np.unique(pts,axis=0))==len(pts)
    assert inside(pts,inp["eye"],inp["direction"],theta,inp["interval"]).all()
    assert len(z["depth_supported"])==len(pts)
   count+=1
 assert len(list((out/fold/"candidates").glob("*/*.npz")))==2*len(records)
assert count==4300
s=json.loads((out/"summary.json").read_text())
for name in ["fixed12","adaptive_W2"]:
 v=s["overall"]["variants"][name]
 assert sum(v["coverage5_failure_decomposition"].values())==1770
 assert v["failures"]==0
 assert v["exact1200"]+v["all_input_shortfall"]==2150
result=dict(status="passed",candidate_files=4300,test_inputs=2150,valid_gt=1770,
 random20_reproduced=True,view_table_entries_checked=checked_views,
 source_hashes_verified=True,exact_source_subset=True,cone_and_radial_valid=True,
 sampling_GT_input=False,training=False)
atomic_json(out/"delivery_validation.json",result)
print(json.dumps(result),flush=True)
