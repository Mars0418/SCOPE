"""Read-only input/target checks; writes only an audit artifact, no model update."""
import json
import numpy as np
import torch
from cvgte import w55_p95_ablation as a,w8_w1_person_view as b,w6_surface_train as w6
from cvgte.model import target_distribution
from cvgte.training import atomic_json,loss_parameters
from cvgte.w8_gt2d_supervision import legacy_geometry
def main():
    torch.set_num_threads(2)
    report=dict(status="passed",folds={},real_targets=[])
    for fold in a.FOLDS:
        a.verify(fold,True);b.verify(fold,True)
        audit=a.audit_table(fold);rows=a.ds.rows_for(fold)
        same=0;changed=[];below=0;far=0
        for row in rows:
            sid=row["sample_id"];r=audit[sid]
            x=a.candidate(fold,sid);old=w6.candidate(fold,sid)
            if np.array_equal(x,old):same+=1
            else:changed.append(sid)
            near=r["previous_interval"][0]
            with np.load(row["cache_path"]) as z:
                assert np.all(np.linalg.norm(x.astype(float)-z["eye_xyz_m"],axis=1)>=near-1e-5)
            below+=r["cloud_angular_points_below_near"];far+=r["selected_above_old_p95"]
        report["folds"][fold]=dict(total=len(rows),same_XYZ_as_W6=same,changed_XYZ_vs_W6=changed,
            original_cloud_angular_points_below_near=below,selected_points_beyond_old_P95=far,
            W55_counts=a.verify(fold)["counts"],W8_counts=b.verify(fold)["counts"])
    # Four actual training samples, one per scene, exact W1 target geometry/target distribution.
    b.SEED=42
    for scene in a.FOLDS:
        fold="Kitchen" if scene=="Commons" else "Commons"
        row=next(r for r in a.ds.rows_for(fold) if r["split"]=="train" and r["scene"]==scene)
        data=b.Dataset([row],fold,b.supervision_labels(fold,[row]))
        olddata=b.w1.Dataset([row],fold,a.ds.train_labels())
        for epoch,jitter in [(0,False),(1,True)]:
            data.set_epoch(epoch,jitter);olddata.set_epoch(epoch,jitter)
            inp,labels,_=data.batch([0],"cpu");old,gt,_=olddata.batch([0],"cpu")
            assert torch.equal(inp["query_xyz_m"],old["query_xyz_m"])
            model,_,_=a.ss.build_model(a.w2.SPEC,42)
            with torch.no_grad():
                p=model(old)
                for key in ("uv","delta","valid"):
                    torch.testing.assert_close(labels["legacy_"+key],p[key],atol=0,rtol=0)
                cfg=loss_parameters(a.ds.configuration(fold))
                kw={k:cfg[k] for k in ("semantic_temperature","surface_temperature","roi")}
                q,_=target_distribution(p["uv"],p["delta"],p["valid"],gt["uv"],gt["location_valid"],**kw)
                new,_=target_distribution(labels["legacy_uv"],labels["legacy_delta"],labels["legacy_valid"],
                    labels["uv"],labels["location_valid"],**kw)
                torch.testing.assert_close(q,new,atol=0,rtol=0)
            report["real_targets"].append(dict(sample_id=row["sample_id"],fold=fold,epoch=epoch,
                jitter=jitter,exact_candidate_match=True,exact_target_match=True,no_depth_in_scorer=not({"depth_m","depth_valid","delta"}&set(inp))))
    atomic_json(a.ROOT/"outputs/W55_W8_followup_v1/independent_input_audit.json",report)
    print(json.dumps({f:{k:v for k,v in x.items() if k!="changed_XYZ_vs_W6"} for f,x in report["folds"].items()}),flush=True)
if __name__=="__main__":main()
