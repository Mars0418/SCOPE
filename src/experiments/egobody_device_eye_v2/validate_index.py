"""CPU checks against previous independent source-position diagnostics."""
import ast
import numpy as np
from .base import *
from .device_index import verify_index
from cvgte.geometry import project,triangulate

def main():
    indexed=verify_index()
    data=rows(OUT/'inputs.jsonl');table={r['sample_id']:r for r in data}
    original=rows(PARENT/'inputs.jsonl')
    assert len(data)==len(table)==len(original)==51213
    assert [r['sample_id'] for r in data]==[r['sample_id'] for r in original]
    assert all(r['eye_source']==EYE_SOURCE and 'eye_annotation_master_m' not in r for r in data)
    assert all(np.isfinite(r['eye_device_master_m']).all() for r in data)
    assert read(OUT/'splits.json')['assignment']==read(PARENT/'splits.json')['assignment']
    assert digest(OUT/'labels.jsonl')==digest(PARENT/'labels.jsonl')
    cams=read(OUT/'cameras.json')
    gallery=PARENT/'curves/cases_20261026_232155_EDT'
    diagnosed=read(gallery/'diagnosis_20261027/eye_head_diagnosis.json')['cases']
    errors=[];cases=[]
    for d in diagnosed:
        r=table[d['sample_id']];eye=np.asarray(r['eye_device_master_m'])
        err=float(np.linalg.norm(eye-np.asarray(d['headset_head_master_m'])))
        assert err<1e-6,(r['sample_id'],err)
        pixels=[];Ks=[];RTs=[]
        # These are fixed 3D proxy observations, not independent 2D ground truth.
        for cam in r['rgb_entries']:
            c=cams[r['recording']][cam];K=np.asarray(c['K']);RT=np.asarray(c['RT'])
            uv,z=project(eye,K,RT)
            if z>0 and np.isfinite(uv).all():
                pixels.append(uv);Ks.append(K);RTs.append(RT)
        recovered,reprojection=triangulate(pixels,Ks,RTs)
        te=float(np.linalg.norm(recovered-eye));assert te<1e-5
        errors.append(te);cases.append(dict(sample_id=r['sample_id'],prior_diagnosis_match_m=err,
            device_projection_triangulation_error_m=te))
    # Actual extractor entry must reject legacy rows before using model instances.
    from .prepare import Extractor
    try:Extractor.__new__(Extractor).extract(original[0])
    except AssertionError as exc:assert str(exc)=='legacy gaze-origin input is forbidden'
    else:raise AssertionError('legacy eye row accepted')
    old=read(OUT/'implementation_audit.json')
    assert all(digest(ROOT/name)==h for name,h in old['old_sources'].items())
    for path in Path(__file__).parent.glob('*.py'):ast.parse(path.read_text())
    result=dict(status='passed',samples=len(data),scene_ids=indexed['scenes'],rooms=indexed['rooms'],
        finite_device_positions=True,source_timestamps_checked_by_index=True,labels_unchanged=True,
        split_membership_unchanged=True,legacy_eye_row_rejected=True,old_sources_unchanged=True,
        diagnosed_cases=len(cases),max_triangulation_error_m=max(errors),cases=cases,
        gpu_feature_preflight='not run',training_started=False,checked_utc=now())
    save(OUT/'index_validation.json',result)
    old['new_files']={p.name:digest(p) for p in Path(__file__).parent.iterdir() if p.is_file()}
    old['index_validation_sha256']=digest(OUT/'index_validation.json')
    save(OUT/'implementation_audit.json',old)
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},ensure_ascii=False))
if __name__=='__main__':main()
