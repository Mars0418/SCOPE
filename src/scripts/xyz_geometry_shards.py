"""Disjoint scene workers preserve existing candidate cache code/provenance."""
import argparse,hashlib,json,os,subprocess
from pathlib import Path
from cvgte import xyz_geometry_data as data
from cvgte.training import atomic_json,read_jsonl,file_hash
ROOT=data.ROOT;OUT=data.OUTPUT;SCENES=('Commons','Kitchen','Lab','Shop')

def check():
    records=read_jsonl(data.DIRECT/'manifest.jsonl');groups={s:[r for r in records if r['scene']==s] for s in SCENES}
    ids=[r['sample_id'] for group in groups.values() for r in group]
    if len(ids)!=2024 or len(set(ids))!=2024:raise RuntimeError('Shards must cover locked2024 exactly once')
    return dict(counts={s:len(group) for s,group in groups.items()},already_complete={s:sum((OUT/'geometry_cache'/(r['sample_id'].replace('/','__')+'.npz')).exists() for r in group) for s,group in groups.items()},
        disjoint=True,source_code_sha256=file_hash(ROOT/'src/cvgte/xyz_geometry_data.py'))

def worker(scene):
    report=check();directory=OUT/'shards'/scene;directory.mkdir(parents=True,exist_ok=True)
    cache=directory/'geometry_cache';target=OUT/'geometry_cache'
    if cache.exists():
        if cache.resolve()!=target.resolve():raise RuntimeError('Shard cache must resolve to global isolated cache')
    else:cache.symlink_to(target,target_is_directory=True)
    original=data.read_jsonl
    def selected(path):
        rows=original(path)
        if Path(path)==data.DIRECT/'manifest.jsonl':return [r for r in rows if r['scene']==scene]
        return rows
    data.read_jsonl=selected
    try:result=data.prepare(directory,smoke=False)
    finally:data.read_jsonl=original
    atomic_json(directory/'shard_check.json',dict(report,scene=scene,result=result))

def merge():
    check();original=read_jsonl(data.DIRECT/'manifest.jsonl');by_id={};summaries=[];digests=set()
    global_digest=json.loads((OUT/'geometry_provenance.json').read_text())['digest']
    for scene in SCENES:
        directory=OUT/'shards'/scene
        summary=json.loads((directory/'prepare_summary.json').read_text());summaries.append(summary)
        digest=json.loads((directory/'geometry_provenance.json').read_text())['digest'];digests.add(digest)
        for row in read_jsonl(directory/'manifest.jsonl'):
            if row['scene']!=scene or row['sample_id'] in by_id:raise RuntimeError('Duplicate/wrong scene shard record')
            # Canonical absolute path, not worker symlink, preserving global input API.
            row['geometry_cache_path']=str(OUT/'geometry_cache'/(row['sample_id'].replace('/','__')+'.npz'))
            by_id[row['sample_id']]=row
    if digests!={global_digest} or set(by_id)!={r['sample_id'] for r in original}:raise RuntimeError('Shard provenance or full ID set changed')
    rows=[by_id[r['sample_id']] for r in original]
    tmp=OUT/'manifest.jsonl.part'
    with tmp.open('w') as h:
        for row in rows:h.write(json.dumps(row)+'\n')
    os.replace(tmp,OUT/'manifest.jsonl')
    result=dict(status='complete',counts={s:sum(r['split']==s for r in rows) for s in ('train','val','test')},
        depth_failures=[x for summary in summaries for x in summary['depth_failures']],
        gt_labels2d_path=json.loads((data.DIRECT/'prepare_summary.json').read_text())['gt_labels2d_path'],
        direct_prepare_summary_reference=str(data.DIRECT/'prepare_summary.json'),coordinate_unit='raw_calibration_unit',
        provenance_digest=global_digest,shards=list(SCENES),merge_order='Original locked direct manifest order',
        original_manifest_sha256=file_hash(data.DIRECT/'manifest.jsonl'))
    atomic_json(OUT/'prepare_summary.json',result);atomic_json(OUT/'prepare_progress.json',dict(ready=len(rows),requested=len(rows),failed_depth=len(result['depth_failures']),status='complete'))
    print(json.dumps(result),flush=True)

def launch():
    if (OUT/'jobs_sharded.json').exists():raise RuntimeError('Shard recovery already launched')
    report=check()
    old=subprocess.run(['squeue','-h','-j','3268','-o','%i'],capture_output=True,text=True,check=False).stdout.strip()
    if old:raise RuntimeError('Original full writer must be stopped and confirmed absent before disjoint workers start')
    def submit(name,args,dependencies=()):
        cmd=['sbatch','--parsable','--job-name='+name,'--output='+str(OUT/(name+'-%j.log'))]
        if dependencies:cmd+=['--dependency=afterok:'+':'.join(map(str,dependencies))]
        cmd+=[str(ROOT/'src/scripts/xyz_geometry.sbatch')]+args
        return int(subprocess.run(cmd,capture_output=True,text=True,check=True).stdout.strip().split(';')[0])
    workers={scene:submit('xyz_geo_'+scene, [str(Path(__file__)),'worker','--scene',scene]) for scene in SCENES}
    joined=submit('xyz_geo_merge',[str(Path(__file__)),'merge'],workers.values())
    coverage=submit('xyz_geo_coverage_final',['-m','cvgte.xyz_geometry_experiment','coverage'],[joined])
    training=submit('xyz_geo_train_final',['-m','cvgte.xyz_geometry_experiment','train'],[coverage])
    evaluation=submit('xyz_geo_eval_final',['-m','cvgte.xyz_geometry_experiment','evaluate'],[training])
    jobs=dict(workers=workers,merge=joined,coverage=coverage,train=training,evaluation=evaluation,
        retained_smoke=3272,retained_cov8=3273,initial_full_cache_job=3268,shard_check=report)
    atomic_json(OUT/'jobs_sharded.json',jobs);print(json.dumps(jobs),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('check','worker','merge','launch'));parser.add_argument('--scene',choices=SCENES)
    args=parser.parse_args()
    if args.stage=='check':print(json.dumps(check()),flush=True)
    elif args.stage=='worker':worker(args.scene)
    elif args.stage=='merge':merge()
    else:launch()
