"""User-authorized single-seed scheduling amendment; frozen science code unchanged."""
import argparse, datetime, hashlib, importlib.util, json, os, pathlib, re, shlex, shutil, signal, subprocess, sys, time
R=pathlib.Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
O=R/'outputs/egobody_gaze400_noh52_v1'
SELF=R/'src/scripts/egobody_single_seed_20261026.py'
PY=R/'envs/selfmvgte/bin/python'
ADAPTER=R/'src/scripts/egobody_drop_h52_20261025.py'
M=O/'single_seed_amendment_20261026'
ENV=dict(os.environ,TZ='America/New_York')

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p): return json.loads(pathlib.Path(p).read_text())
def save(p,obj):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for c in iter(lambda:f.read(8*1024*1024),b''):h.update(c)
    return h.hexdigest()
def call(args): return subprocess.check_output(args,text=True,env=ENV)
def queue():
    return {x[0]:dict(state=x[1],node=x[2],reason=x[3]) for line in call(['squeue','-h','-u',os.environ['USER'],'-o','%i|%T|%N|%R']).splitlines() if (x:=line.split('|'))}
def runpath(key):
    f,s=key.rsplit('_s',1);return O/f/f'seed{s}'/'C0400'
def adapter():
    sp=importlib.util.spec_from_file_location('egobody_h52',ADAPTER);a=importlib.util.module_from_spec(sp);sp.loader.exec_module(a);return a

def prepare():
    assert not (M/'plan.json').exists(),'plan already exists'
    M.mkdir(parents=True,exist_ok=True)
    a=adapter();p=a.verify();ph=sha(O/'protocol.json');pre=read(O/'preflight.json')
    assert pre['status']=='passed' and pre['protocol_sha256']==ph and pre['prepared_sha256']==sha(O/'prepared.json')
    save(M/'account_before.json',a.account_audit())
    for n in ['training_jobs.json','launch_complete.json','submission_status.json','intermediate_status.json','status_report.md']:
        if (O/n).exists():shutil.copy2(O/n,M/('before_'+n))
    reg=read(O/'training_jobs.json');q=queue();snap={};selected=[]
    for f in p['policy']['folds']:
        keys=[f'{f}_s{s}' for s in [42,43]]
        for k in keys:
            d=runpath(k);r=read(d/'run.json');pg=read(d/'progress.json');st=q.get(reg[k]['id'],{})
            done=r['status']=='complete' or (d/'evaluation/metrics.json').exists()
            running=st.get('state')=='RUNNING'
            phase=pg.get('phase');fraction=(1 if phase=='validation' else 0)+(pg.get('samples',0)/max(pg.get('total',1),1))
            snap[k]=dict(job=reg[k],slurm=st,run=r,progress=pg,completed=done,rank=[int(done),r.get('epoch',0),int(running),fraction if running else 0,-int(k.rsplit('_s',1)[1])])
        selected.append(max(keys,key=lambda k:snap[k]['rank']))
    extras=[k for k in snap if snap[k]['completed'] and k not in selected]
    assert not extras, 'completed extras require explicit preservation in plan'
    dropped=[k for k in snap if k not in selected]
    pending=[k for k in selected if snap[k]['slurm'].get('state')=='PENDING']
    donors=sorted([k for k in dropped if snap[k]['slurm'].get('state')=='RUNNING'],key=lambda k:snap[k]['rank'])
    assert len(selected)==11 and len(pending)==2 and len(donors)>=len(pending)
    transfers=[]
    for target,donor in zip(pending,donors):
        assert snap[donor]['slurm']['node'] in ['gpu03','gpu07']
        transfers.append(dict(target=target,donor=donor,allocation_id=reg[donor]['id'],pending_id=reg[target]['id'],node=snap[donor]['slurm']['node']))
    import torch
    torch.set_num_threads(2);evidence={}
    for t in transfers:
        k=t['target'];d=runpath(k);f,s=k.rsplit('_s',1);ck=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
        assert ck['protocol_sha256']==ph and ck['fold']==f and ck['seed']==int(s)
        assert ck['initial_state_sha256']==read(d/'config.json')['initial_state_sha256']
        assert ck['history']==read(d/'history.json') and ck['epoch']==ck['history'][-1]['epoch']
        assert all(x in ck for x in ['optimizer','rng_cpu','rng_cuda','rng_numpy','rng_python','bad'])
        assert all(torch.isfinite(v).all() for v in ck['state_dict'].values() if v.is_floating_point())
        dest=M/'resume_backups'/k;dest.mkdir(parents=True)
        for n in ['last.pt','best_3d.pt','best_loss.pt','history.json','run.json','allocation.json','progress.json','config.json']:
            if (d/n).exists():shutil.copy2(d/n,dest/n)
        evidence[k]=dict(epoch=ck['epoch'],last_sha256=sha(d/'last.pt'),backups=str(dest));del ck
    # Validate actual shell semantics before amending running, user-owned batch scripts.
    test=M/'shell_append_check.sh';log=M/'shell_append_check.txt'
    test.write_text('#!/bin/sh\n'+shlex.join([sys.executable,'-c','import time; time.sleep(1)'])+'\n')
    proc=subprocess.Popen(['/bin/sh',str(test)],stdout=subprocess.PIPE,text=True)
    time.sleep(.2)
    with test.open('a') as f:f.write('printf "HANDOVER_OK\\n"\n')
    text=proc.communicate(timeout=10)[0];assert proc.returncode==0 and text=='HANDOVER_OK\n',text
    log.write_text(text)
    plan=dict(status='prepared',created_utc=now(),selection_rule='per fold: completed, completed epochs, running, within-epoch progress; exact ties seed42; no selection by metrics',protocol_sha256=ph,preflight_verified=True,selected_keys=selected,dropped_keys=dropped,completed_extras=extras,snapshot=snap,transfers=transfers,checkpoint_evidence=evidence,report_old=reg['report'])
    save(M/'plan.json',plan);print(json.dumps(dict(selected=selected,transfers=transfers),ensure_ascii=False),flush=True)

def procinfo(pid):
    p=pathlib.Path('/proc')/str(pid)
    st=(p/'stat').read_text().split(') ',1)[1].split()
    return dict(pid=pid,state=st[0],ppid=int(st[1]),start_ticks=st[19],cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode().strip(),uid=p.stat().st_uid)
def process_present(pid):
    try:return procinfo(pid)['state']!='Z'
    except FileNotFoundError:return False

def transfer(target):
    plan=read(M/'plan.json');t=next(t for t in plan['transfers'] if t['target']==target)
    jid=t['allocation_id'];assert os.environ.get('SLURM_JOB_ID')==jid
    assert os.uname().nodename.split('.')[0]==t['node']
    assert sha(O/'protocol.json')==plan['protocol_sha256']
    assert read(runpath(t['donor'])/'run.json')['status']!='complete'
    script=pathlib.Path('/var/spool/slurmd')/f'job{jid}'/'slurm_script'
    orig=script.read_bytes();assert script.stat().st_uid==os.getuid() and os.access(script,os.W_OK)
    assert b'single_seed_20261026' not in orig and t['donor'].rsplit('_s',1)[0].encode() in orig
    processes=[]
    for d in pathlib.Path('/proc').iterdir():
        if d.name.isdigit():
            try:info=procinfo(int(d.name))
            except (FileNotFoundError,PermissionError,ProcessLookupError):continue
            if info['uid']==os.getuid():processes.append(info)
    shells=[p for p in processes if p['cmd']=='/bin/sh '+str(script)];assert len(shells)==1,shells
    shell=shells[0];children=[p for p in processes if p['ppid']==shell['pid'] and str(ADAPTER) in p['cmd']];assert len(children)==1,children
    child=children[0];df,ds=t['donor'].rsplit('_s',1)
    assert '--fold '+df+' --seed '+ds in child['cmd']
    assert any(os.readlink(fd)==str(script) for fd in (pathlib.Path('/proc')/str(shell['pid'])/'fd').iterdir()), 'batch shell no longer has script open'
    fold,seed=target.rsplit('_s',1);log=O/'logs'/f'EG11_{target}_allocation{jid}.log'
    command=['env','PYTHONPATH='+str(R/'src'),'OMP_NUM_THREADS=2','MKL_NUM_THREADS=2','OPENBLAS_NUM_THREADS=2','HF_HUB_OFFLINE=1','XFORMERS_DISABLED=1','CUBLAS_WORKSPACE_CONFIG=:4096:8',str(PY),'-u',str(ADAPTER),'task','--fold',fold,'--seed',seed]
    appendix=('\n# User-authorized single_seed_20261026 allocation handover: '+t['donor']+' -> '+target+'\nexec '+shlex.join(command)+' >> '+shlex.quote(str(log))+' 2>&1\n').encode()
    rec=M/'transfers'/target;rec.mkdir(parents=True,exist_ok=False);(rec/'original_slurm_script').write_bytes(orig)
    save(rec/'before.json',dict(transfer=t,shell=shell,worker=child,checked_utc=now(),script_sha256=sha(script)))
    stopped=False;killed=False
    try:
        os.kill(shell['pid'],signal.SIGSTOP);stopped=True
        for _ in range(50):
            if procinfo(shell['pid'])['state']=='T':break
            time.sleep(.05)
        assert procinfo(shell['pid'])['state']=='T'
        assert procinfo(child['pid'])['start_ticks']==child['start_ticks']
        assert read(runpath(t['donor'])/'run.json')['status']!='complete'
        with script.open('ab') as f:f.write(appendix);f.flush();os.fsync(f.fileno())
        save(rec/'handover.json',dict(status='script_appended',old_key=t['donor'],new_key=target,allocation_id=jid,worker_pid=child['pid'],at=now(),new_script_sha256=sha(script)))
        os.kill(child['pid'],signal.SIGTERM);killed=True
        for _ in range(100):
            if not process_present(child['pid']):break
            time.sleep(.1)
        if process_present(child['pid']):
            assert procinfo(child['pid'])['start_ticks']==child['start_ticks'];os.kill(child['pid'],signal.SIGKILL)
            for _ in range(100):
                if not process_present(child['pid']):break
                time.sleep(.1)
        assert not process_present(child['pid']), 'old worker failed to stop'
        save(runpath(t['donor'])/'execution_status.json',dict(status='stopped_by_user_seed_reduction',preserved_checkpoint=True,reused_allocation_for=target,job_id=jid,updated_utc=now()))
        os.kill(shell['pid'],signal.SIGCONT);stopped=False
        save(rec/'handover.json',dict(status='worker_replaced',old_key=t['donor'],new_key=target,allocation_id=jid,log=str(log),at=now(),new_script_sha256=sha(script)))
        print('HANDOVER_EXECUTED',target,jid,flush=True)
    finally:
        if stopped:
            if not killed:script.write_bytes(orig)
            os.kill(shell['pid'],signal.SIGCONT)

def report():
    a=adapter();a.verify();m=read(M/'manifest.json');assert m['protocol_sha256']==sha(O/'protocol.json')
    rows=[];missing=[]
    for key in m['selected_keys']:
        f=runpath(key)/'evaluation/metrics.json'
        if not f.exists():missing.append(key);continue
        x=read(f);fold,seed=key.rsplit('_s',1)
        assert x['status']=='complete' and x['fold']==fold and x['seed']==int(seed) and x['protocol_sha256']==m['protocol_sha256']
        assert read(runpath(key)/'run.json')['status']=='complete'
        rows.append(x)
    summary=dict(status='incomplete' if missing else 'complete',protocol_sha256=m['protocol_sha256'],schedule_amendment_sha256=sha(M/'manifest.json'),selection_rule=m['selection_rule'],selected_runs=11,completed_runs=len(rows),missing=missing,records=rows,updated_utc=now(),seed_standard_deviation=None)
    if not missing:
        vals=[x['metrics']['global_mean']['distance_3d_cm']['mean'] for x in rows if x['fold']!='mixed'];assert len(vals)==10
        summary['loso_macro_3d_cm']=sum(vals)/len(vals)
    save(O/'summary.json',summary)
    lines=['# EgoBody N025 单seed结果','', '每个划分按训练进度保留一个seed；未按验证误差挑选。不同划分可能使用不同seed，不报告双seed标准差。','',f'已完成正式测试：{len(rows)}/11。','', '| 划分 | seed | 测试3D平均误差（cm） | 有效预测／全部 |','|---|---:|---:|---:|']
    for x in rows:
        g=x['metrics']['global_mean'];lines.append(f"| {x['fold']} | {x['seed']} | {g['distance_3d_cm']['mean']:.3f} | {g['predicted']}/{g['input_samples']} |")
    if not missing:lines+=['',f"10个留房间实验宏平均：{summary['loso_macro_3d_cm']:.3f} cm。"]
    if missing:lines+=['','尚缺：'+', '.join(missing)]
    (O/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    if missing:raise SystemExit(2)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','transfer','report']);p.add_argument('--target');x=p.parse_args()
    if x.mode=='prepare':prepare()
    elif x.mode=='transfer':transfer(x.target)
    else:report()
