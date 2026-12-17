"""Materialized DAG: two serialized GPU lanes across all stages."""
import json
from .common import OUT
from .schedule import submit,active

def main():
    jobs=json.loads((OUT/'jobs.json').read_text())
    check=jobs['check_original']['id'];architecture=jobs['teacher_architecture']['id'];support=jobs['support_audit']['id']
    for v in ['P01','P02']:
        for lane,seed in enumerate([42,43]):
            submit(f'{v}_s{seed}','run',['task','--variant',v,'--seed',str(seed)],['afterok:'+check+':'+support],
                   gpu=True,lane=lane,hours=12,mem='32G')
    jobs=json.loads((OUT/'jobs.json').read_text())
    baseline=[jobs[f'{v}_s{s}']['id'] for v in ['P01','P02'] for s in [42,43]]
    submit('report_original','run',['aggregate'],['afterany:'+':'.join(baseline)],hours=1)
    previous=architecture
    for phase,num in [('gf',15),('mixed',8)]:
        for epoch in range(1,num+1):
            deps=['afterok:'+previous]
            if phase=='gf' and epoch==1:deps.append('afterok:'+jobs['extract_gf']['id'])
            if phase=='mixed' and epoch==1:deps.append('afterok:'+jobs['extract_vat']['id'])
            previous=submit(f'teacher_{phase}_{epoch:02d}','teacher',['train','--phase',phase,'--epoch',str(epoch)],deps,
                            gpu=True,lane=0,hours=24,mem='48G')
    infer=submit('teacher_infer','teacher',['infer'],['afterok:'+previous],gpu=True,lane=0,hours=3,mem='32G')
    check2=submit('check_token','run',['preflight','--teacher','gat_token'],['afterok:'+infer],gpu=True,lane=0,hours=1,mem='32G')
    for v in ['P03','P04']:
        for lane,seed in enumerate([42,43]):
            submit(f'{v}_s{seed}','run',['task','--variant',v,'--seed',str(seed)],['afterok:'+check2],gpu=True,lane=lane,hours=12,mem='32G')
    jobs=json.loads((OUT/'jobs.json').read_text())
    ids=[jobs[f'{v}_s{s}']['id'] for v in ['P01','P02','P03','P04'] for s in [42,43]]
    submit('report_all','run',['aggregate'],['afterany:'+':'.join(ids)],hours=1)
    print('ACCOUNT_AUDIT',json.dumps(active()),flush=True)

if __name__=='__main__':main()
