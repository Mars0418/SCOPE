import json
import shutil
from pathlib import Path
from .common import ROOT,OUT,SPLIT,SPLIT_HASH,VARIANTS,SEEDS,digest,atomic,rows

POLICY=dict(variants=VARIANTS,seeds=SEEDS,runs=8,split_sha256=SPLIT_HASH,
    counts=dict(train=1720,val=215,test=215),units='metres internally; report cm',
    backbone='frozen DINOv2 ViT-L 448x448; original 1024-channel maps',
    geometry='DA3-large-1.1, median eye-depth scale alignment; six current views',
    eye='RetinaFace per-view mid-eye, head-box(.5,.4) fallback; failed triangulation falls back to all head boxes',
    direction='GaT public pretrained, diag(-1,-1,1), extrinsic rotation, equal normalized average; no W1/psi/look-at improvement',
    candidates='paper square tangent-plane grid 5x5,+/-12 degrees,48 uniform distances; independent Eq8 jitter in training',
    bounds='central-ray camera frustum union with finite DA3 camera-z P99 fallback; globally capped by P99 eye-to-DA3-surface Euclidean distance (stride8 full-view point cloud)',
    bounds_disclosure='paper omits finite scene limits; v1 input-only audit found unbounded and near-parallel ranges up to6431m; v1 exploratory runs cancelled and retained; v2 uses one common label-free finite bound',
    head_margin_metres=.15,scorer='weighted mean/max, sigmoid((delta+.05)/.15), depth CNN 6->64->64, point CNN 2112->256->256->1',
    inout='semantic+delta probability pooling, MLP1025->128->1; gate gamma10 camera-z in metres (no division by scene_scale)',
    pseudo_target='Eq14-17 ROI(.2) of mean per-view UV softmax(temp .01), surface softmax(temp .05), KL weight10',
    gt3d_target='normalized exp(-squared XYZ distance/(2*(.05*scene_scale)^2)); same support; no depth values or ROI in target',
    bce='same teacher soft inout labels in each pseudo/GT3D pair; head-visible views, never real inout labels in training loss',
    selection='minimum validation global-mean 3D error; earliest tie; patience10; max100 epochs',
    optimizer=dict(name='Adam',lr=1e-4,batch_size=8),
    teacher_training='one fixed seed42 teacher shared across downstream seed42/43; GF15 epochs Adam1e-3 effective batch60, GF+VAT8 epochs1e-5',
    paper_unspecified_choices=['CNN widths','head margin .15m','infinite-bound handling','3D decoder optimizer/batch/early stopping','teacher initialization/augmentation/heatmap target detail'],
    differences=['current mixed 80/10/10 split instead of paper split','validation best3D uses target-scene GT','engineering reconstruction without author code/weights'],
    global_gpu_limit=2,allowed_nodes=['gpu01','gpu03'])

CORE=['common.py','bootstrap.py','prepare.py','model.py','data.py','protocol.py','run.py','checks.py','bounds.py']

def sources():
    paths=[Path(__file__).parent/f for f in CORE]
    paths += [ROOT/'src/cvgte'/f for f in ['model.py','geometry.py','preprocess.py','adapters.py','evaluation.py']]
    return {str(p.relative_to(ROOT/'src')):digest(p) for p in paths}

def freeze():
    rs=rows();assert {s:sum(r['split']==s for r in rs) for s in POLICY['counts']}==POLICY['counts']
    p=dict(policy=POLICY,sources=sources(),labels={s:digest(SPLIT/f'labels_{s}.jsonl') for s in ['train','val']},
           finite_bounds_sha256=digest(OUT/'finite_bounds.json'),geometry_parent_protocol_sha256=digest(ROOT/'outputs/selfmvgte_paper_v1/protocol.json'))
    out=OUT/'protocol.json'
    if out.exists():assert json.loads(out.read_text())==p,'frozen_protocol_changed'
    else:
        for rel in p['sources']:
            dst=OUT/'source_snapshot'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/'src'/rel,dst)
        atomic(out,p)
    return p

def verify():
    p=json.loads((OUT/'protocol.json').read_text())
    assert p['policy']==POLICY and p['sources']==sources(),'frozen_source_changed'
    assert p['labels']=={s:digest(SPLIT/f'labels_{s}.jsonl') for s in ['train','val']}
    assert p['finite_bounds_sha256']==digest(OUT/'finite_bounds.json')
    assert p['geometry_parent_protocol_sha256']==digest(ROOT/'outputs/selfmvgte_paper_v1/protocol.json')
    rows()
