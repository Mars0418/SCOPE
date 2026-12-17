"""Separate frozen extraction and training protocols; old MVGT experiments remain untouched."""
import shutil
from .base import *

RAW_DEPS=['cvgte/reconstruction.py','cvgte/sampling.py','cvgte/surface_sampling.py','cvgte/geometry.py',
          'cvgte/adapters.py','cvgte/direction_lookat.py','cvgte/preprocess.py','scripts/egobody_full_gt_20261021.py']
TRAIN_DEPS=['experiments/gaze_visibility_count_v1/model.py','experiments/gaze_interaction_v1/sampling.py',
            'experiments/gaze_interaction_v1/angular_wse.so','experiments/gaze_mixed400_best3d_v1/run.py',
            'experiments/gaze_mixed400_best3d_v1/selection.py','cvgte/model_w7_person_view.py',
            'cvgte/model.py','cvgte/model_xyz_geometry.py','cvgte/w6_supervision.py','cvgte/w_series.py',
            'cvgte/w7_inputs.py','cvgte/w3_candidate_study.py','cvgte/training.py','cvgte/uniform_decode.py']

def file_map(paths):return {str(p.relative_to(ROOT/'src')):digest(p) for p in paths}
def snapshot(sources,name):
    for rel,h in sources.items():
        dest=OUT/name/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/'src'/rel,dest)
def freeze_raw():
    p=OUT/'raw_protocol.json'
    sources=file_map([Path(__file__).with_name(n) for n in ['base.py','prepare.py','device_index.py']]+[ROOT/'src'/x for x in RAW_DEPS])
    if p.exists():verify_raw();return read(p)
    assert read(OUT/'pilot/summary.json')['status']=='passed'
    value=dict(version='egobody-device-eye-raw-v2',sources=sources,indexed_sha256=digest(OUT/'indexed.json'),
        inputs_sha256=digest(OUT/'inputs.jsonl'),camera_sha256=digest(OUT/'cameras.json'),
        geometry='Current 3-5 exocentric RGB images only; Pi3X conditioned on official camera calibration, global Sim3 alignment; same confidence/edge/crossview/voxel/raster rules as MVGT',
        eye='Device-head proxy: same-row HoloLens head-pose translation transformed by holo_to_kinect12; not gaze origin or PV camera; project to >=2 exo views and DLT check',
        head='No released exo head boxes: camera-facing 0.30m x 0.30m crop around the SAME device head position at (0.5,0.4); inspect pilot previews; no gaze direction or target used',
        image_sizes=dict(pi3x=[448,336],siglip2=[512,384],raster=[448,448]),
        head_and_missing_views='3-5 real views padded to 5; absent camera has RT=0, RGB/depth/head masks false, inout label invalid',
        no_input=['ego RGB','gaze annotation direction','recorded gaze distance','target point','measured depth','scene mesh','other timestamps'],
        unit='m',storage=str(STORE),pilot_audit_sha256=digest(OUT/'pilot/audit_000.jsonl'),created_utc=now())
    snapshot(sources,'raw_source_snapshot');save(p,value);return value

def verify_raw():
    from .device_index import verify_index
    verify_index()
    p=read(OUT/'raw_protocol.json')
    for rel,h in p['sources'].items():assert digest(ROOT/'src'/rel)==h,'extraction source changed: '+rel
    assert digest(OUT/'inputs.jsonl')==p['inputs_sha256'] and digest(OUT/'cameras.json')==p['camera_sha256']
    return p

def freeze_training(grouping='room',noise='none',*,seeds):
    assert grouping=='room' and noise=='none'
    seeds=list(seeds);assert seeds and len(set(seeds))==len(seeds) and set(seeds)<=set(SEEDS)
    verify_raw();manifest=rows(OUT/'inputs.jsonl');groups=sorted({r[grouping] for r in manifest})
    policy=dict(version='egobody-device-eye-v2',eye_source=EYE_SOURCE,grouping=grouping,noise=noise,noise_sigma_fraction=0.,
        folds=['mixed']+groups,seeds=seeds,formal_runs=len(seeds)*(len(groups)+1),excluded_rooms=['seminar_h52'],split_seed=42,
        mixed='Preserve every retained v1-noh52 mixed assignment exactly; original synchronized shuffle 80/10/10 before h52 exclusion; temporal/identity overlap permitted',
        loso='Preserve every retained v1-noh52 LOSO assignment exactly; held room test, original other-room train:val=8:1',
        labels='Only retained both-point cases with gap <0.1m; recorded point is GT; no target-based candidate selection',
        model='Unchanged C0400 InteractionScorer: 1152->128, 4 heads, absolute occlusion fusion, 2 interaction rounds, Gaussian soft cone',
        sampling='Same angular WSE400, near .03*scene scale, native valid Pi3X P95, no hard angle cutoff; no coordinate perturbation after WSE',
        direction='Frozen GaT with look-at and W1 fusion; per-fold r0 is median raw GaT norm from ready TRAIN views only',
        loss='Original 10*3D_Gaussian_KL(sigma=.05*S)+in/out_BCE+1-cos(aux_direction,GT-eye); no XYZ regression',
        localization_eligibility='Finite GT and at least one real-camera in-frame GT projection, matching original common_localization; otherwise BCE only',
        inout='Derived camera-front and image-frustum membership of GT; not human visibility/occlusion annotation',
        units='m internally; 3D metrics explicitly converted to cm',optimizer=dict(name='Adam',lr=.0001,batch_size=8,epochs=100,patience=10),
        checkpoint='Minimum per-sample mean validation 3D error; earliest tie; best_loss diagnostic only; test never selects',
        reporting='Each fold and seed; LOSO macro across groups per seed, then seed mean/population std; mixed reported separately; input abstentions retained',
        allowed_nodes=['gpu03','gpu07'],gpu_limit='No artificial cap below available 16 GPUs; genuine dependencies only')
    sources=file_map(list(Path(__file__).parent.glob('*.py'))+[ROOT/'src'/x for x in TRAIN_DEPS])
    value=dict(policy=policy,sources=sources,raw_protocol_sha256=digest(OUT/'raw_protocol.json'),
        input_sha256=digest(OUT/'inputs.jsonl'),labels_sha256=digest(OUT/'labels.jsonl'),splits_sha256=digest(OUT/'splits.json'))
    p=OUT/'protocol.json'
    if p.exists():assert read(p)==value,'training protocol already frozen differently'
    else:snapshot(sources,'source_snapshot');save(p,value)
    return value

def verify_training():
    p=read(OUT/'protocol.json');verify_raw()
    for rel,h in p['sources'].items():assert digest(ROOT/'src'/rel)==h,'training source changed: '+rel
    assert digest(OUT/'raw_protocol.json')==p['raw_protocol_sha256']
    assert digest(OUT/'labels.jsonl')==p['labels_sha256'],'GT labels changed after freeze'
    assert digest(OUT/'splits.json')==p['splits_sha256'],'split assignments changed after freeze'
    if (OUT/'split_audit.json').exists():
        assert digest(OUT/'splits.json')==read(OUT/'split_audit.json')['assignment_sha256']
    return p
