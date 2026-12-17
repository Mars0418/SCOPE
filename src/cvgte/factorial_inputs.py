"""Input-only factorial caches: existing six-view geometry, head-box eyes, round cone."""
import argparse
import hashlib
import json
import shutil
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from . import direction_swap_experiment as ds, semantic_study as ss, w_series as w1
from . import surface_wse as sw
from .geometry import triangulate, scene_scale, unit
from .preprocess import undistort_pixel
from .sampling import radial_interval
from .surface_sampling import surface_proposals, queries
from .w3_candidate_study import input_mask
from .w7_inputs import local_frame
from .training import atomic_json, file_hash, read_jsonl

ROOT = ds.ROOT
OUT = ROOT / 'outputs/mvgt_factorial_v1'
FOLDS = w1.FOLDS
HALF_ANGLE = float(np.degrees(np.arccos(1 - 4 * np.arcsin(np.sin(np.deg2rad(12)) ** 2) / (2 * np.pi))))
VARIANTS = {f'F{i + 1:02}': dict(supervision=s, scorer=m, sampler=p)
            for i, (s, m, p) in enumerate((s, m, p) for s in ['2d', '3d']
                                          for m in ['old', 'new'] for p in ['ray', 'wse'])}
POLICY = dict(variants=VARIANTS, training_seeds=[42, 43], folds=list(FOLDS), formal_runs=64,
    geometry='reuse existing current-six-view Pi3X depth raster and proposal_cloud unchanged',
    history_frames=0, mapping_comparison=False, eye='head box (0.5,0.4), undistort, multiview DLT; no RetinaFace',
    direction='frozen GaT + existing look-at + W1 fusion; psi recomputed from head-box eye; train-only r0',
    cone=dict(shape='circular', half_angle_degrees=HALF_ANGLE, solid_angle_equal_to_square_half_angle=12),
    ray=dict(count=25, layout='center plus 24 equal-solid-angle golden-angle spiral directions',
             points_per_ray=48, uniform=14, surface=34, no_surface_fallback='48 uniform'),
    radial='near=0.03*head-box scene scale; far=P95 of original six-view native valid geometry about head-box eye',
    native_replay='only if changed eye lacks native cache: identical frozen six-view Pi3X for radial P95, never replace original depth/cloud',
    candidate_seed=42, training_jitter=False, candidate_budget=1200,
    support='at least one current RGB projection with valid depth; identical candidate mask for both scorers',
    new_scorer='W7 PersonViewScorer, RGB attention over all valid current views, no sensed depth input',
    old_scorer='original W1 network with padding adapter, original depth weighting',
    supervision='both 2D and 3D labels required for localization; shared realizable 2D-support mask; otherwise BCE only',
    loss_2d='original ROI(.2) + surface target; temperatures .01/.05; KL10+BCE',
    loss_3d='3D Gaussian candidate q sigma=.05*scene_scale; KL10+BCE; no XYZ regression',
    selection='own validation loss; no test or GT-coverage selection',
    optimizer=dict(name='Adam', learning_rate=1e-4, batch_size=8, epochs=100, patience=10),
    decoders=['global_mean', 'argmax'], units='cm', empty_pool='explicit abstention; all test IDs retained')


def cache_path(fold, sid):
    return OUT / fold / 'inputs' / (sid.replace('/', '__') + '.npz')


def npz(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **values)
    tmp.replace(path)


def frozen_sources():
    paths = list((ROOT / 'src/cvgte').glob('*.py'))
    paths += [ROOT / 'src/cvgte/wse_surface.cpp', sw.LIB,
              ROOT / 'src/scripts/launch_mvgt_factorial.py', ROOT / 'src/tests/test_mvgt_factorial.py']
    paths += list((ROOT / 'src/third_party/cyCodeBase_wse').glob('*.h'))
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = frozen_sources()
    path = OUT / 'source_hashes.json'
    if path.exists():
        assert json.loads(path.read_text()) == sources, 'Frozen source changed; do not mix experiments'
    else:
        for rel in sources:
            dest = OUT / 'source_snapshot' / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dest)
        atomic_json(path, sources)
    protocol = dict(policy=POLICY, source_sha256=sources,
        manifests={f: file_hash(ds.fold_dir(f) / 'manifest.jsonl') for f in FOLDS},
        parent_protocols={f: file_hash(w1.OUT / f / 'protocol.json') for f in FOLDS})
    path = OUT / 'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol
    else:
        atomic_json(path, protocol)


def verify(fold=None, deep=False):
    p = json.loads((OUT / 'protocol.json').read_text())
    assert p['policy'] == POLICY
    assert p['source_sha256'] == frozen_sources(), 'Factorial source changed after protocol lock'
    for f in ([fold] if fold else FOLDS):
        assert p['manifests'][f] == file_hash(ds.fold_dir(f) / 'manifest.jsonl')
        w1.verify(f)
        if deep:
            report = json.loads((OUT / f / 'prepared.json').read_text())
            assert report['status'] == 'complete'
            assert report['audit_sha256'] == file_hash(OUT / f / 'input_audit.jsonl')
            for r in read_jsonl(OUT / f / 'input_audit.jsonl'):
                if r['cache_sha256']:
                    assert file_hash(cache_path(f, r['sample_id'])) == r['cache_sha256']
            for split in ['train', 'val']:
                assert report['labels_sha256'][split] == file_hash(OUT / f / ('labels_' + split + '.jsonl'))
    return p


def head_eye(row, a):
    ids, pixels = [], []
    for i, view in enumerate(row['views']):
        box = view.get('head_bbox_xyxy')
        if box is None:
            continue
        x1, y1, x2, y2 = box
        if not np.isfinite(box).all() or x2 <= x1 or y2 <= y1:
            raise ValueError('invalid_head_box')
        pixels.append(undistort_pixel([[x1 + .5 * (x2-x1), y1 + .4 * (y2-y1)]], view, a['K'][i])[0])
        ids.append(i)
    eye, errors = triangulate(pixels, [a['K'][i] for i in ids], [a['RT'][i] for i in ids])
    return eye.astype(np.float32), errors


def round_inside(points, eye, direction, interval, tolerance=2e-6):
    vectors = np.asarray(points, float) - np.asarray(eye, float)
    radius = np.linalg.norm(vectors, axis=-1)
    cosine = (vectors @ unit(direction)) / np.maximum(radius, 1e-20)
    lo, hi = interval
    return (np.isfinite(vectors).all(-1) & (radius >= lo-tolerance) & (radius <= hi+tolerance)
            & (cosine >= np.cos(np.deg2rad(HALF_ANGLE))-tolerance))


def round_rays(direction):
    g = unit(direction)
    reference = np.array([0., 1., 0.]) if abs(g[1]) < .99 else np.array([1., 0., 0.])
    right = unit(np.cross(g, reference))
    up = np.cross(right, g)
    u = (np.arange(24) + .5) / 24
    cosine = 1 - u * (1 - np.cos(np.deg2rad(HALF_ANGLE)))
    sine = np.sqrt(1 - cosine**2)
    phi = np.arange(24) * np.pi * (3 - np.sqrt(5))
    ring = cosine[:, None] * g + sine[:, None] * (np.cos(phi)[:, None]*right + np.sin(phi)[:, None]*up)
    return np.vstack([g, ring]).astype(np.float32)


def head_condition(row, eye, direction, RT, views):
    frame = local_frame(direction, RT)
    uv = np.zeros((6, 9, 2), np.float32)
    pv = np.zeros((6, 9), bool)
    head = np.zeros(6, bool)
    meta = np.zeros((6, 10), np.float32)
    evidence = {x['camera_index']: x for x in views}
    for i, view in enumerate(row['views']):
        box = view.get('head_bbox_xyxy')
        if box is not None:
            lo, hi = np.asarray(box[:2]), np.asarray(box[2:])
            grid = (np.arange(3) + .5)/3
            x, y = np.meshgrid(lo[0]+grid[None, :]*(hi[0]-lo[0]), lo[1]+grid*(hi[1]-lo[1]))
            raw = np.stack([x.ravel(), y.ravel()], -1)
            uv[i] = undistort_pixel(raw, view, np.asarray(view['K'], float)) / [view['width'], view['height']]
            pv[i] = np.isfinite(uv[i]).all(-1) & (uv[i] >= 0).all(-1) & (uv[i] <= 1).all(-1)
            head[i] = pv[i].any()
            meta[i, 6:8] = (hi-lo) / [view['width'], view['height']]
        meta[i, 8] = head[i]
        if i in evidence:
            r = evidence[i]
            meta[i, :3] = np.asarray(r['direction_world']) @ frame
            meta[i, 3:6] = [np.log1p(r['raw_norm']), r['q_norm'], r['q_angle']]
            meta[i, 9] = 1
    return dict(eye_xyz=eye, local_frame=frame, head_uv=np.nan_to_num(uv),
                head_point_valid=pv, head_valid=head, head_metadata=meta)


class NativeBounds:
    def __init__(self):
        self.model = None

    def interval(self, row, a, eye, scale):
        if np.allclose(eye, a['eye_xyz_m'], rtol=0, atol=1e-5):
            return np.asarray([.03*scale, a['distance_interval_m'][1]], np.float32), 'unchanged_eye_original_P95'
        name = row['sample_id'].replace('/', '__') + '.npz'
        original = ROOT / 'outputs/uniform_gt_decode_v1/native_geometry' / row['scene'] / name
        path = original if original.exists() else OUT / 'native_bounds' / name
        if not path.exists():
            from .reconstruction import JointPi3X
            if self.model is None:
                self.model = JointPi3X()
            images, Ks = [], []
            for view in row['views']:
                im = cv2.cvtColor(cv2.imread(view['image']), cv2.COLOR_BGR2RGB)
                K = np.asarray(view['K'], np.float32).copy()
                K[0] *= 448/view['width']; K[1] *= 336/view['height']
                im = cv2.resize(im, (448, 336), interpolation=cv2.INTER_AREA)
                images.append(cv2.undistort(im, K, np.asarray(view['distortion'], float), None, K)); Ks.append(K)
            poses = np.tile(np.eye(4), (6, 1, 1)); poses[:, :3] = a['RT']; poses = np.linalg.inv(poses)
            geom = self.model.infer(np.stack(images), np.stack(Ks), poses)
            align = geom['alignment']
            assert align['camera_center_relative_rms'] <= .1 and max(align['camera_rotation_error_degrees']) <= 10
            npz(path, points=geom['points'].astype(np.float32), valid=geom['valid'])
            print('NATIVE_BOUND_REPLAY', row['sample_id'], flush=True)
        with np.load(path) as z:
            result = radial_interval(eye, z['points'], z['valid'], .03*scale, 95)
            reference = radial_interval(a['eye_xyz_m'], z['points'], z['valid'], .03*float(a['scene_scale_m']), 95)
        return result, dict(native_path=str(path), native_sha256=file_hash(path),
                            original_eye_replay_P95_difference=float(reference[1]-a['distance_interval_m'][1]))


def prepare_labels(fold, rows):
    # Labels enter only this separate export after all candidate inputs are built.
    label2 = ds.train_labels()
    allowed = {r['sample_id'] for r in rows if r['split'] in ['train', 'val']}
    label3 = {}
    with (ds.V2 / 'evaluation_only.jsonl').open() as fp:
        for line in fp:
            r = json.loads(line)
            if r['sample_id'] in allowed:
                label3[r['sample_id']] = ds.valid_point(r.get('target_3d', {}))
    audit = {}
    for split in ['train', 'val']:
        records = []
        for row in rows:
            if row['split'] != split:
                continue
            sid = row['sample_id']; l = label2[sid]; target = label3.get(sid)
            records.append(dict(sample_id=sid, split=split, **{k:l[k] for k in ['uv','location_valid','inout','inout_valid']},
                target_xyz=target.tolist() if target is not None else [0., 0., 0.],
                target_valid=target is not None, common_localization=target is not None and any(l['location_valid'])))
        w1.jsonl(OUT/fold/('labels_'+split+'.jsonl'), records)
        audit[split] = dict(total=len(records), common_localization=sum(r['common_localization'] for r in records),
                            bce_only=sum(not r['common_localization'] for r in records))
    return audit


def prepare():
    freeze(); verify(); torch.set_num_threads(2)
    start = time.time(); raw = w1.raw_table(); native = NativeBounds()
    rows_by_fold = {f:ds.rows_for(f) for f in FOLDS}
    rows = ds.shard_rows()
    unique = {r['sample_id']:r for r in rows}
    assert len(unique) == 2150
    membership = {f:{r['sample_id']:r['split'] for r in rs} for f,rs in rows_by_fold.items()}
    r0 = {}
    for f, rs in rows_by_fold.items():
        norms = np.concatenate([np.linalg.norm(raw[r['sample_id']]['raw'], axis=1) for r in rs if r['split']=='train'])
        r0[f] = float(np.median(norms))
        assert r0[f] == w1.protocol(f)['r0']
    audit = {f:[] for f in FOLDS}
    for index, row in enumerate(rows):
        sid = row['sample_id']
        with np.load(row['cache_path']) as z:
            a = {k:z[k] for k in ['K','RT','image_hw','depth_m','depth_valid','scene_scale_m','eye_xyz_m','distance_interval_m','proposal_cloud']}
        reason = None
        try:
            eye, errors = head_eye(row, a)
        except ValueError as exc:
            reason = 'head_box_eye_failure: ' + str(exc)
        if reason:
            for fold in FOLDS:
                if sid in membership[fold]:
                    audit[fold].append(dict(sample_id=sid, split=membership[fold][sid], scene=row['scene'],
                        ray_usable=False, wse_usable=False, reason=reason, cache_sha256=None))
            continue
        scale = scene_scale(eye, a['RT'])
        interval, bound_source = native.interval(row, a, eye, scale)
        with np.load(row['feature_cache_path']) as z:
            gat, head = z['camera_directions_gat'], z['head_available']
        source = dict(geometry_sha256=file_hash(row['cache_path']),
            feature_geometry_sha256=file_hash(row['feature_cache_path']),
            semantic_sha256=file_hash(ss.FEAT/'siglip2'/(sid.replace('/','__')+'.npz')))
        for fold in FOLDS:
            if sid not in membership[fold]:
                continue
            direction, views, cancellation = w1.fuse_views(row['views'], gat, head, a['RT'], eye,
                                                          np.linalg.norm(raw[sid]['raw'], axis=1), r0[fold])
            rays = round_rays(direction)
            centers, widths, counts = surface_proposals(eye, rays, a['proposal_cloud'], scale, interval)
            params = dict(eye_xyz_m=eye, rays_world=rays, distance_interval_m=interval, points_per_ray=48,
                          surface_centers=centers, surface_widths=widths, surface_counts=counts)
            ray, fallback = queries(params, sid, 'surface_mixed', 0, 42, False)
            assert round_inside(ray, eye, direction, interval, 1e-4).all()
            original_ids = np.flatnonzero(round_inside(a['proposal_cloud'], eye, direction, interval, 0))
            pool = a['proposal_cloud'][original_ids]
            points, local_ids, meta = sw.select_surface(pool, eye, direction, HALF_ANGLE, interval, scale, sid)
            ids = original_ids[local_ids]
            assert np.array_equal(points, a['proposal_cloud'][ids])
            assert not len(points) or round_inside(points, eye, direction, interval).all()
            rm = input_mask(ray, a)
            wm = input_mask(points, a) if len(points) else np.zeros(0, bool)
            condition = head_condition(row, eye, direction, a['RT'], views)
            path = cache_path(fold, sid)
            npz(path, **condition, scene_scale_m=np.float32(scale), distance_interval_m=interval,
                direction_world=direction.astype(np.float32), ray_points=ray, ray_mask=rm,
                wse_points=points, wse_mask=wm, wse_source_indices=ids)
            audit[fold].append(dict(sample_id=sid, split=membership[fold][sid], scene=row['scene'],
                cache_sha256=file_hash(path), **source, ray_selected=len(ray), wse_selected=len(points),
                ray_supported=int(rm.sum()), wse_supported=int(wm.sum()), ray_usable=bool(rm.any()), wse_usable=bool(wm.any()),
                reason=None, ray_reason=None if rm.any() else 'no_supported_ray_candidate',
                wse_reason=None if wm.any() else ('empty_surface_pool' if not len(points) else 'no_supported_surface_candidate'),
                eye_reprojection_mean=float(errors.mean()), eye_change=float(np.linalg.norm(eye-a['eye_xyz_m'])),
                interval=interval.tolist(), bound_source=bound_source, fallback_rays=int(fallback),
                direction=direction.tolist(), cancellation=bool(cancellation), wse=meta))
        if index % 25 == 0:
            atomic_json(OUT/'prepare_progress.json',dict(stage='input_candidates',completed=index+1,total=len(rows),seconds=time.time()-start))
            print('FACTORIAL_PREPARE',index+1,len(rows),round(time.time()-start,1),flush=True)
    for fold in FOLDS:
        by_id = {r['sample_id']:r for r in audit[fold]}
        ordered = [by_id[r['sample_id']] for r in rows_by_fold[fold]]
        w1.jsonl(OUT/fold/'input_audit.jsonl', ordered)
        labels = prepare_labels(fold, rows_by_fold[fold])
        counts = {s:dict(total=sum(r['split']==s for r in ordered),
                    ray_usable=sum(r['split']==s and r['ray_usable'] for r in ordered),
                    wse_usable=sum(r['split']==s and r['wse_usable'] for r in ordered)) for s in ['train','val','test']}
        atomic_json(OUT/fold/'prepared.json',dict(status='complete',fold=fold,r0=r0[fold],counts=counts,label_audit=labels,
            audit_sha256=file_hash(OUT/fold/'input_audit.jsonl'),
            labels_sha256={s:file_hash(OUT/fold/('labels_'+s+'.jsonl')) for s in ['train','val']},
            source_label_sha256={n:file_hash(ds.V2/n) for n in ['labels2d.jsonl','evaluation_only.jsonl']}))
    atomic_json(OUT/'prepare_progress.json',dict(status='complete',total=len(rows),seconds=time.time()-start))
    print('FACTORIAL_INPUTS_COMPLETE',flush=True)


@lru_cache(maxsize=4)
def audit_table(fold):
    return {r['sample_id']:r for r in read_jsonl(OUT/fold/'input_audit.jsonl')}


@lru_cache(maxsize=128)
def cached(fold, sid):
    with np.load(cache_path(fold, sid)) as z:
        return {k:z[k].copy() for k in z.files}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['freeze','prepare'])
    args = parser.parse_args()
    (freeze if args.stage == 'freeze' else prepare)()
