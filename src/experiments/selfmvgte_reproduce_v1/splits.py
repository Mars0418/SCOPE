"""Freeze input-only LOSO manifests; no gaze annotation is consulted."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT = ROOT / 'outputs/selfmvgte_reproduce_v1/loso'
SCENES = ['Commons', 'Kitchen', 'Lab', 'Shop']


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_once(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_text() == content, ('frozen_split_changed', str(path))
    else:
        temp = path.with_suffix(path.suffix + '.tmp')
        temp.write_text(content)
        temp.replace(path)


def create():
    source = ROOT / 'outputs/mvgt_preprocessed_full_v2/inputs.jsonl'
    cache_manifest = ROOT / 'outputs/mvgt_mixed_split_v1/mixed/manifest.jsonl'
    raw = [json.loads(line) for line in source.read_text().splitlines()]
    cached = {r['sample_id']: r for r in map(json.loads, cache_manifest.read_text().splitlines())}
    eligible = []
    excluded = []
    for row in raw:
        heads = sum(v['head_bbox_xyxy'] is not None for v in row['views'])
        assert len(row['views']) == 6
        if heads < 2:
            excluded.append(dict(sample_id=row['sample_id'], reason='fewer_than_two_visible_heads'))
            continue
        assert row['sample_id'] in cached, ('input_cache_missing', row['sample_id'])
        c = cached[row['sample_id']]
        # Do not propagate mixed split, WSE/Pi3X inputs, or old GT-based filters.
        eligible.append(dict(sample_id=row['sample_id'], scene=row['scene'], subject=row['subject'], views=row['views'],
            feature_cache_path=c['feature_cache_path'], geometry_cache_path=str(ROOT / 'outputs/selfmvgte_paper_v1/geometry' /
                (row['sample_id'].replace('/', '__') + '.npz'))))
    assert {r['sample_id'] for r in eligible} == set(cached)
    summaries = {}
    for fold in SCENES:
        validation = set()
        for scene in SCENES:
            if scene == fold:
                continue
            subjects = sorted({r['subject'] for r in eligible if r['scene'] == scene},
                key=lambda s: hashlib.sha256(f'42:{scene}:{s}'.encode()).hexdigest())
            n = min(len(subjects)-1, max(1, math.ceil(len(subjects)*.1)))
            validation.update((scene, s) for s in subjects[:n])
        manifest = [dict(r, split='test' if r['scene'] == fold else
                         ('val' if (r['scene'],r['subject']) in validation else 'train')) for r in eligible]
        ids = {s: {r['sample_id'] for r in manifest if r['split'] == s} for s in ['train','val','test']}
        images = {s: {v['image'] for r in manifest if r['split'] == s for v in r['views']} for s in ids}
        groups = {s: {(r['scene'],r['subject']) for r in manifest if r['split'] == s} for s in ids}
        for a,b in [('train','val'),('train','test'),('val','test')]:
            assert not ids[a]&ids[b] and not images[a]&images[b] and not groups[a]&groups[b]
        assert all((r['scene'] == fold) == (r['split'] == 'test') for r in manifest)
        p = OUT / fold / 'manifest.jsonl'
        write_once(p, ''.join(json.dumps(r)+'\n' for r in manifest))
        summaries[fold] = dict(counts={s:len(v) for s,v in ids.items()}, validation_subjects=sorted(map(list,validation)),
            manifest_sha256=digest(p), image_overlap=0, subject_overlap=0, heldout_scene_in_train_or_val=0)
    audit = dict(raw_samples=len(raw), eligible_samples=len(eligible),
        raw_scene_counts=dict(Counter(r['scene'] for r in raw)), eligible_scene_counts=dict(Counter(r['scene'] for r in eligible)),
        excluded=excluded, gaze_GT_used_for_filtering=False, source_input_sha256=digest(source), cache_manifest_sha256=digest(cache_manifest),
        folds=summaries, validation_rule='seed42 hash by scene/subject, ceil(10% subjects) per training scene, matching prior project subject split',
        checkpoint_rule='minimum validation pseudo-supervision loss; no MVGT 3D GT in selection/early stopping',
        aggregation='equal-weight four-scene macro per seed; pooled sample/view metrics reported separately',
        status='split_only; teacher and geometry/model protocol must pass separate preflight before formal training')
    write_once(OUT/'split_audit.json', json.dumps(audit,indent=2)+'\n')
    print(json.dumps({k:v for k,v in audit.items() if k!='excluded'},indent=2))


if __name__ == '__main__':
    create()
