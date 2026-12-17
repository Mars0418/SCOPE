"""Evaluate frozen teachers and isolate source training / MVGT input effects.

These are post-hoc diagnostics, not checkpoint-selection scores. Source test
subsets must not be used to choose a replacement teacher. No training or writes
to the historical P experiments take place here.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from experiments.selfmvgte_paper_v2.common import ROOT, atomic, digest, rows, cache_path
from experiments.selfmvgte_paper_v2.teacher import TokenTeacher, load_decoder
from cvgte.adapters import OriginalGazelle, GaTDirection
from cvgte.evaluation import average_precision

OUT = ROOT / 'outputs/selfmvgte_reproduce_v1/teacher_diagnostics'
OLD = ROOT / 'outputs/selfmvgte_paper_v2/teacher'


def constructors():
    original = OriginalGazelle(ROOT)
    models = {}
    for name, filename in [('gf15', 'gf15.pt'), ('final', 'final.pt')]:
        model = TokenTeacher(original.model.backbone).cuda().eval()
        checkpoint = torch.load(OLD / filename, map_location='cpu', weights_only=True)
        load_decoder(model, checkpoint['state_dict'])
        models[name] = model
    return original, models


def public_features(model, features, boxes):
    x = model.linear(features) + model.pos_embed
    masks = torch.cat(model.get_input_head_maps([[b] for b in boxes]), 0).to(x.device)
    x = (x + masks[:, None] * model.head_token.weight[..., None, None]).flatten(2).transpose(1, 2)
    x = model.transformer(torch.cat([model.inout_token.weight[None].expand(len(x), -1, -1), x], 1))
    prob = model.inout_head(x[:, 0]).squeeze(-1)
    heat = model.heatmap_head(x[:, 1:].transpose(1, 2).reshape(len(x), 256, 32, 32))
    return F.interpolate(heat, size=(448, 448), mode='bilinear', align_corners=False).squeeze(1), prob


def predictions(heat, probability):
    peak = heat.flatten(1).argmax(-1)
    uv = torch.stack([(peak % 448 + .5) / 448, (peak // 448 + .5) / 448], -1)
    return uv.cpu().numpy(), probability.cpu().numpy()


class Accumulator:
    def __init__(self):
        self.records = []

    def add(self, ids, heat, prob, annotations):
        uv, probability = predictions(heat, prob)
        heat = heat.flatten(1)
        hm = heat.mean(-1).cpu().numpy()
        hmax = heat.amax(-1).cpu().numpy()
        for i, (sid, ann) in enumerate(zip(ids, annotations)):
            target = np.asarray(ann['uv'], dtype=float).reshape(-1, 2)
            valid = np.isfinite(target).all(-1) & (target >= 0).all(-1) & (target <= 1).all(-1)
            target = target[valid]
            use = bool(ann['location_valid']) and len(target) > 0
            self.records.append(dict(id=sid, inside=int(ann['inside']), probability=float(probability[i]),
                uv=uv[i].tolist(), mean_l2=float(np.linalg.norm(uv[i] - target.mean(0))) if use else None,
                min_l2=float(np.linalg.norm(uv[i] - target, axis=-1).min()) if use else None,
                heat_mean=float(hm[i]), heat_max=float(hmax[i])))

    def summary(self):
        d = self.records
        truth = np.asarray([r['inside'] for r in d])
        prob = np.asarray([r['probability'] for r in d])
        result = dict(samples=len(d), location_samples=sum(r['mean_l2'] is not None for r in d),
            in_fraction=float(truth.mean()), predicted_in_fraction=float((prob >= .5).mean()),
            ap=average_precision(truth.tolist(), prob.tolist()) if len(set(truth)) > 1 else None,
            bce=float(-(truth*np.log(np.clip(prob, 1e-7, 1)) + (1-truth)*np.log(np.clip(1-prob, 1e-7, 1))).mean()),
            brier=float(np.mean((prob-truth)**2)))
        for key in ['mean_l2', 'min_l2', 'heat_mean', 'heat_max']:
            values = [r[key] for r in d if r[key] is not None]
            result[key] = float(np.mean(values)) if values else None
        for label in [0, 1]:
            result[f'mean_probability_gt_{label}'] = float(prob[truth == label].mean()) if (truth == label).any() else None
        return result


class SourceDataset(torch.utils.data.Dataset):
    def __init__(self, name, split, transform, gat_transform, count):
        self.transform, self.gat_transform = transform, gat_transform
        self.root = ROOT / 'data/selfmvgte_teacher' / name
        records = json.loads((self.root / f'{split}_preprocessed.json').read_text())
        if name == 'vat':
            records = [f for s in records for f in s['frames']]
        all_entries = []
        invalid = []
        for f in records:
            for i, h in enumerate(f['heads']):
                b = np.asarray(h['bbox'], float)
                sid = f['path'] + ':' + str(i)
                if h['inout'] not in [0, 1]:
                    continue
                if not np.isfinite(b).all() or b[2] <= b[0] or b[3] <= b[1]:
                    invalid.append(sid)
                    continue
                all_entries.append((sid, f['path'], h))
        # Fixed hash selection independent of labels and model predictions.
        all_entries.sort(key=lambda x: hashlib.sha256(('selfmvgte-diag-v1:' + x[0]).encode()).hexdigest())
        self.entries = all_entries[:count]
        self.audit = dict(dataset=name, split=split, available=len(all_entries), excluded=invalid,
            selected_ids=[x[0] for x in self.entries], annotations_sha256=digest(self.root / f'{split}_preprocessed.json'),
            interpretation='training-fit diagnostic' if split == 'train' else 'source benchmark diagnostic; prohibited for checkpoint/config selection')

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        sid, path, head = self.entries[i]
        image = Image.open(self.root / path).convert('RGB')
        w, h = image.size
        b = head['bbox']
        box = [b[0]/w, b[1]/h, b[2]/w, b[3]/h]
        crop = self.gat_transform({'images': [np.array(image, copy=True)], 'head_bbox': [list(b)]})['images']
        uv = list(zip(head['gazex_norm'], head['gazey_norm']))
        return dict(id=sid, image=self.transform(image), crop=crop, box=box,
            annotation=dict(inside=head['inout'], location_valid=head['inout'] == 1, uv=uv))


def collate(items):
    return dict(ids=[i['id'] for i in items], images=torch.stack([i['image'] for i in items]),
        crops=torch.stack([i['crop'] for i in items]), boxes=[i['box'] for i in items],
        annotations=[i['annotation'] for i in items])


def provenance():
    return dict(script_sha256=digest(__file__), old_teacher_protocol_sha256=digest(OLD / 'protocol.json'),
        checkpoints={k: digest(OLD / (k + '.pt')) for k in ['gf15', 'final']},
        warning='Post-hoc teacher diagnosis, not a formal LOSO result and not source-test model selection.')


@torch.inference_mode()
def source(name, split, count):
    original, models = constructors()
    gat = GaTDirection(ROOT)
    ds = SourceDataset(name, split, original.transform, gat.transform, count)
    acc = {k: Accumulator() for k in ['public', 'gf15', 'final', 'final_zero', 'final_reversed']}
    loader = torch.utils.data.DataLoader(ds, batch_size=4, num_workers=4, collate_fn=collate, pin_memory=True)
    started = time.time()
    for index, b in enumerate(loader):
        feature = original.model.backbone(b['images'].cuda())
        direction = F.normalize(gat.model(b['crops'].cuda())['gaze'][:, 0], dim=-1)
        outputs = {'public': public_features(original.model, feature, b['boxes'])}
        for key, model in models.items():
            outputs[key] = model.features(feature, b['boxes'], direction)
        outputs['final_zero'] = models['final'].features(feature, b['boxes'], torch.zeros_like(direction))
        outputs['final_reversed'] = models['final'].features(feature, b['boxes'], -direction)
        for key, (heat, prob) in outputs.items():
            acc[key].add(b['ids'], heat, prob, b['annotations'])
        if index % 32 == 0:
            print('SOURCE_DIAGNOSTIC', name, split, min((index+1)*4, len(ds)), len(ds), round(time.time()-started, 1), flush=True)
    result = dict(provenance=provenance(), audit=ds.audit,
        models={k: v.summary() for k, v in acc.items()}, seconds=time.time()-started)
    atomic(OUT / f'{name}_{split}.json', result)
    atomic(OUT / f'{name}_{split}_predictions.json', {k: v.records for k, v in acc.items()})
    print('SOURCE_COMPLETE', json.dumps({k: v for k, v in result.items() if k != 'audit'}), flush=True)


@torch.inference_mode()
def mvgt():
    import cv2
    from cvgte.preprocess import canonical_camera, undistort_pixel
    from experiments.selfmvgte_paper_v2.data import labels
    original, models = constructors()
    target = labels('val')
    subset = [r for r in rows() if r['split'] == 'val']
    acc = {k: Accumulator() for k in ['public', 'gf15_single', 'gf15_multi', 'final_single', 'final_multi', 'final_zero', 'final_reversed']}
    equivalence = []
    started = time.time()
    for index, row in enumerate(subset):
        sid = row['sample_id']
        with np.load(cache_path(row)) as z:
            a = {k: z[k] for k in z.files}
        ids = np.flatnonzero(a['head_available'])
        with np.load(row['feature_cache_path']) as z:
            features = torch.from_numpy(z['semantic'].astype(np.float32)).cuda()
            single = z['camera_directions_gat'].copy()
        assert single.shape == (len(ids), 3)
        multi = np.einsum('cij,j->ci', a['RT'][ids, :, :3], a['direction_world']) * np.array([-1., -1., 1.])
        boxes = []
        for i in ids:
            v = row['views'][i]
            x1, y1, x2, y2 = v['head_bbox_xyxy']
            c = undistort_pixel([[x1,y1],[x2,y1],[x1,y2],[x2,y2]], v, canonical_camera(v,448))
            boxes.append(np.clip(np.r_[c.min(0), c.max(0)] / 448, 0, 1).tolist())
        feature = features[ids]
        dsingle = F.normalize(torch.as_tensor(single, dtype=torch.float32, device='cuda'), dim=-1)
        dmulti = F.normalize(torch.as_tensor(multi, dtype=torch.float32, device='cuda'), dim=-1)
        outputs = {'public': public_features(original.model, feature, boxes)}
        for key, model in models.items():
            outputs[key + '_single'] = model.features(feature, boxes, dsingle)
            outputs[key + '_multi'] = model.features(feature, boxes, dmulti)
        outputs['final_zero'] = models['final'].features(feature, boxes, torch.zeros_like(dmulti))
        outputs['final_reversed'] = models['final'].features(feature, boxes, -dmulti)
        y = target[sid]
        annotations = [dict(inside=y['inout'][i], location_valid=y['location_valid'][i], uv=[y['uv'][i].tolist()]) for i in ids]
        names = [sid + ':Cam' + str(i+1) for i in ids]
        for key, (heat, probability) in outputs.items():
            acc[key].add(names, heat, probability, annotations)
        if index < 8:
            images = []
            for i in ids:
                v = row['views'][i]
                raw = cv2.cvtColor(cv2.imread(v['image']), cv2.COLOR_BGR2RGB)
                small = cv2.resize(raw, (448,448), interpolation=cv2.INTER_AREA)
                k = canonical_camera(v, 448)
                images.append(Image.fromarray(cv2.undistort(small, k, np.asarray(v['distortion']), None, k)))
            direct = original.model.backbone(torch.stack([original.transform(im) for im in images]).cuda())
            direct_h, direct_p = models['final'].features(direct, boxes, dmulti)
            cached_h, cached_p = outputs['final_multi']
            public_native = original.model({'images': torch.stack([original.transform(im) for im in images]).cuda(), 'bboxes': [[b] for b in boxes]})
            public_h, public_p = public_features(original.model, direct, boxes)
            native_h = F.interpolate(torch.cat(public_native['heatmap'])[:, None], (448,448), mode='bilinear', align_corners=False).squeeze(1)
            equivalence.append(dict(sample_id=sid,
                feature_relative_l2=float(torch.linalg.vector_norm(direct-feature)/torch.linalg.vector_norm(direct)),
                feature_max_abs=float((direct-feature).abs().max()),
                token_heat_max_abs=float((direct_h-cached_h).abs().max()),
                token_probability_max_abs=float((direct_p-cached_p).abs().max()),
                public_feature_path_heat_max_abs=float((native_h-public_h).abs().max()),
                public_feature_path_probability_max_abs=float((torch.cat(public_native['inout'])-public_p).abs().max())))
        if index % 20 == 0:
            print('MVGT_DIAGNOSTIC', index+1, len(subset), round(time.time()-started,1), flush=True)
    result = dict(provenance=provenance(), split='historically inspected mixed val only; post-hoc diagnostic',
        models={k: v.summary() for k, v in acc.items()}, feature_equivalence=equivalence, seconds=time.time()-started)
    atomic(OUT / 'mvgt.json', result)
    atomic(OUT / 'mvgt_predictions.json', {k: v.records for k, v in acc.items()})
    print('MVGT_COMPLETE', json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['source', 'mvgt'])
    p.add_argument('--dataset', choices=['gf', 'vat'])
    p.add_argument('--split', choices=['train', 'test'])
    p.add_argument('--count', type=int, default=1024)
    args = p.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == 'source':
        source(args.dataset, args.split, args.count)
    else:
        mvgt()
