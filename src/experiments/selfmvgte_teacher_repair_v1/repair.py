"""Exclude invalid source head boxes while preserving checkpoint sample indices.

The frozen v2 sources, source annotations, and MVGT experiments are not edited.
The original permutation and groups of 60 remain intact. The collator removes
invalid records inside their original group, so v2's loss uses the actual valid
sample count. No replacement crop, direction, or label is invented.
"""
import argparse
import fcntl
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from experiments.selfmvgte_paper_v2 import teacher
from experiments.selfmvgte_paper_v2.common import ROOT, atomic, digest

OUT = ROOT / 'outputs/selfmvgte_teacher_repair_v1'
AMENDMENT = OUT / 'amendment.json'
BASE_DATASET = teacher.SourceDataset
BASE_LOADER = torch.utils.data.DataLoader
BASE_SAVE = teacher.save


def invalid_entries(dataset):
    result = []
    for index, (path, head, source) in enumerate(dataset.entries):
        box = np.asarray(head['bbox'], dtype=float)
        if (box.shape != (4,) or not np.isfinite(box).all()
                or box[2] <= box[0] or box[3] <= box[1]):
            result.append(dict(index=index, source=source, path=path,
                               bbox=head['bbox'], reason='invalid_head_box'))
    return result


def source_manifest_hashes():
    result = {}
    for source in ['gf', 'vat']:
        ready = ROOT / f'data/selfmvgte_teacher/{source}/ready.json'
        data_root = Path(json.loads(ready.read_text())['data_root'])
        result[source] = digest(data_root / 'train_preprocessed.json')
    return result


def audit():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = teacher.frozen_protocol()
    datasets = {}
    for phase in ['gf', 'mixed']:
        dataset = BASE_DATASET(phase, None, None)
        invalid = invalid_entries(dataset)
        datasets[phase] = dict(total=len(dataset), valid=len(dataset)-len(invalid),
                               excluded=invalid)
    assert len(datasets['gf']['excluded']) == 1, datasets
    assert datasets['mixed']['excluded'] == datasets['gf']['excluded'], datasets
    excluded = datasets['gf']['excluded'][0]
    assert excluded['index'] == 88915 and excluded['bbox'] == [366.592, 260.546, 366.592, 260.546]
    order = np.random.default_rng(43).permutation(datasets['gf']['total'])
    position = int(np.flatnonzero(order == excluded['index'])[0])
    checkpoint = teacher.TD / 'last.pt'
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert ck['protocol_sha256'] == protocol
    assert (ck['phase'], ck['epoch'], ck['next_group'], ck['complete']) == ('gf', 1, 1900, False)
    assert ck['order_sha256'] == hashlib.sha256(order.tobytes()).hexdigest()
    assert position >= ck['next_group'] * 60
    assert ck['optimizer']['state'] and all(k in ck['rng'] for k in ['cpu', 'cuda', 'numpy', 'python'])
    for value in ck['state_dict'].values():
        assert torch.isfinite(value).all()
    for state in ck['optimizer']['state'].values():
        for value in state.values():
            if torch.is_tensor(value):
                assert torch.isfinite(value).all()
    backup = OUT / 'baseline_last.pt'
    if not backup.exists():
        shutil.copy2(checkpoint, backup)
    assert digest(backup) == digest(checkpoint)
    for name in ['protocol.json', 'progress.json']:
        target = OUT / ('baseline_' + name)
        if not target.exists():
            shutil.copy2(teacher.TD / name, target)
    amendment = dict(
        repair='exclude_invalid_source_head_boxes_keep_original_indices_v1',
        runtime_source_sha256=digest(Path(__file__)),
        base_teacher_protocol_sha256=protocol,
        source_manifest_sha256=source_manifest_hashes(), datasets=datasets,
        baseline_checkpoint_sha256=digest(backup),
        resume=dict(phase='gf', epoch=1, next_group=1900, samples_seen=ck['seen']),
        failing_sample=dict(index=excluded['index'], position_zero_based=position,
                            group_one_based=position // 60 + 1),
        batch_policy='Preserve indices, permutation, and groups; omit invalid records at collation. One affected full group has 59 valid samples; existing loss normalizes by actual counts.',
        unchanged=['model', 'loss formula', 'learning rate', 'augmentation for valid samples',
                   'original source annotations', 'MVGT split', 'P01/P02', 'checkpoint selection'],
        resource_policy=dict(allowed_nodes=['gpu03', 'gpu07'], capacity=16))
    if AMENDMENT.exists():
        assert json.loads(AMENDMENT.read_text()) == amendment
    else:
        atomic(AMENDMENT, amendment)
    print('REPAIR_AUDIT', json.dumps(amendment), flush=True)


def verify_amendment():
    amendment = json.loads(AMENDMENT.read_text())
    assert digest(Path(__file__)) == amendment['runtime_source_sha256']
    assert teacher.frozen_protocol() == amendment['base_teacher_protocol_sha256']
    assert source_manifest_hashes() == amendment['source_manifest_sha256']
    return amendment


class ValidSourceDataset(BASE_DATASET):
    def __init__(self, phase, transform, gat_transform):
        super().__init__(phase, transform, gat_transform)
        expected = json.loads(AMENDMENT.read_text())['datasets'][phase]
        invalid = invalid_entries(self)
        assert len(self) == expected['total'] and invalid == expected['excluded']
        self.invalid_indices = {entry['index'] for entry in invalid}

    def __getitem__(self, index):
        if int(index) in self.invalid_indices:
            return None
        return super().__getitem__(index)


def valid_collate(batch):
    valid = [sample for sample in batch if sample is not None]
    if not valid:
        raise RuntimeError('Entire source batch invalid; review source audit before proceeding')
    return default_collate(valid)


class ValidDataLoader(BASE_LOADER):
    def __init__(self, dataset, *args, **kwargs):
        if isinstance(dataset, ValidSourceDataset):
            assert 'collate_fn' not in kwargs
            kwargs['collate_fn'] = valid_collate
        super().__init__(dataset, *args, **kwargs)


def gat_transform():
    sys.path.insert(0, str(ROOT / 'src/vendor/gaze3d'))
    from src.data.components.transforms import BboxReshape, ToImage, Crop, Concatenate, ToTensor, Normalize
    from torchvision.transforms import Compose
    return Compose([BboxReshape(square=True, ratio=-.1), ToImage(), Crop(224),
                    Concatenate(), ToTensor(), Normalize([.485, .456, .406], [.229, .224, .225])])


def verify():
    amendment = verify_amendment()
    from torchvision import transforms
    transform = transforms.Compose([transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225]), transforms.Resize((448, 448))])
    original = BASE_DATASET('gf', transform, gat_transform())
    original.epoch = 1
    fixed = ValidSourceDataset('gf', transform, gat_transform())
    fixed.epoch = 1
    bad = amendment['failing_sample']['index']
    try:
        original[bad]
    except RuntimeError as exc:
        assert 'input of size 0' in str(exc), str(exc)
        error = str(exc)
    else:
        raise AssertionError('Original empty-crop failure did not reproduce')
    assert fixed[bad] is None
    order = np.random.default_rng(43).permutation(len(original))
    group = amendment['failing_sample']['group_one_based'] - 1
    indices = order[group*60:(group+1)*60].tolist()
    batch = next(iter(ValidDataLoader(fixed, batch_sampler=[indices], num_workers=0)))
    assert batch[0].shape[0] == 59 and batch[2].shape[0] == 59
    assert all(torch.isfinite(value).all() for value in batch)
    compared = [index for index in indices if index != bad][:3]
    for index in compared:
        assert all(torch.equal(a, b) for a, b in zip(original[index], fixed[index]))
    ck = torch.load(OUT / 'baseline_last.pt', map_location='cpu', weights_only=False)
    assert ck['order_sha256'] == hashlib.sha256(order.tobytes()).hexdigest()
    # Also exercise the actual worker path that previously raised in DataLoader.
    worker_batch = next(iter(ValidDataLoader(fixed, batch_sampler=[indices], num_workers=2,
                                            generator=torch.Generator().manual_seed(43))))
    assert all(torch.equal(a, b) for a, b in zip(batch, worker_batch))
    result = dict(status='passed', reproduced_error=error, affected_batch_valid_samples=59,
                  unchanged_valid_samples=compared, multiprocess_equal=True,
                  original_order_sha256=ck['order_sha256'],
                  resume_group=ck['next_group'], amendment_sha256=digest(AMENDMENT))
    atomic(OUT / 'verification.json', result)
    print('REPAIR_VERIFIED', json.dumps(result), flush=True)


def save_with_amendment(path, value):
    value = dict(value, runtime_amendment_sha256=digest(AMENDMENT))
    BASE_SAVE(path, value)


def train(phase, epoch):
    amendment = verify_amendment()
    verification = json.loads((OUT / 'verification.json').read_text())
    assert verification['status'] == 'passed' and verification['amendment_sha256'] == digest(AMENDMENT)
    with (OUT / 'teacher_train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ck = torch.load(teacher.TD / 'last.pt', map_location='cpu', weights_only=False)
        if 'runtime_amendment_sha256' in ck:
            assert ck['runtime_amendment_sha256'] == digest(AMENDMENT)
        else:
            assert digest(teacher.TD / 'last.pt') == amendment['baseline_checkpoint_sha256']
        print('REPAIR_RESUME', json.dumps(dict(phase=ck['phase'], epoch=ck['epoch'],
              next_group=ck['next_group'], amendment_sha256=digest(AMENDMENT))), flush=True)
        del ck
        teacher.SourceDataset = ValidSourceDataset
        torch.utils.data.DataLoader = ValidDataLoader
        teacher.save = save_with_amendment
        try:
            teacher.train(phase, epoch)
        finally:
            teacher.SourceDataset = BASE_DATASET
            torch.utils.data.DataLoader = BASE_LOADER
            teacher.save = BASE_SAVE
        result_path = teacher.TD / f'{phase}_epoch{epoch:02d}.json'
        result = json.loads(result_path.read_text())
        result['runtime_amendment_sha256'] = digest(AMENDMENT)
        result['excluded_source_records'] = len(amendment['datasets'][phase]['excluded'])
        atomic(result_path, result)


def infer():
    verify_amendment()
    ck = torch.load(teacher.TD / 'final.pt', map_location='cpu', weights_only=True)
    assert ck['runtime_amendment_sha256'] == digest(AMENDMENT)
    del ck
    teacher.infer()
    atomic(teacher.TD / 'pseudo_runtime.json', dict(amendment_sha256=digest(AMENDMENT),
        checkpoint_sha256=digest(teacher.TD / 'final.pt'), pseudo_sha256=digest(teacher.TD / 'pseudo.jsonl')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['audit', 'verify', 'train', 'infer'])
    parser.add_argument('--phase', choices=['gf', 'mixed'])
    parser.add_argument('--epoch', type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == 'train':
        train(args.phase, args.epoch)
    else:
        globals()[args.stage]()
