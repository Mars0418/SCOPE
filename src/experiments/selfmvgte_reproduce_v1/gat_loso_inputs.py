"""Reuse frozen LOSO geometry, bind a source-selected teacher without MVGT GT."""
import argparse
import json
import shutil
from functools import lru_cache

import numpy as np

from experiments.selfmvgte_paper_v2.common import ROOT,atomic,digest
from . import loso_inputs as reference
from . import mixed_teacher as mixed
from .loso_protocol import prohibit_gaze_GT

BASE=reference.BASE
OUT=reference.OUT
MAIN=BASE/'gat_teacher_loso_v1'
geometry=reference.geometry
support_count=reference.support_count
prepare=reference.prepare


def bind(variant,lr_mode):
    with prohibit_gaze_GT():
        source=mixed.BASE/variant/lr_mode/'mvgt_pseudo'
        summary=json.loads((source/'summary.json').read_text())
        assert summary['status']=='complete' and summary['samples']==2150 and summary['no_MVGT_GT_access']
        assert summary['pseudo_sha256']==digest(source/'pseudo.jsonl')
        assert summary['protocol_sha256']==digest(source/'protocol.json')
        decision=json.loads((mixed.BASE/'teacher_selection.json').read_text())
        assert decision['variant']==variant and decision['lr_mode']==lr_mode
        assert decision['checkpoint_sha256']==summary['checkpoint_sha256']
        assert decision['selection_data']=='GF/VAT source validation only; no MVGT GT or source test'
        binding=dict(variant=variant,lr_mode=lr_mode,source_directory=str(source),
            checkpoint_sha256=summary['checkpoint_sha256'],pseudo_sha256=summary['pseudo_sha256'],
            pseudo_protocol_sha256=summary['protocol_sha256'],teacher_selection_sha256=digest(mixed.BASE/'teacher_selection.json'))
        MAIN.mkdir(parents=True,exist_ok=True)
        if (MAIN/'teacher_binding.json').exists():
            assert json.loads((MAIN/'teacher_binding.json').read_text())==binding
            verify();return
        target=MAIN/'teacher';target.mkdir(exist_ok=True)
        for name in ['summary.json','protocol.json','pseudo.jsonl']:
            shutil.copy2(source/name,target/name)
        shutil.copy2(mixed.BASE/'teacher_selection.json',target/'selection.json')
        atomic(MAIN/'teacher_binding.json',binding)
        verify();print('MAIN_TEACHER_BOUND',json.dumps(binding),flush=True)


def verify(deep=False):
    reference.verify(deep=deep)
    binding=json.loads((MAIN/'teacher_binding.json').read_text())
    assert binding['pseudo_sha256']==digest(MAIN/'teacher/pseudo.jsonl')
    assert binding['pseudo_protocol_sha256']==digest(MAIN/'teacher/protocol.json')
    assert binding['teacher_selection_sha256']==digest(MAIN/'teacher/selection.json')
    teacher_summary=json.loads((MAIN/'teacher/summary.json').read_text())
    assert teacher_summary['checkpoint_sha256']==binding['checkpoint_sha256']
    assert teacher_summary['pseudo_sha256']==binding['pseudo_sha256']
    labels=load_labels()
    rows=reference.all_rows()
    assert set(labels)=={r['sample_id'] for r in rows}
    for row in rows:
        sid=row['sample_id'];label=labels[sid]
        uv=np.asarray(label['pseudo_uv']);p=np.asarray(label['pseudo_inout'])
        m=np.asarray(label['pseudo_inout_valid'],bool);s=np.asarray(label['pseudo_location_valid'],bool)
        assert uv.shape==(6,2) and p.shape==m.shape==s.shape==(6,)
        assert np.isfinite(uv).all() and ((uv>=0)&(uv<=1)).all()
        assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        assert np.array_equal(m,[v['head_bbox_xyxy'] is not None for v in row['views']])
        assert not (s&~m).any() and not (s&(p<.5)).any()
    return binding


@lru_cache(maxsize=1)
def load_labels():
    rows=[json.loads(line) for line in (MAIN/'teacher/pseudo.jsonl').read_text().splitlines()]
    result={r['sample_id']:r for r in rows}
    assert len(rows)==len(result)==2150
    return result


class Dataset(reference.Dataset):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.teacher=load_labels()

    def batch(self,indices,device='cuda'):
        import torch
        x,_,ids=super().batch(indices,device=device)
        keys=['pseudo_uv','pseudo_location_valid','pseudo_inout','pseudo_inout_valid']
        y={k:torch.from_numpy(np.asarray([self.teacher[sid][k] for sid in ids],
            dtype=bool if k.endswith('valid') else np.float32)).to(device) for k in keys}
        return x,y,ids


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--variant',choices=['T01','T02'],required=True)
    parser.add_argument('--lr-mode',choices=mixed.LR_OPTIONS,required=True)
    args=parser.parse_args();bind(args.variant,args.lr_mode)
