"""Seed-42-only 2x2 report (plan change 2026-10-26: one seed for now).

Separate module so the frozen run.py hash (checked by running jobs) is unchanged.
8:1:1 cells = single seed-42 run (pooled test set). 4-fold cells = mean +/- population std over the 4 seed-42 folds.
"""
import json
import numpy as np
from experiments.selfmvgte_paper_v2.common import atomic, digest
from experiments.selfmvgte_reproduce_v1.splits import SCENES
from .run import OUT, LOSO_PSEUDO, KEYS, run_dir

SEED = 42


def load(setting, supervision, fold):
    d = (LOSO_PSEUDO/fold/f'seed{SEED}') if (setting, supervision) == ('loso', 'pseudo') else run_dir(setting, supervision, fold, SEED)
    p = d/'evaluation.json'
    if not p.exists(): return None
    e = json.loads(p.read_text())
    assert e['checkpoint'] == 'best_loss.pt' and e['checkpoint_sha256'] == digest(d/'best_loss.pt')
    return e


def main():
    cells, runs, missing = {}, [], []
    for setting in ['mixed', 'loso']:
        for sup in ['pseudo', 'gt3d']:
            folds = [None] if setting == 'mixed' else SCENES
            got = []
            for fold in folds:
                e = load(setting, sup, fold)
                if e is None: missing.append(f'{setting}_{sup}_{fold or "mixed"}_s42'); continue
                m = {k: e['pooled'][k] for k in KEYS}; got.append(m)
                runs.append(dict(setting=setting, supervision=sup, fold=fold or 'mixed', epoch=e['epoch'], **m))
            if len(got) == len(folds):
                cells[f'{setting}_{sup}'] = {k: dict(mean=float(np.mean([g[k] for g in got])),
                    std=float(np.std([g[k] for g in got])) if setting == 'loso' else None) for k in KEYS}
    atomic(OUT/'summary_s42.json', dict(status='complete' if not missing else 'partial', seed=SEED, missing=missing, cells=cells, runs=runs))

    def f(c, k, n=2):
        if c not in cells: return 'pending'
        v = cells[c][k]
        return f"{v['mean']:.{n}f}" + (f" ± {v['std']:.{n}f}" if v['std'] is not None else '')
    L = ['# Unified 2x2 Self-MVGTE reproduction (seed 42 only)', '',
         f"Status: {'complete' if not missing else 'partial (missing: ' + ', '.join(missing) + ')'}", '',
         'Protocol for every cell: original public Gaze-LLE teacher, no GaT-token, GaT gaze direction, DINOv2 ViT-L + DA3 depth '
         '(scale = median valid depth inside head box), 5x5 square rays x 48 depths = 1200 candidates, reconstructed CNN scorer + soft '
         "occlusion, binocular eye with head-box fallback; checkpoint = best validation loss (10·KL + BCE of the cell's own objective, patience 10).",
         '', 'Seed 42 only. 8:1:1 = single run on the 215-sample test set. 4-fold = mean ± population std over the 4 held-out scenes (equal weight).',
         '', '## 3D error (cm), lower is better', '', '| Supervision | 8:1:1 mixed | 4-fold leave-one-scene |', '|---|---:|---:|',
         f"| Pseudo-supervision (paper) | {f('mixed_pseudo','distance_3d_cm')} | {f('loso_pseudo','distance_3d_cm')} |",
         f"| GT3D KL | {f('mixed_gt3d','distance_3d_cm')} | {f('loso_gt3d','distance_3d_cm')} |", '',
         '## All metrics', '', '| Cell | 3D cm | 2D (all views) | AP (all views) | Angle ° | 2D head-visible | AP head-visible |', '|---|---:|---:|---:|---:|---:|---:|']
    for c in ['mixed_pseudo', 'mixed_gt3d', 'loso_pseudo', 'loso_gt3d']:
        L.append(f"| {c} | {f(c,'distance_3d_cm')} | {f(c,'distance_2d',4)} | {f(c,'inout_ap',4)} | {f(c,'angular_error_degrees')} | {f(c,'distance_2d_head_visible',4)} | {f(c,'inout_ap_head_visible',4)} |")
    L += ['', '## Comparison with earlier numbers (3D cm)', '', '| Cell | Unified (seed 42) | Earlier |', '|---|---:|---|',
          f"| mixed_pseudo | {f('mixed_pseudo','distance_3d_cm')} | 83.01 ± 1.01 (P01, 2 seeds; best-3D ckpt, eye-depth DA3 scale; s42 = 84.02) |",
          f"| mixed_gt3d | {f('mixed_gt3d','distance_3d_cm')} | 63.34 ± 0.36 (P02, 2 seeds; best-3D ckpt, eye-depth DA3 scale; s42 = 62.98) |",
          f"| loso_pseudo | {f('loso_pseudo','distance_3d_cm')} | 85.79 ± 1.20 (same protocol, 2-seed macro; reused, seed-42 runs shown here) |",
          "| loso_gt3d | " + f('loso_gt3d','distance_3d_cm') + " | never run with this module |", '',
          'Earlier P01/P02 2D/AP used the paper_v2 evaluator; unified numbers all use selfmvgte_reproduce_v1/metrics.py '
          '(original distorted image plane, no clipping), so only 3D is directly comparable with the earlier rows.', '',
          '## Per run (seed 42)', '', '| Setting | Supervision | Fold | Sel. epoch | 3D cm | 2D | AP |', '|---|---|---|---:|---:|---:|---:|']
    for r in runs:
        L.append(f"| {r['setting']} | {r['supervision']} | {r['fold']} | {r['epoch']} | {r['distance_3d_cm']:.2f} | {r['distance_2d']:.4f} | {r['inout_ap']:.4f} |")
    (OUT/'RESULTS.md').write_text('\n'.join(L)+'\n')
    print('UNIFIED_S42_REPORT', json.dumps(cells), flush=True)


if __name__ == '__main__':
    main()
