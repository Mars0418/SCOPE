"""Plot source-domain teacher learning curves; never inspect MVGT labels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plot(base, variant='T02'):
    root = base / variant / 'gf'
    history_bytes = (root / 'history.json').read_bytes()
    history = json.loads(history_bytes)
    assert history and [r['epoch'] for r in history] == list(range(1, len(history) + 1))
    best = min(history, key=lambda r: r['validation']['heat_bce'])
    complete = len(history) == 15 and (root / 'status.json').exists() and read(root / 'status.json')['status'] == 'gf_complete'
    out = base / 'report'
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    x = [r['epoch'] for r in history]
    axes[0].plot(x, [r['train_heat_bce'] for r in history], '--', label='Training', color='#176b9b')
    axes[0].plot(x, [r['validation']['heat_bce'] for r in history], label='Source validation', color='#176b9b')
    axes[1].plot(x, [r['validation']['mean_l2'] for r in history], color='#176b9b')
    for ax, metric, label in zip(axes, ['heat_bce', 'mean_l2'], ['Heatmap BCE', 'Source validation 2D L2']):
        ax.scatter([best['epoch']], [best['validation'][metric]], color='black', s=32,
                   label=f'Minimum validation BCE: epoch {best["epoch"]}', zorder=5)
        ax.set(xlabel='GF epoch', ylabel=label)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    state = 'complete' if complete else 'in progress'
    fig.suptitle(f'GaT-token teacher {variant}: GF {len(history)}/15 epochs ({state})\nSource validation only; dots follow BCE selection, not 2D-error selection')
    for extension in ['png', 'pdf']:
        fig.savefig(out / f'{variant}_gf_curves.{extension}', dpi=160)
    plt.close(fig)
    with (out / f'{variant}_gf_epochs.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'train_heat_bce', 'val_heat_bce', 'val_l2', 'seconds'])
        writer.writeheader()
        for r in history:
            writer.writerow(dict(epoch=r['epoch'], train_heat_bce=r['train_heat_bce'],
                val_heat_bce=r['validation']['heat_bce'], val_l2=r['validation']['mean_l2'], seconds=r['seconds']))
    provenance = dict(variant=variant, GF_status=state, GF_completed_epochs=len(history),
        GF_history_sha256=hashlib.sha256(history_bytes).hexdigest(), GF_best_BCE_epoch=best['epoch'],
        scope='Source validation curves only; not MVGT main-method metrics', mixed={})
    for mode in ['paper_uniform', 'upstream_inout']:
        d = base / 'mixed' / variant / mode
        if not (d / 'history.json').exists():
            continue
        mixed_bytes = (d / 'history.json').read_bytes()
        hs = json.loads(mixed_bytes)
        if not hs:
            continue
        selected = min(hs, key=lambda r: r['validation']['selection_loss'])
        fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
        for row, source in enumerate(['gf', 'vat']):
            for column, (metric, label) in enumerate([('heat_bce', 'Heatmap BCE'),
                                                    ('inout_bce', 'In/out BCE'), ('mean_l2', '2D L2')]):
                ax = axes[row, column]
                ax.plot([r['epoch'] for r in hs], [r['validation']['sources'][source][metric] for r in hs],
                        marker='.', color='#176b9b')
                ax.scatter([selected['epoch']], [selected['validation']['sources'][source][metric]],
                           color='black', s=32, zorder=5)
                ax.set(xlabel='Mixed epoch', ylabel=label, title=source.upper() + ' source validation')
                ax.grid(alpha=.2)
        fig.suptitle(f'{variant} / {mode}: {len(hs)}/8 mixed epochs\nDots: minimum equal-source (heat BCE + in/out BCE)')
        for extension in ['png', 'pdf']:
            fig.savefig(out / f'{variant}_mixed_{mode}_curves.{extension}', dpi=160)
        plt.close(fig)
        provenance['mixed'][mode] = dict(completed_epochs=len(hs), history_sha256=hashlib.sha256(mixed_bytes).hexdigest(),
                                        best_source_loss_epoch=selected['epoch'])
    if (base / 'mixed/teacher_selection.json').exists():
        provenance['frozen_teacher_selection'] = read(base / 'mixed/teacher_selection.json')
    (out / 'curve_provenance.json').write_text(json.dumps(provenance, indent=2))
    print('TEACHER_CURVES', json.dumps(provenance), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('base', type=Path)
    parser.add_argument('--variant', default='T02', choices=['T01', 'T02'])
    args = parser.parse_args()
    plot(args.base, args.variant)
