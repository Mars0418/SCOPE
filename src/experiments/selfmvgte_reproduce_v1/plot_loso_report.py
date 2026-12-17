"""Plot completed LOSO histories without loading models or changing selection."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot(base):
    report = base / 'report'
    summary = json.loads((report / 'summary.json').read_text())
    assert summary['status'] == 'complete' and summary['completed'] == 8
    scenes = ['Commons', 'Kitchen', 'Lab', 'Shop']
    histories = {}
    for result in summary['per_run']:
        key = result['fold'], result['seed']
        directory = base / key[0] / f'seed{key[1]}'
        history = json.loads((directory / 'history.json').read_text())
        complete = json.loads((directory / 'training_complete.json').read_text())
        assert complete['protocol_sha256'] == summary['protocol_sha256']
        assert len(history) == complete['epochs']
        selected = min(history, key=lambda r: r['val']['loss'])['epoch']
        assert selected == complete['selected_epoch'] == result['selected_epoch']
        histories[key] = history, selected
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = {42: '#176b9b', 43: '#d46c28'}
    fig, axes = plt.subplots(4, 2, figsize=(12, 12), constrained_layout=True)
    for row, scene in enumerate(scenes):
        for column, seed in enumerate([42, 43]):
            ax = axes[row, column]
            history, selected = histories[scene, seed]
            x = [r['epoch'] for r in history]
            ax.plot(x, [r['train']['loss'] for r in history], '--', color=colors[seed], label='Train')
            ax.plot(x, [r['val']['loss'] for r in history], color=colors[seed], label='Validation')
            record = next(r for r in history if r['epoch'] == selected)
            ax.scatter([selected], [record['val']['loss']], color='black', s=28, zorder=4,
                       label=f'Selected epoch {selected}')
            ax.set(title=f'{scene} / seed {seed}', xlabel='Epoch', ylabel='10 KL + in/out BCE')
            ax.grid(alpha=.18)
            ax.legend(fontsize=8)
    fig.suptitle('LOSO pseudo-supervision loss: checkpoint selected by validation loss', fontsize=13)
    for extension in ['png', 'pdf']:
        fig.savefig(report / f'loss_curves.{extension}', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(12, 12), constrained_layout=True)
    for row, scene in enumerate(scenes):
        for column, (metric, label) in enumerate([('kl', 'KL'), ('inout_bce', 'In/out BCE')]):
            ax = axes[row, column]
            for seed in [42, 43]:
                history, selected = histories[scene, seed]
                x = [r['epoch'] for r in history]
                for split, style in [('train', '--'), ('val', '-')]:
                    ax.plot(x, [r[split][metric] for r in history], style, color=colors[seed])
                record = next(r for r in history if r['epoch'] == selected)
                ax.scatter([selected], [record['val'][metric]], color=colors[seed], edgecolor='black', s=28, zorder=4)
            ax.set(title=f'{scene}: {label}', xlabel='Epoch', ylabel=label)
            ax.grid(alpha=.18)
    legend = [Line2D([0], [0], color=colors[s], label=f'Seed {s}') for s in [42, 43]]
    legend += [Line2D([0], [0], color='gray', linestyle=style, label=name)
               for name, style in [('Train', '--'), ('Validation', '-')]]
    legend += [Line2D([0], [0], marker='o', color='black', linestyle='', label='Selected by total loss')]
    fig.legend(handles=legend, loc='outside lower center', ncol=5)
    fig.suptitle('LOSO loss components: validation uses pseudo labels; no test selection', fontsize=13)
    for extension in ['png', 'pdf']:
        fig.savefig(report / f'component_curves.{extension}', dpi=150)
    plt.close(fig)
    print('PLOTS_WRITTEN', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('base', type=Path)
    plot(parser.parse_args().base)
