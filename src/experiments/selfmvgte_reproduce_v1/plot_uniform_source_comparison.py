"""Plot source-validation histories without changing any training decision."""
import csv
import hashlib
import io
import json
from datetime import datetime, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import paper_uniform_continuation as branch
from .loso_protocol import prohibit_gaze_GT

OUT = branch.BASE / 'source_report'


def main():
    with prohibit_gaze_GT():
        branch.verify()
        paths = {'Uniform 1e-5': branch.SOURCE / 'T02/paper_uniform/history.json',
                 'Grouped LR': branch.mixed.parallel.BASE / 'mixed/T02/upstream_inout/history.json'}
        blobs = {k: p.read_bytes() for k, p in paths.items()}
        histories = {k: json.loads(b) for k, b in blobs.items()}
        for rows in histories.values():
            assert [r['epoch'] for r in rows] == list(range(1, len(rows) + 1))
            assert 1 <= len(rows) <= 8
            assert all(r['validation']['sources'][s]['samples'] == 1024 for r in rows for s in ['gf','vat'])
        count = len(histories['Uniform 1e-5'])
        target = OUT / f'uniform_e{count:02d}'; target.mkdir(parents=True, exist_ok=True)
        panels = [('Mean GF/VAT validation loss', lambda r: r['validation']['selection_loss']),
                  ('VAT validation in/out BCE', lambda r: r['validation']['sources']['vat']['inout_bce']),
                  ('VAT validation AP (higher is better)', lambda r: r['validation']['sources']['vat']['inout_ap']),
                  ('VAT validation 2D L2 (lower is better)', lambda r: r['validation']['sources']['vat']['mean_l2'])]
        plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
        colors = {'Uniform 1e-5':'#2166ac', 'Grouped LR':'#b35806'}
        for ax, (title, metric) in zip(axes.flat, panels):
            for name, rows in histories.items():
                x = [r['epoch'] for r in rows]; y = [metric(r) for r in rows]
                assert np.isfinite(y).all()
                ax.plot(x, y, 'o-' if name == 'Uniform 1e-5' else 's--',
                        color=colors[name], linewidth=1.8, markersize=4,
                        label=f'{name} ({len(rows)}/8 epochs)')
            ax.set(title=title, xlabel='Mixed-stage epoch', xlim=(.7,8.3), xticks=range(1,9))
            ax.grid(alpha=.2)
            if count < 8:
                ax.axvspan(count + .15, 8.3, color='#eeeeee', alpha=.5, zorder=-5)
        axes[0,0].legend(fontsize=9)
        fig.suptitle('Teacher source validation: uniform vs grouped learning rate', fontsize=14)
        fig.supxlabel('Uniform: all trainable LR=1e-5. Grouped: in/out LR=1e-2, others 1e-5.\n'
                      'GF/VAT validation only; shaded epochs not yet completed by uniform recipe.', fontsize=9)
        for ext in ['png','pdf']:
            fig.savefig(target / f'source_validation.{ext}', dpi=160)
        plt.close(fig)
        table = io.StringIO(); writer = csv.writer(table)
        writer.writerow(['recipe','epoch','source_val_loss','GF_val_2D','GF_val_AP',
                         'VAT_val_2D','VAT_val_AP','VAT_val_BCE','train_inout_BCE','seconds'])
        for name, rows in histories.items():
            for r in rows:
                val=r['validation']; gf=val['sources']['gf']; vat=val['sources']['vat']
                writer.writerow([name,r['epoch'],val['selection_loss'],gf['mean_l2'],gf['inout_ap'],
                    vat['mean_l2'],vat['inout_ap'],vat['inout_bce'],r['train_inout_bce'],r['seconds']])
        (target/'source_validation.csv').write_text(table.getvalue())
        snapshot = dict(checked_UTC=datetime.now(timezone.utc).isoformat(),status='plot_complete',
            uniform_completed_epochs=count,grouped_completed_epochs=len(histories['Grouped LR']),
            histories=histories,history_sha256={k:hashlib.sha256(v).hexdigest() for k,v in blobs.items()},
            script_sha256=branch.digest(__file__),plan_sha256=branch.digest(branch.BASE/'plan.json'),
            no_MVGT_GT_access=True,no_selection_or_parameter_changes=True,
            caution='Different completion lengths; only matching completed epochs support direct trajectory comparison. Source metrics are not MVGT main results.')
        branch.atomic(target/'snapshot.json',snapshot)
    print('SOURCE_COMPARISON_PLOT_COMPLETE',target,flush=True)


if __name__ == '__main__':
    main()
