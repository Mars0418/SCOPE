"""Audit the uniform teacher branch against the frozen prior experiment.

This is a provenance check, not a new training or selection rule. It does not
open MVGT gaze labels, change a checkpoint, or claim reproduction success.
"""
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

from experiments.selfmvgte_paper_v2.common import atomic, digest
from . import paper_uniform_continuation as branch
from .loso_protocol import prohibit_gaze_GT


def read(path):
    return json.loads(path.read_text())


def main():
    with prohibit_gaze_GT():
        branch.verify()
        data, protocol, _ = branch.configure_main()
        protocol.verify()
        old = read(branch.prior.MAIN / 'protocol.json')
        new = read(branch.MAIN / 'protocol.json')
        left, right = copy.deepcopy(old), copy.deepcopy(new)
        variable = ['teacher_binding_sha256', 'teacher_pseudo_sha256',
                    'teacher_selection_sha256']
        changes = {key: dict(old=left.pop(key), new=right.pop(key)) for key in variable}
        assert right.pop('uniform_continuation_plan_sha256') == digest(branch.BASE / 'plan.json')
        wrapper = 'experiments/selfmvgte_reproduce_v1/paper_uniform_continuation.py'
        assert right['sources'].pop(wrapper) == digest(Path(branch.__file__))
        assert right['sources'] == left['sources'], 'Model or training sources changed'
        assert right['policy'].pop('source_teacher_recipe') == (
            'GF15 followed by GF+VAT8, all mixed trainable parameters LR1e-5')
        assert right['policy'].pop('experiment_disclosure') == (
            'Protocol-completion branch after earlier test exposure; source-only checkpoint selection, no test-driven setting selection')
        assert right['policy']['scope'] == 'Table1 independent reproduction with complete uniform1e-5 source teacher'
        right['policy']['scope'] = left['policy']['scope']
        assert left == right, 'Unexpected geometry/split/model/loss/training/metric difference'

        source = branch.SOURCE / 'T02/paper_uniform'
        history = read(source / 'history.json')
        assert [r['epoch'] for r in history] == list(range(1, 9))
        best = min(history, key=lambda r: r['validation']['selection_loss'])
        status = read(source / 'status.json')
        selection = read(branch.SOURCE / 'teacher_selection.json')
        binding = read(branch.MAIN / 'teacher_binding.json')
        assert status['status'] == 'mixed_complete' and status['epochs'] == 8
        assert best['epoch'] == status['selected_epoch'] == selection['selected_epoch']
        assert selection['source_validation'] == best['validation']
        assert selection['selection_data'] == 'GF/VAT source validation only; no MVGT GT or source test'
        checkpoint_hash = digest(source / 'best_loss.pt')
        assert checkpoint_hash == status['checkpoint_sha256'] == selection['checkpoint_sha256'] == binding['checkpoint_sha256']
        assert binding['source_directory'] == str(source / 'mvgt_pseudo')
        pseudo_protocol = read(branch.MAIN / 'teacher/protocol.json')
        assert pseudo_protocol['teacher_checkpoint_sha256'] == checkpoint_hash
        assert pseudo_protocol['source_selected_epoch'] == best['epoch']
        for name in ['pseudo.jsonl', 'summary.json', 'protocol.json']:
            assert digest(source / 'mvgt_pseudo' / name) == digest(branch.MAIN / 'teacher' / name)
        assert digest(branch.SOURCE / 'teacher_selection.json') == digest(branch.MAIN / 'teacher/selection.json')
        assert binding['checkpoint_sha256'] != read(branch.prior.MAIN / 'teacher_binding.json')['checkpoint_sha256'], 'Reused old teacher'
        summary = read(branch.MAIN / 'teacher/summary.json')
        assert summary['status'] == 'complete' and summary['samples'] == 2150
        assert summary['no_MVGT_GT_access'] and len(data.load_labels()) == 2150

        protocol_hash = digest(branch.MAIN / 'protocol.json')
        runs, pending = [], []
        for seed in [42, 43]:
            for fold in ['Commons', 'Kitchen', 'Lab', 'Shop']:
                path = branch.MAIN / fold / f'seed{seed}' / 'config.json'
                if not path.exists():
                    pending.append(f'{fold}_s{seed}')
                    continue
                config = read(path)
                prior = read(branch.prior.MAIN / fold / f'seed{seed}' / 'config.json')
                assert config['fold'] == fold and config['seed'] == seed
                assert config['protocol_sha256'] == protocol_hash
                assert config['initial_state_sha256'] == prior['initial_state_sha256']
                assert config['selection'] == prior['selection']
                assert config['policy'] == new['policy']
                runs.append(dict(fold=fold, seed=seed, config_sha256=digest(path),
                                 initial_state_sha256=config['initial_state_sha256']))

        result = dict(status='bound_protocol_verified', checked_UTC=datetime.now(timezone.utc).isoformat(),
            script_sha256=digest(__file__), plan_sha256=digest(branch.BASE / 'plan.json'),
            old_protocol_sha256=digest(branch.prior.MAIN / 'protocol.json'),
            new_protocol_sha256=protocol_hash, changed_teacher_hashes=changes,
            same_geometry_splits_model_loss_training_and_metrics=True,
            selected_teacher_epoch=best['epoch'], selected_source_loss=best['validation']['selection_loss'],
            teacher_checkpoint_sha256=checkpoint_hash, pseudo_samples=summary['samples'],
            pseudo_location_views=summary['location_views'], pseudo_inout_views=summary['inout_views'],
            runs_verified=runs, runs_awaiting_config=pending, no_MVGT_GT_access=True,
            goal_complete=False, note='Provenance and controlled-difference audit only; no model quality or final metric conclusion.')
        destination = branch.BASE / 'transition_audit' / f'runs_{len(runs):02d}'
        atomic(destination / 'summary.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
