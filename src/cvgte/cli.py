import argparse
import json
from pathlib import Path


def smoke(device='cpu'):
    import torch
    from .model import RayMarchingDecoder, self_supervised_loss
    torch.set_num_threads(2)
    torch.manual_seed(42)
    b, c, q, f = 2, 6, 40, 16
    K = torch.tensor([[100., 0, 50], [0, 100, 50], [0, 0, 1.]]).repeat(b, c, 1, 1).to(device)
    RT = torch.cat([torch.eye(3), torch.zeros(3, 1)], 1).repeat(b, c, 1, 1).to(device)
    points = torch.randn(b, q, 3, device=device) * .1
    points[..., 2] += 2.
    cache = {'query_xyz_m': points, 'K': K, 'RT': RT,
             'image_hw': torch.full((b, c, 2), 100., device=device),
             'semantic': torch.randn(b, c, f, 8, 8, device=device),
             'depth_m': torch.full((b, c, 16, 16), 2., device=device),
             'scene_scale_m': torch.full((b,), 2., device=device)}
    pseudo = {'uv': torch.full((b, c, 2), .5, device=device),
              'location_valid': torch.ones(b, c, dtype=torch.bool, device=device),
              'inout': torch.ones(b, c, device=device),
              'inout_valid': torch.ones(b, c, dtype=torch.bool, device=device)}
    decoder = RayMarchingDecoder(semantic_dim=f, depth_dim=8, hidden=32).to(device)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=.01)
    losses = []
    for _ in range(12):
        optimizer.zero_grad()
        prediction = decoder(cache)
        loss, details = self_supervised_loss(prediction, pseudo)
        loss.backward(); optimizer.step()
        if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in decoder.parameters()):
            raise RuntimeError('Nonfinite synthetic loss or gradients')
        losses.append(float(loss.detach()))
    if losses[-1] >= losses[0]:
        raise RuntimeError('Synthetic decoder optimization did not decrease loss')
    return {'synthetic_only': True, 'device': device, 'loss_first': losses[0], 'loss_last': losses[-1],
            'probability_sum_max_error': float((prediction['probabilities'].sum(-1) - 1).abs().max().detach()),
            'shape': list(prediction['gaze_xyz_m'].shape), 'note': 'No real MVGT result is asserted'}


def main():
    parser = argparse.ArgumentParser(description='Self-MVGTE experimental reimplementation stages')
    parser.add_argument('--config', default=str(Path(__file__).parents[1] / 'configs/mvgt_train_raw_v1.json'))
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('status')
    a = sub.add_parser('audit-data'); a.add_argument('--data-root')
    a = sub.add_parser('index-data'); a.add_argument('--data-root'); a.add_argument('--output')
    a = sub.add_parser('smoke'); a.add_argument('--device', default='cpu')
    a = sub.add_parser('prepare-comparison'); a.add_argument('--manifest', required=True); a.add_argument('--labels2d', required=True); a.add_argument('--output', required=True)
    a = sub.add_parser('smoke-real'); a.add_argument('--comparison', required=True); a.add_argument('--source', choices=['pseudo', 'gt'], default='pseudo'); a.add_argument('--device', default='cuda'); a.add_argument('--steps', type=int, default=12)
    a = sub.add_parser('train'); a.add_argument('--comparison', required=True); a.add_argument('--source', choices=['pseudo', 'gt'], required=True); a.add_argument('--output', required=True); a.add_argument('--device', default='cuda'); a.add_argument('--epochs', type=int)
    a = sub.add_parser('evaluate'); a.add_argument('--manifest', required=True); a.add_argument('--labels2d', required=True); a.add_argument('--evaluation-labels', required=True); a.add_argument('--pseudo-checkpoint', required=True); a.add_argument('--gt-checkpoint', required=True); a.add_argument('--output', required=True); a.add_argument('--device', default='cuda')
    args = parser.parse_args()
    try:
        cfg = json.loads(Path(args.config).read_text())
        root = Path(cfg['project_root'])
        if args.command == 'status':
            manifest = root / 'outputs/assets/manifest.json'
            assets = json.loads(manifest.read_text()) if manifest.exists() else None
            if assets:
                for value in assets['assets'].values():
                    partial = Path(value.get('partial_path', str(root / 'models' / value['filename']) + '.part'))
                    if partial.exists() and value.get('status') != 'ready':
                        value['partial_bytes'] = partial.stat().st_size
                        value['status'] = 'partial_unverified'
                        if value.get('size'):
                            value['progress_fraction'] = value['partial_bytes'] / value['size']
            runs = []
            for run_path in sorted((root / 'outputs').glob('compare_*/*/run.json')):
                run_state = json.loads(run_path.read_text())
                runs.append({'path': str(run_path), 'state': run_state})
            result = {'config': str(Path(args.config)), 'dataset_root': cfg['dataset_root'],
                      'assets_manifest': str(manifest), 'assets': assets,
                      'implemented': ['shared real-image preprocessing', 'cached point decoder', 'two-source KL/BCE training', 'real minibatch smoke', '3D/2D/inout evaluation', 'six-view gallery'],
                      'runtime_runs': runs,
                      'preprocessing_entry': str(root / 'src/scripts/prepare_mvgt.py'),
                      'pending_research': ['physical coordinate units', 'paper-exact replication', 'remaining scene-held-out folds'],
                      'note': 'Implementation availability and completed runtime results are reported separately; no dataset completeness check is performed.'}
        elif args.command == 'audit-data':
            from .data import audit
            result = audit(args.data_root or cfg['dataset_root'])
        elif args.command == 'index-data':
            from .data import index_release
            result = index_release(args.data_root or cfg['dataset_root'], args.output or root / 'outputs/index', cfg)
        elif args.command == 'smoke':
            result = smoke(args.device)
        elif args.command == 'prepare-comparison':
            from .training import prepare_comparison
            result = prepare_comparison(cfg, args.manifest, args.labels2d, args.output)
        elif args.command == 'smoke-real':
            from .training import smoke_real
            result = smoke_real(args.comparison, args.source, args.device, args.steps)
        elif args.command == 'train':
            from .training import train
            result = train(args.comparison, args.source, args.output, args.device, args.epochs)
        elif args.command == 'evaluate':
            from .evaluation import evaluate_comparison
            result = evaluate_comparison(args.manifest, args.labels2d, args.evaluation_labels,
                args.pseudo_checkpoint, args.gt_checkpoint, args.output, args.device)
        else:
            raise RuntimeError(f'{args.command} real-data runner is pending integration: dataset must be complete and model assets verified. No placeholder predictions or invented metrics are generated.')
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(2, f'{args.command}: {exc}\n')


if __name__ == '__main__':
    main()
